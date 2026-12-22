"""Mandatory RTX A2000 8GB preflight smoke test for M2.

Verifies on 128 real MELD turns (local_files_only=True):
  1. Exact parameter counts at d=1024, p=128, r=32, num_classes=7 across all 7 models.
  2. bf16 execution & dynamic length-bucketed padding (max_ctx=128, max_cur=64) for:
       - Qwen/Qwen3-0.6B (batch_size=16, grad_accum=2)
       - roberta-base    (batch_size=64, grad_accum=1)
  3. Zero NaNs, peak VRAM < 7.2 GB (7,372.8 MB), non-zero LoRA, U, V, and gate gradients.
  4. Tier 2 CachedSplit forward/backward & CUDA event ms/turn over 1,000 turns for all 7 models.
  5. Extrapolated wall-clock GPU runtime ETA for Tiers 1, 2, and 3.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets_erc import DATA_ROOT_DEFAULT, TurnRecord, load_corpus_split
from src.losses_metrics import (
    compute_class_weights,
    masked_shift_bce_loss,
    masked_supcon_loss,
    masked_weighted_ce_loss,
)
from src.models_dsa import (
    ALL_MODEL_NAMES,
    PAIRWISE_MODEL_NAMES,
    BackboneLoRAWrapper,
    build_dsa_model,
    count_parameters,
    verify_d1024_parameter_counts,
)
from src.train_eval import (
    CachedSplit,
    forward_head_cached,
    profile_head_cuda_latency_vram,
    records_to_metadata_arrays,
    set_deterministic_seed,
    train_tier2_head,
)

VRAM_LIMIT_MB = 7.2 * 1024.0  # 7,372.8 MB


def _length_bucket_batches(
    records: List[TurnRecord],
    batch_size: int,
) -> List[List[int]]:
    """Sort indices by combined (context + current) length so padding stays tight."""
    order = sorted(
        range(len(records)),
        key=lambda i: len(records[i].context_text) + len(records[i].current_text),
    )
    return [order[s : s + batch_size] for s in range(0, len(order), batch_size)]


def _check_nonzero_grad(param: torch.Tensor, name: str) -> float:
    if param.grad is None:
        raise AssertionError(f"Missing gradient on {name}")
    if not torch.isfinite(param.grad).all():
        raise FloatingPointError(f"Non-finite gradient on {name}")
    gnorm = float(param.grad.detach().float().norm().item())
    if gnorm <= 0.0:
        raise AssertionError(f"Zero gradient norm on {name}: {gnorm}")
    return gnorm


def _test_backbone_smoke(
    backbone_name: str,
    records: List[TurnRecord],
    batch_size: int,
    grad_accum: int,
    device: torch.device,
    autocast_dtype: torch.dtype,
) -> Dict[str, object]:
    """Run LoRA E2E + DSA-Bilinear / factorial arm checks and Tier 2 extraction/profiling."""
    set_deterministic_seed(17)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    wrapper = BackboneLoRAWrapper(
        backbone=backbone_name,
        dtype=autocast_dtype,
        local_files_only=True,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        gradient_checkpointing=False,
    ).to(device)
    dim = wrapper.hidden_size
    lora_params = count_parameters(wrapper.encoder, trainable_only=True)

    meta = records_to_metadata_arrays(records)
    labels_t = torch.from_numpy(meta["labels"]).long()
    eval_mask_t = torch.from_numpy(meta["eval_mask"]).bool()
    shift_labels_t = torch.from_numpy(meta["shift_labels"]).long()
    shift_valid_t = torch.from_numpy(meta["shift_valid"]).bool()
    class_weights = compute_class_weights(labels_t, eval_mask_t, num_classes=7).to(device)

    # 1) Joint LoRA + DSA-Bilinear gradient flow check across 128 turns
    dsa_head = build_dsa_model("dsa_bilinear", dim=dim, proj=128, rank=32, num_classes=7, gamma_min=0.5).to(device)
    params = list(wrapper.trainable_lora_parameters()) + list(dsa_head.parameters())
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=1e-3)

    batches = _length_bucket_batches(records, batch_size=batch_size)
    wrapper.train()
    dsa_head.train()
    opt.zero_grad(set_to_none=True)

    torch.cuda.synchronize(device)
    t_e2e_start = time.perf_counter()
    grad_report: Dict[str, float] = {}

    for step_i, b_idx in enumerate(batches):
        sub = [records[i] for i in b_idx]
        h_ctx = wrapper.encode_texts(
            [r.context_text for r in sub],
            max_length=128,
            device=device,
            autocast_dtype=autocast_dtype,
        )
        h_cur = wrapper.encode_texts(
            [r.current_text for r in sub],
            max_length=64,
            device=device,
            autocast_dtype=autocast_dtype,
        )
        if not torch.isfinite(h_ctx).all() or not torch.isfinite(h_cur).all():
            raise FloatingPointError(f"Non-finite encoder outputs for {backbone_name}")

        logits, shift_logits, feat, aux = dsa_head(h_ctx, h_cur, return_aux=True)
        idx_t = torch.tensor(b_idx, dtype=torch.long)
        y_b = labels_t[idx_t].to(device)
        em_b = eval_mask_t[idx_t].to(device)
        sy_b = shift_labels_t[idx_t].to(device)
        sv_b = shift_valid_t[idx_t].to(device)

        loss = masked_weighted_ce_loss(logits, y_b, em_b, weight=class_weights, label_smoothing=0.05)
        loss = loss + 0.25 * masked_shift_bce_loss(shift_logits, sy_b, sv_b, require_valid=False)
        loss = loss + 0.05 * masked_supcon_loss(feat, y_b, em_b, tau=0.1)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite E2E loss on {backbone_name}")

        (loss / float(grad_accum)).backward()

        is_accum_boundary = ((step_i + 1) % grad_accum == 0) or (step_i + 1 == len(batches))
        if is_accum_boundary:
            if not grad_report:
                lora_grad_sq = 0.0
                for p in wrapper.trainable_lora_parameters():
                    if p.grad is not None:
                        if not torch.isfinite(p.grad).all():
                            raise FloatingPointError("Non-finite LoRA gradient")
                        lora_grad_sq += float(p.grad.detach().float().pow(2).sum().item())
                lora_gnorm = float(np.sqrt(lora_grad_sq))
                if lora_gnorm <= 0.0:
                    raise AssertionError(f"Zero LoRA gradients on {backbone_name}")
                grad_report = {
                    "lora_grad_norm": lora_gnorm,
                    "u_grad_norm": _check_nonzero_grad(dsa_head.u.weight, "dsa_head.u.weight"),
                    "v_grad_norm": _check_nonzero_grad(dsa_head.v.weight, "dsa_head.v.weight"),
                    "gate_pos_grad_norm": _check_nonzero_grad(dsa_head.gate_pos.weight, "dsa_head.gate_pos.weight"),
                    "gate_neg_grad_norm": _check_nonzero_grad(dsa_head.gate_neg.weight, "dsa_head.gate_neg.weight"),
                    "rms_neg_gamma_grad_norm": _check_nonzero_grad(dsa_head.rms_neg_gamma, "dsa_head.rms_neg_gamma"),
                    "g_pos_min": float(aux["g_pos"].min().item()),
                    "g_neg_min": float(aux["g_neg"].min().item()),
                }
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

    torch.cuda.synchronize(device)
    e2e_128_s = time.perf_counter() - t_e2e_start
    e2e_ms_per_turn = (e2e_128_s * 1000.0) / len(records)
    e2e_peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
    if e2e_peak_vram_mb >= VRAM_LIMIT_MB:
        raise MemoryError(
            f"Peak VRAM {e2e_peak_vram_mb:.1f} MB exceeded 7.2 GB limit ({VRAM_LIMIT_MB:.1f} MB)"
        )

    # 2) Extract 128 cached float16 representations (inference timing)
    wrapper.eval()
    h_ctx_all = torch.empty((len(records), dim), dtype=torch.float16)
    h_cur_all = torch.empty((len(records), dim), dtype=torch.float16)
    eval_bs = max(32, batch_size)
    torch.cuda.synchronize(device)
    t_ext_start = time.perf_counter()
    with torch.no_grad():
        for s in range(0, len(records), eval_bs):
            e = min(s + eval_bs, len(records))
            sub = records[s:e]
            hc = wrapper.encode_texts([r.context_text for r in sub], max_length=128, device=device, autocast_dtype=autocast_dtype)
            ho = wrapper.encode_texts([r.current_text for r in sub], max_length=64, device=device, autocast_dtype=autocast_dtype)
            h_ctx_all[s:e] = hc.half().cpu()
            h_cur_all[s:e] = ho.half().cpu()
    torch.cuda.synchronize(device)
    extract_ms_per_turn = ((time.perf_counter() - t_ext_start) * 1000.0) / len(records)

    cached = CachedSplit(
        h_ctx=h_ctx_all,
        h_cur=h_cur_all,
        causal_ctx_idx=torch.from_numpy(meta["causal_ctx_idx"]),
        speaker_ids=torch.from_numpy(meta["speaker_ids"]),
        dialog_ids=meta["dialog_ids"],
        labels=labels_t,
        eval_mask=eval_mask_t,
        shift_labels=shift_labels_t,
        shift_valid=shift_valid_t,
        label_5class=torch.from_numpy(meta["label_5class"]).long(),
        eval_mask_5class=torch.from_numpy(meta["eval_mask_5class"]).bool(),
        shift_label_5class=torch.from_numpy(meta["shift_label_5class"]).long(),
        shift_valid_5class=torch.from_numpy(meta["shift_valid_5class"]).bool(),
    )

    # Free backbone before profiling heads (matches Tier 2 execution)
    del wrapper, dsa_head, opt, params
    torch.cuda.empty_cache()

    # Move compact cached tensors to GPU once for realistic Tier 2 speed
    cached_gpu = cached.to(device)

    # 3) Verify ALL 7 models (grad flow, 0 NaNs, 1,000-turn CUDA event latency, peak VRAM)
    model_stats: Dict[str, Dict[str, float]] = {}
    for m_name in ALL_MODEL_NAMES:
        m = build_dsa_model(m_name, dim=dim, proj=128, rank=32, num_classes=7, gamma_min=0.5).to(device)
        m.train()
        m_opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-3)
        b_idx = torch.arange(len(records), dtype=torch.long, device=device)
        logits, s_logits, feat, _ = forward_head_cached(m, cached_gpu, b_idx, device, return_aux=True)
        loss = masked_weighted_ce_loss(logits, cached_gpu.labels, cached_gpu.eval_mask, weight=class_weights)
        loss = loss + 0.25 * masked_shift_bce_loss(s_logits, cached_gpu.shift_labels, cached_gpu.shift_valid)
        loss = loss + 0.05 * masked_supcon_loss(feat, cached_gpu.labels, cached_gpu.eval_mask)
        m_opt.zero_grad(set_to_none=True)
        loss.backward()
        if m_name in ("bilinear_nogate", "bilinear_gated", "dsa_bilinear"):
            _check_nonzero_grad(m.u.weight, f"{m_name}.u.weight")
            _check_nonzero_grad(m.v.weight, f"{m_name}.v.weight")
        if m_name == "bilinear_gated":
            _check_nonzero_grad(m.gate.weight, f"{m_name}.gate.weight")
        if m_name == "dsa_bilinear":
            _check_nonzero_grad(m.gate_pos.weight, f"{m_name}.gate_pos.weight")
            _check_nonzero_grad(m.gate_neg.weight, f"{m_name}.gate_neg.weight")
        m_opt.step()

        # Benchmark Tier 2 training step speed (20 steps of 128 turns after 2 warmup steps)
        for _ in range(2):
            logits, s_logits, feat = forward_head_cached(m, cached_gpu, b_idx, device, return_aux=False)
            l_w = masked_weighted_ce_loss(logits, cached_gpu.labels, cached_gpu.eval_mask, weight=class_weights)
            l_w = l_w + 0.25 * masked_shift_bce_loss(s_logits, cached_gpu.shift_labels, cached_gpu.shift_valid)
            l_w = l_w + 0.05 * masked_supcon_loss(feat, cached_gpu.labels, cached_gpu.eval_mask)
            m_opt.zero_grad(set_to_none=True)
            l_w.backward()
            m_opt.step()

        torch.cuda.synchronize(device)
        t_head_start = time.perf_counter()
        n_bench = 20
        for _ in range(n_bench):
            logits, s_logits, feat = forward_head_cached(m, cached_gpu, b_idx, device, return_aux=False)
            l_step = masked_weighted_ce_loss(logits, cached_gpu.labels, cached_gpu.eval_mask, weight=class_weights)
            l_step = l_step + 0.25 * masked_shift_bce_loss(s_logits, cached_gpu.shift_labels, cached_gpu.shift_valid)
            l_step = l_step + 0.05 * masked_supcon_loss(feat, cached_gpu.labels, cached_gpu.eval_mask)
            m_opt.zero_grad(set_to_none=True)
            l_step.backward()
            m_opt.step()
        torch.cuda.synchronize(device)
        head_train_ms_per_turn = ((time.perf_counter() - t_head_start) * 1000.0) / (n_bench * len(records))

        prof = profile_head_cuda_latency_vram(m, cached_gpu, device, n_turns=1000, warmup=100, batch_size=1)
        model_stats[m_name] = {
            "params": count_parameters(m),
            "head_train_ms_per_turn": round(head_train_ms_per_turn, 4),
            "infer_ms_per_turn": round(prof["latency_ms_per_turn"], 4),
            "head_peak_vram_mb": round(prof["peak_vram_mb"], 2),
        }
        del m, m_opt
        torch.cuda.empty_cache()

    # 4) End-to-end Tier 2 trainer + aligned 5-class eval check on dsa_bilinear & bigru_context
    for check_name in ("dsa_bilinear", "bigru_context"):
        chk_head = build_dsa_model(check_name, dim=dim, proj=128, rank=32, num_classes=7, gamma_min=0.5)
        res_t2 = train_tier2_head(
            head=chk_head,
            train_split=cached_gpu,
            val_split=cached_gpu,
            test_split=cached_gpu,
            device=device,
            seed=17,
            epochs=2,
            batch_size=64,
            aligned_5class_eval=True,
        )
        assert len(res_t2["epoch_logs"]) == 2
        assert "aligned_5class" in res_t2["test_metrics"]
        assert "predictions" in res_t2["test_metrics"]
        del chk_head, res_t2
    del cached_gpu, cached
    torch.cuda.empty_cache()

    return {
        "backbone": backbone_name,
        "hidden_size": dim,
        "lora_backend": "peft",
        "lora_trainable_params": lora_params,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "autocast_dtype": str(autocast_dtype).replace("torch.", ""),
        "e2e_peak_vram_mb": round(e2e_peak_vram_mb, 2),
        "e2e_ms_per_turn": round(e2e_ms_per_turn, 2),
        "extract_ms_per_turn": round(extract_ms_per_turn, 2),
        "grad_checks": grad_report,
        "models": model_stats,
    }


def _estimate_runtime_eta(qwen_res: Dict[str, object], rob_res: Dict[str, object]) -> Dict[str, float]:
    """Extrapolate realistic Tier 1, Tier 2, and Tier 3 GPU hours from measured ms/turn."""
    # Corpus training turn counts:
    # MELD 9,989 (3 ep), EmoryNLP 9,934 (3 ep), Friends 10,561 (3 ep), EmotionPush 10,733 (3 ep), DailyDialog 87,170 (2 ep)
    tier1_train_turns_per_bb = 3 * (9989 + 9934 + 10561 + 10733) + 2 * 87170  # 297,991 turns
    # Extraction turns across all splits of all 5 sub-domains + MELD-adapted zeroshot extractions (~150k turns x 2)
    tier1_extract_turns_per_bb = 152840 + 139132  # ~291,972 turns

    t1_qwen_s = (
        tier1_train_turns_per_bb * (float(qwen_res["e2e_ms_per_turn"]) / 1000.0)
        + tier1_extract_turns_per_bb * (float(qwen_res["extract_ms_per_turn"]) / 1000.0)
    )
    t1_rob_s = (
        tier1_train_turns_per_bb * (float(rob_res["e2e_ms_per_turn"]) / 1000.0)
        + tier1_extract_turns_per_bb * (float(rob_res["extract_ms_per_turn"]) / 1000.0)
    )

    # Tier 2 head training: 15 epochs across:
    # Protocol 1: 5 seeds x 7 models x (9989 + 87170 + 9934 + 10561 + 10733 = 128,387 turns) -> 35 * 15 * 128,387
    # Protocol 3: 5 seeds x 5 arms x (0 + 500 + 1200 + full ~118k) -> ~25 * 15 * 125,000
    # Ablations: ~225 runs -> ~35 * 15 * 128,387
    q_head_ms = max(v["head_train_ms_per_turn"] for v in qwen_res["models"].values())
    r_head_ms = max(v["head_train_ms_per_turn"] for v in rob_res["models"].values())
    t2_turns_per_bb = 15 * (35 * 128387 + 25 * 125000 + 25 * 128387)
    t2_s = t2_turns_per_bb * ((q_head_ms + r_head_ms) / 1000.0)

    # Tier 3: 5 arms x 5 seeds x 2 backbones x 3 epochs x 2,400 turns (MELD 1200 + DD 1200)
    t3_turns_per_bb = 5 * 5 * 3 * 2400  # 180,000 turns
    t3_s = t3_turns_per_bb * (
        (float(qwen_res["e2e_ms_per_turn"]) + float(rob_res["e2e_ms_per_turn"])) / 1000.0
    )

    total_s = t1_qwen_s + t1_rob_s + t2_s + t3_s
    return {
        "tier1_qwen3_hours": round(t1_qwen_s / 3600.0, 2),
        "tier1_roberta_hours": round(t1_rob_s / 3600.0, 2),
        "tier2_all_protocols_hours": round(t2_s / 3600.0, 2),
        "tier3_e2e_lora_hours": round(t3_s / 3600.0, 2),
        "total_estimated_gpu_hours": round(total_s / 3600.0, 2),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for smoke_test.py")

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    exact_d1024 = verify_d1024_parameter_counts()
    meld_train_128 = load_corpus_split("meld", "train", DATA_ROOT_DEFAULT)[:128]
    if len(meld_train_128) != 128:
        raise AssertionError(f"Expected 128 MELD turns, got {len(meld_train_128)}")

    qwen_res = _test_backbone_smoke(
        backbone_name="Qwen/Qwen3-0.6B",
        records=meld_train_128,
        batch_size=16,
        grad_accum=2,
        device=device,
        autocast_dtype=autocast_dtype,
    )
    rob_res = _test_backbone_smoke(
        backbone_name="roberta-base",
        records=meld_train_128,
        batch_size=64,
        grad_accum=1,
        device=device,
        autocast_dtype=autocast_dtype,
    )
    eta = _estimate_runtime_eta(qwen_res, rob_res)

    out = {
        "gpu": gpu_name,
        "vram_limit_mb": round(VRAM_LIMIT_MB, 1),
        "d1024_exact_param_counts": exact_d1024,
        "qwen3_smoke": qwen_res,
        "roberta_smoke": rob_res,
        "extrapolated_eta": eta,
        "status": "PASS",
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
