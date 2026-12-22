"""Tier 3: Joint End-to-End LoRA Co-Training Factorial Verification.

Co-trains LoRA-adapted Qwen3-0.6B and RoBERTa-base jointly with each of the 5 factorial arms:
  `additive_128`, `concat_288_nomult`, `bilinear_nogate`, `bilinear_gated`, `dsa_bilinear`
across 5 seeds `[17, 71, 83, 97, 113]` on `1,200` MELD + `1,200` DailyDialog labeled turns
(3 epochs, lr=2e-4, label_smoothing=0.05, shift=0.25, supcon=0.05, GRL-DANN=0.05,
checkpoint selection by MELD dev weighted-F1).

Evaluates each best checkpoint on:
  - MELD dev (1,109 turns)
  - MELD test (2,610 turns)
  - Full DailyDialog test (7,740 turns) + blind slice [1000:] (6,740 turns)

Saves incremental atomic per-run JSONs & .npz test predictions, logs per-epoch gate statistics
(`gate_mean, gate_min, gate_std`), and updates `results/raw/tier3_*.csv` + merged `run_metrics.csv`/`epoch_logs.csv`.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets_erc import CANONICAL_7_NAMES, DATA_ROOT_DEFAULT, TurnRecord, load_corpus_split
from src.losses_metrics import (
    build_grl_domain_head,
    compute_class_weights,
    compute_erc_metrics,
    masked_dann_loss,
    masked_shift_bce_loss,
    masked_supcon_loss,
    masked_weighted_ce_loss,
)
from src.models_dsa import PAIRWISE_MODEL_NAMES, BackboneLoRAWrapper, build_dsa_model, count_parameters
from src.train_eval import _extract_batch_aux_arrays, _summarize_aux_arrays, set_deterministic_seed

BACKBONES: Tuple[str, ...] = ("qwen3", "roberta")
SEEDS: Tuple[int, ...] = (17, 71, 83, 97, 113)
EPOCHS = 3
MAX_CTX_LEN = 128
MAX_CUR_LEN = 64
VRAM_SAFE_LIMIT_MB = 7.0 * 1024.0

RESULTS_ROOT = PROJECT_ROOT / "results"
RAW_ROOT = RESULTS_ROOT / "raw"
RUNS_T3_DIR = RAW_ROOT / "runs_tier3"
PREDS_DIR = RAW_ROOT / "preds"

EPOCH_LOG_COLUMNS: List[str] = [
    "tier",
    "protocol",
    "backbone",
    "train_corpus",
    "eval_corpus",
    "model",
    "seed",
    "gamma_min",
    "rank",
    "budget",
    "epoch",
    "train_loss",
    "val_loss",
    "val_macro_f1",
    "val_weighted_f1",
    "val_accuracy",
    "val_shift_f1",
    "gate_mean",
    "gate_min",
    "gate_std",
    "norm_q_pos",
    "norm_q_neg",
    "elapsed_s",
]

RUN_METRIC_COLUMNS: List[str] = [
    "tier",
    "protocol",
    "backbone",
    "train_corpus",
    "eval_corpus",
    "model",
    "seed",
    "gamma_min",
    "rank",
    "budget",
    "head_params",
    "best_epoch",
    "macro_f1",
    "weighted_f1",
    "accuracy",
    "shift_f1",
    "f1_neutral",
    "f1_surprise",
    "f1_fear",
    "f1_sadness",
    "f1_joy",
    "f1_disgust",
    "f1_anger",
    "peak_vram_mb",
    "latency_ms_per_turn",
    "n_eval",
    "per_class_f1_json",
]


def _atomic_write_json(payload: Dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp.json")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _atomic_save_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(tmp_path, **arrays)
    os.replace(tmp_path, path)


def _atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp.csv")
    with open(tmp_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})
    os.replace(tmp_path, path)


def _build_length_bucketed_batches(
    records: Sequence[TurnRecord],
    batch_size: int,
    rng: random.Random,
    bucket_mult: int = 16,
) -> List[List[int]]:
    order = sorted(
        range(len(records)),
        key=lambda i: len(records[i].context_text) + len(records[i].current_text),
    )
    mega = max(batch_size, batch_size * bucket_mult)
    batches: List[List[int]] = []
    for s in range(0, len(order), mega):
        chunk = list(order[s : s + mega])
        rng.shuffle(chunk)
        for bs in range(0, len(chunk), batch_size):
            batches.append(chunk[bs : bs + batch_size])
    rng.shuffle(batches)
    return batches


def _probe_qwen3_e2e_batch_size(
    wrapper: BackboneLoRAWrapper,
    head: torch.nn.Module,
    dom_head: torch.nn.Module,
    records: Sequence[TurnRecord],
    device: torch.device,
    autocast_dtype: torch.dtype,
) -> Tuple[int, int]:
    """Test bs=32 on longest 32 turns; fall back to bs=16, ga=2 if VRAM > 7.0 GB."""
    longest_idx = sorted(
        range(len(records)),
        key=lambda i: len(records[i].context_text) + len(records[i].current_text),
        reverse=True,
    )[:32]
    sub = [records[i] for i in longest_idx]
    wrapper.train()
    head.train()
    dom_head.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        h_ctx = wrapper.encode_texts(
            [r.context_text for r in sub], max_length=MAX_CTX_LEN, device=device, autocast_dtype=autocast_dtype
        )
        h_cur = wrapper.encode_texts(
            [r.current_text for r in sub], max_length=MAX_CUR_LEN, device=device, autocast_dtype=autocast_dtype
        )
        logits, shift_logits, feat = head(h_ctx, h_cur, return_aux=False)
        y_b = torch.tensor([r.label for r in sub], dtype=torch.long, device=device)
        em_b = torch.ones(len(sub), dtype=torch.bool, device=device)
        sy_b = torch.tensor([r.shift_label for r in sub], dtype=torch.long, device=device)
        sv_b = torch.tensor([r.shift_valid for r in sub], dtype=torch.bool, device=device)
        d_b = torch.zeros(len(sub), dtype=torch.long, device=device)

        loss = masked_weighted_ce_loss(logits, y_b, em_b)
        loss = loss + 0.25 * masked_shift_bce_loss(shift_logits, sy_b, sv_b, require_valid=False)
        loss = loss + 0.05 * masked_supcon_loss(feat, y_b, em_b, tau=0.1)
        loss = loss + 0.05 * masked_dann_loss(feat, d_b, dom_head, lambd=1.0, eval_mask=em_b)
        loss.backward()
        peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        wrapper.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)
        dom_head.zero_grad(set_to_none=True)
        del h_ctx, h_cur, logits, shift_logits, feat, loss
        gc.collect()
        torch.cuda.empty_cache()
        if peak_mb <= VRAM_SAFE_LIMIT_MB:
            return 32, 1
        return 16, 2
    except torch.cuda.OutOfMemoryError:
        wrapper.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)
        dom_head.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        return 16, 2


@torch.no_grad()
def _evaluate_e2e_split(
    wrapper: BackboneLoRAWrapper,
    head: torch.nn.Module,
    records: Sequence[TurnRecord],
    eval_bs: int,
    device: torch.device,
    autocast_dtype: torch.dtype,
    class_weights: torch.Tensor | None = None,
    return_predictions: bool = False,
) -> Dict[str, object]:
    wrapper.eval()
    head.eval()
    n = len(records)
    order = sorted(
        range(n),
        key=lambda i: len(records[i].context_text) + len(records[i].current_text),
    )
    logits_all = np.empty((n, 7), dtype=np.float32)
    shift_logits_all = np.empty(n, dtype=np.float32)
    gate_vals_all = np.full(n, np.nan, dtype=np.float32)
    q_pos_all = np.full(n, np.nan, dtype=np.float32)
    q_neg_all = np.full(n, np.nan, dtype=np.float32)
    gate_all_chunks: List[np.ndarray] = []
    q_pos_chunks: List[np.ndarray] = []
    q_neg_chunks: List[np.ndarray] = []

    y_true = np.asarray([r.label for r in records], dtype=np.int64)
    eval_mask = np.asarray([r.eval_mask for r in records], dtype=bool)
    shift_true = np.asarray([r.shift_label for r in records], dtype=np.int64)
    shift_valid = np.asarray([r.shift_valid for r in records], dtype=bool)
    dialog_ids = np.asarray([r.dialog_id for r in records], dtype=str)

    total_loss_sum = 0.0
    total_eval = 0

    for s in range(0, n, eval_bs):
        b_idx = order[s : s + eval_bs]
        sub = [records[i] for i in b_idx]
        h_ctx = wrapper.encode_texts(
            [r.context_text for r in sub], max_length=MAX_CTX_LEN, device=device, autocast_dtype=autocast_dtype
        )
        h_cur = wrapper.encode_texts(
            [r.current_text for r in sub], max_length=MAX_CUR_LEN, device=device, autocast_dtype=autocast_dtype
        )
        logits, s_logits, _, aux = head(h_ctx, h_cur, return_aux=True)
        if not torch.isfinite(logits).all() or not torch.isfinite(s_logits).all():
            raise FloatingPointError("Non-finite logits during E2E evaluation")

        y_b = torch.tensor(y_true[b_idx], dtype=torch.long, device=device)
        em_b = torch.tensor(eval_mask[b_idx], dtype=torch.bool, device=device)
        sy_b = torch.tensor(shift_true[b_idx], dtype=torch.long, device=device)
        sv_b = torch.tensor(shift_valid[b_idx], dtype=torch.bool, device=device)
        if em_b.any():
            ce = masked_weighted_ce_loss(logits, y_b, em_b, weight=class_weights, label_smoothing=0.05)
            sbce = masked_shift_bce_loss(s_logits, sy_b, sv_b, require_valid=False)
            n_em = int(em_b.sum().item())
            total_loss_sum += float((ce + 0.25 * sbce).item()) * n_em
            total_eval += n_em

        idx_np = np.asarray(b_idx, dtype=np.int64)
        logits_all[idx_np] = logits.detach().cpu().numpy().astype(np.float32)
        shift_logits_all[idx_np] = s_logits.detach().cpu().numpy().astype(np.float32)
        aux_np = _extract_batch_aux_arrays(aux, len(b_idx))
        gate_vals_all[idx_np] = aux_np["gate_vals"]
        q_pos_all[idx_np] = aux_np["q_pos_norm"]
        q_neg_all[idx_np] = aux_np["q_neg_norm"]
        gate_all_chunks.append(aux_np["gate_all"])
        q_pos_chunks.append(aux_np["q_pos_norm"])
        q_neg_chunks.append(aux_np["q_neg_norm"])

    y_pred = np.argmax(logits_all, axis=-1).astype(np.int64)
    shift_pred = (shift_logits_all >= 0.0).astype(np.int64)
    metrics = compute_erc_metrics(
        y_true=y_true,
        y_pred=y_pred,
        eval_mask=eval_mask,
        shift_true=shift_true,
        shift_pred=shift_pred,
        shift_valid=shift_valid,
        class_names=CANONICAL_7_NAMES,
    )
    metrics["loss"] = float(total_loss_sum / max(1, total_eval))
    metrics.update(_summarize_aux_arrays(gate_all_chunks, q_pos_chunks, q_neg_chunks))

    if return_predictions:
        logits_64 = logits_all.astype(np.float64)
        max_l = np.max(logits_64, axis=-1, keepdims=True)
        exp_l = np.exp(logits_64 - max_l)
        probs = (exp_l / np.sum(exp_l, axis=-1, keepdims=True)).astype(np.float32)
        metrics["predictions"] = {
            "y_true": y_true,
            "y_pred": y_pred,
            "eval_mask": eval_mask,
            "shift_true": shift_true,
            "shift_pred": shift_pred,
            "shift_valid": shift_valid,
            "dialog_ids": dialog_ids,
            "probs_or_margin": probs,
            "logits": logits_all,
            "shift_logits": shift_logits_all,
            "gate_vals": gate_vals_all,
            "q_pos_norm": q_pos_all,
            "q_neg_norm": q_neg_all,
        }
    return metrics


def _make_run_row(
    backbone: str,
    eval_corpus: str,
    model_name: str,
    seed: int,
    head_params: int,
    best_epoch: int,
    metrics: Dict[str, object],
    peak_vram_mb: float,
) -> Dict[str, object]:
    pc = metrics["per_class_f1"]
    return {
        "tier": "tier3",
        "protocol": "tier3_e2e_lora",
        "backbone": backbone,
        "train_corpus": "meld+dailydialog_2400",
        "eval_corpus": eval_corpus,
        "model": model_name,
        "seed": int(seed),
        "gamma_min": 0.5 if model_name == "dsa_bilinear" else float("nan"),
        "rank": 32 if model_name != "additive_128" else 0,
        "budget": "2400_e2e",
        "head_params": head_params,
        "best_epoch": int(best_epoch),
        "macro_f1": float(metrics["macro_f1"]),
        "weighted_f1": float(metrics["weighted_f1"]),
        "accuracy": float(metrics["accuracy"]),
        "shift_f1": float(metrics["shift_f1"]),
        "f1_neutral": float(pc["neutral"]),
        "f1_surprise": float(pc["surprise"]),
        "f1_fear": float(pc["fear"]),
        "f1_sadness": float(pc["sadness"]),
        "f1_joy": float(pc["joy"]),
        "f1_disgust": float(pc["disgust"]),
        "f1_anger": float(pc["anger"]),
        "peak_vram_mb": float(peak_vram_mb),
        "latency_ms_per_turn": float("nan"),
        "n_eval": int(metrics["n_eval"]),
        "per_class_f1_json": json.dumps(pc),
    }


def _consolidate_tier3_and_merged() -> None:
    run_rows: List[Dict[str, object]] = []
    epoch_rows: List[Dict[str, object]] = []
    for jp in sorted(RUNS_T3_DIR.glob("*.json")):
        payload = json.loads(jp.read_text(encoding="utf-8"))
        run_rows.extend(payload["run_rows"])
        epoch_rows.extend(payload["epoch_rows"])

    _atomic_write_csv(RAW_ROOT / "tier3_run_metrics.csv", RUN_METRIC_COLUMNS, run_rows)
    _atomic_write_csv(RAW_ROOT / "tier3_epoch_logs.csv", EPOCH_LOG_COLUMNS, epoch_rows)

    all_runs: List[Dict[str, object]] = []
    all_epochs: List[Dict[str, object]] = []
    t2_runs = RAW_ROOT / "tier2_run_metrics.csv"
    t2_epochs = RAW_ROOT / "tier2_epoch_logs.csv"
    if t2_runs.is_file():
        with open(t2_runs, "r", encoding="utf-8", newline="") as f:
            all_runs.extend(list(csv.DictReader(f)))
    if t2_epochs.is_file():
        with open(t2_epochs, "r", encoding="utf-8", newline="") as f:
            all_epochs.extend(list(csv.DictReader(f)))
    all_runs.extend(run_rows)
    all_epochs.extend(epoch_rows)

    _atomic_write_csv(RAW_ROOT / "run_metrics.csv", RUN_METRIC_COLUMNS, all_runs)
    _atomic_write_csv(RAW_ROOT / "epoch_logs.csv", EPOCH_LOG_COLUMNS, all_epochs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier 3 E2E LoRA Factorial Verification.")
    parser.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=list(BACKBONES))
    parser.add_argument("--models", nargs="+", default=list(PAIRWISE_MODEL_NAMES), choices=list(PAIRWISE_MODEL_NAMES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for run_e2e_lora_factorial.py")

    device = torch.device("cuda:0")
    autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    RUNS_T3_DIR.mkdir(parents=True, exist_ok=True)
    PREDS_DIR.mkdir(parents=True, exist_ok=True)

    meld_train = load_corpus_split("meld", "train", DATA_ROOT_DEFAULT)[:1200]
    dd_train = load_corpus_split("dailydialog", "train", DATA_ROOT_DEFAULT)[:1200]
    if len(meld_train) != 1200 or len(dd_train) != 1200:
        raise AssertionError("Expected 1200 MELD + 1200 DailyDialog training turns")
    mixed_train: List[TurnRecord] = list(meld_train) + list(dd_train)
    domain_labels_all = torch.tensor([0] * 1200 + [1] * 1200, dtype=torch.long)

    meld_dev = load_corpus_split("meld", "dev", DATA_ROOT_DEFAULT)
    meld_test = load_corpus_split("meld", "test", DATA_ROOT_DEFAULT)
    dd_test = load_corpus_split("dailydialog", "test", DATA_ROOT_DEFAULT)

    labels_t = torch.tensor([r.label for r in mixed_train], dtype=torch.long)
    eval_mask_t = torch.tensor([r.eval_mask for r in mixed_train], dtype=torch.bool)
    shift_labels_t = torch.tensor([r.shift_label for r in mixed_train], dtype=torch.long)
    shift_valid_t = torch.tensor([r.shift_valid for r in mixed_train], dtype=torch.bool)
    class_weights = compute_class_weights(labels_t, eval_mask_t, num_classes=7).to(device)

    t0 = time.perf_counter()
    for bb in args.backbones:
        qwen_bs_pair: Tuple[int, int] | None = None
        for model_name in args.models:
            for seed in args.seeds:
                run_key = f"t3__{bb}__{model_name}__s{seed}"
                json_path = RUNS_T3_DIR / f"{run_key}.json"
                npz_meld_path = PREDS_DIR / f"{run_key}__meld_test.npz"
                npz_dd_path = PREDS_DIR / f"{run_key}__dd_test.npz"
                if json_path.is_file() and npz_meld_path.is_file() and npz_dd_path.is_file():
                    continue

                set_deterministic_seed(seed)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

                wrapper = BackboneLoRAWrapper(
                    backbone=bb,
                    dtype=autocast_dtype,
                    local_files_only=True,
                    lora_r=8,
                    lora_alpha=16,
                    lora_dropout=0.05,
                    gradient_checkpointing=False,
                ).to(device)
                dim = wrapper.hidden_size
                head = build_dsa_model(
                    model_name, dim=dim, proj=128, rank=32, num_classes=7, gamma_min=0.5
                ).to(device)
                head_params = count_parameters(head)
                dom_head = build_grl_domain_head(head.feat_dim, num_domains=2).to(device)

                if bb == "qwen3":
                    if qwen_bs_pair is None:
                        qwen_bs_pair = _probe_qwen3_e2e_batch_size(
                            wrapper, head, dom_head, mixed_train, device, autocast_dtype
                        )
                        # Re-seed cleanly after probe
                        set_deterministic_seed(seed)
                        head = build_dsa_model(
                            model_name, dim=dim, proj=128, rank=32, num_classes=7, gamma_min=0.5
                        ).to(device)
                        dom_head = build_grl_domain_head(head.feat_dim, num_domains=2).to(device)
                    batch_size, grad_accum = qwen_bs_pair
                    eval_bs = 64
                else:
                    batch_size, grad_accum = 32, 1
                    eval_bs = 128

                params = (
                    list(wrapper.trainable_lora_parameters())
                    + list(head.parameters())
                    + list(dom_head.parameters())
                )
                optimizer = torch.optim.AdamW(params, lr=2e-4, weight_decay=1e-3)
                steps_per_ep = math.ceil(math.ceil(len(mixed_train) / batch_size) / grad_accum)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(1, EPOCHS * steps_per_ep)
                )

                best_val_wf1 = -1.0
                best_epoch = 0
                best_lora: Dict[str, torch.Tensor] | None = None
                best_head: Dict[str, torch.Tensor] | None = None
                epoch_rows: List[Dict[str, object]] = []

                for epoch in range(1, EPOCHS + 1):
                    t_ep = time.perf_counter()
                    rng = random.Random(seed + epoch * 1009)
                    batches = _build_length_bucketed_batches(mixed_train, batch_size=batch_size, rng=rng)
                    wrapper.train()
                    head.train()
                    dom_head.train()
                    optimizer.zero_grad(set_to_none=True)
                    loss_sum = 0.0
                    n_batches = 0

                    for step_i, b_idx in enumerate(batches):
                        sub = [mixed_train[i] for i in b_idx]
                        h_ctx = wrapper.encode_texts(
                            [r.context_text for r in sub],
                            max_length=MAX_CTX_LEN,
                            device=device,
                            autocast_dtype=autocast_dtype,
                        )
                        h_cur = wrapper.encode_texts(
                            [r.current_text for r in sub],
                            max_length=MAX_CUR_LEN,
                            device=device,
                            autocast_dtype=autocast_dtype,
                        )
                        logits, shift_logits, feat = head(h_ctx, h_cur, return_aux=False)
                        y_b = labels_t[b_idx].to(device, non_blocking=True)
                        em_b = eval_mask_t[b_idx].to(device, non_blocking=True)
                        sy_b = shift_labels_t[b_idx].to(device, non_blocking=True)
                        sv_b = shift_valid_t[b_idx].to(device, non_blocking=True)
                        d_b = domain_labels_all[b_idx].to(device, non_blocking=True)

                        loss = masked_weighted_ce_loss(
                            logits, y_b, em_b, weight=class_weights, label_smoothing=0.05
                        )
                        loss = loss + 0.25 * masked_shift_bce_loss(
                            shift_logits, sy_b, sv_b, require_valid=False
                        )
                        loss = loss + 0.05 * masked_supcon_loss(feat, y_b, em_b, tau=0.1)
                        loss = loss + 0.05 * masked_dann_loss(
                            feat, d_b, dom_head, lambd=1.0, eval_mask=em_b
                        )
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"Non-finite Tier 3 loss at {bb}/{model_name} s={seed} ep={epoch}")

                        (loss / float(grad_accum)).backward()
                        loss_sum += float(loss.item())
                        n_batches += 1

                        is_boundary = ((step_i + 1) % grad_accum == 0) or (step_i + 1 == len(batches))
                        if is_boundary:
                            torch.nn.utils.clip_grad_norm_(params, 1.0)
                            optimizer.step()
                            scheduler.step()
                            optimizer.zero_grad(set_to_none=True)

                    val_m = _evaluate_e2e_split(
                        wrapper, head, meld_dev, eval_bs, device, autocast_dtype, class_weights=class_weights
                    )
                    ep_s = time.perf_counter() - t_ep
                    val_wf1 = float(val_m["weighted_f1"])
                    if val_wf1 > best_val_wf1:
                        best_val_wf1 = val_wf1
                        best_epoch = epoch
                        best_lora = wrapper.lora_state_dict()
                        best_head = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

                    epoch_rows.append(
                        {
                            "tier": "tier3",
                            "protocol": "tier3_e2e_lora",
                            "backbone": bb,
                            "train_corpus": "meld+dailydialog_2400",
                            "eval_corpus": "meld_dev",
                            "model": model_name,
                            "seed": int(seed),
                            "gamma_min": 0.5 if model_name == "dsa_bilinear" else float("nan"),
                            "rank": 32 if model_name != "additive_128" else 0,
                            "budget": "2400_e2e",
                            "epoch": int(epoch),
                            "train_loss": float(loss_sum / max(1, n_batches)),
                            "val_loss": float(val_m["loss"]),
                            "val_macro_f1": float(val_m["macro_f1"]),
                            "val_weighted_f1": val_wf1,
                            "val_accuracy": float(val_m["accuracy"]),
                            "val_shift_f1": float(val_m["shift_f1"]),
                            "gate_mean": float(val_m["gate_mean"]),
                            "gate_min": float(val_m["gate_min"]),
                            "gate_std": float(val_m["gate_std"]),
                            "norm_q_pos": float(val_m["norm_q_pos"]),
                            "norm_q_neg": float(val_m["norm_q_neg"]),
                            "elapsed_s": float(ep_s),
                        }
                    )

                if best_lora is None or best_head is None:
                    raise RuntimeError(f"No best checkpoint saved for Tier 3 {bb}/{model_name} s={seed}")

                wrapper.load_lora_state_dict(best_lora, device=device)
                head.load_state_dict({k: v.to(device) for k, v in best_head.items()}, strict=True)

                meld_test_m = _evaluate_e2e_split(
                    wrapper, head, meld_test, eval_bs, device, autocast_dtype, return_predictions=True
                )
                dd_test_m = _evaluate_e2e_split(
                    wrapper, head, dd_test, eval_bs, device, autocast_dtype, return_predictions=True
                )
                peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))

                _atomic_save_npz(npz_meld_path, meld_test_m["predictions"])
                dd_preds = dd_test_m["predictions"]
                _atomic_save_npz(npz_dd_path, dd_preds)

                # Compute blind DailyDialog test slice [1000:] (6,740 turns) strictly from saved full preds
                dd_blind_m = compute_erc_metrics(
                    y_true=dd_preds["y_true"][1000:],
                    y_pred=dd_preds["y_pred"][1000:],
                    eval_mask=dd_preds["eval_mask"][1000:],
                    shift_true=dd_preds["shift_true"][1000:],
                    shift_pred=dd_preds["shift_pred"][1000:],
                    shift_valid=dd_preds["shift_valid"][1000:],
                    class_names=CANONICAL_7_NAMES,
                )

                run_rows = [
                    _make_run_row(bb, "meld_test", model_name, seed, head_params, best_epoch, meld_test_m, peak_vram_mb),
                    _make_run_row(bb, "dailydialog_test_full", model_name, seed, head_params, best_epoch, dd_test_m, peak_vram_mb),
                    _make_run_row(bb, "dailydialog_test_blind6740", model_name, seed, head_params, best_epoch, dd_blind_m, peak_vram_mb),
                ]
                _atomic_write_json({"run_rows": run_rows, "epoch_rows": epoch_rows}, json_path)
                print(
                    f"[T3] {bb}/{model_name} s={seed} best_ep={best_epoch} "
                    f"meld_mf1={meld_test_m['macro_f1']:.4f} dd_mf1={dd_test_m['macro_f1']:.4f} "
                    f"dd_sf1={dd_test_m['shift_f1']:.4f} g_min={epoch_rows[best_epoch-1]['gate_min']:.4f}",
                    flush=True,
                )

                del wrapper, head, dom_head, optimizer, scheduler
                gc.collect()
                torch.cuda.empty_cache()

    _consolidate_tier3_and_merged()
    print(f"[Tier3-DONE] Completed in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
