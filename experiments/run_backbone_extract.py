"""Tier 1: Task-adapted LoRA backbone training and float16 representation caching.

Trains rank-8 LoRA encoders (`Qwen/Qwen3-0.6B` and `roberta-base`, `local_files_only=True`)
with a neutral linear `[h_ctx; h_cur]` classifier on each corpus's official `train` split
(3 epochs on MELD/EmoryNLP/Friends/EmotionPush; 2 epochs on DailyDialog), selecting checkpoints
strictly by official `dev` weighted-F1 (zero test access).

Caches compact float16 `(h_ctx, h_cur)` and int32 `causal_ctx_idx` tensors for all splits
(preserving ALL turns, including EmotionLines `non-neutral`, so causal context indices are exact)
to:
  - `results/cache_features/{backbone}_{corpus}/{split}.npz`
  - `results/cache_features/{backbone}_zeroshot_from_meld/{corpus}_{split}.npz`
    (extracted via the MELD-adapted LoRA encoder for Protocols 2 & 3).

Supports incremental atomic per-corpus / per-split resume caching and dynamic length-bucketed padding.
"""
from __future__ import annotations

import argparse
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
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets_erc import DATA_ROOT_DEFAULT, EXPECTED_SPLIT_COUNTS, TurnRecord, load_corpus_split
from src.losses_metrics import compute_class_weights, compute_erc_metrics, masked_weighted_ce_loss
from src.models_dsa import BackboneLoRAWrapper, canonical_backbone_key, count_parameters
from src.train_eval import (
    CachedSplit,
    get_class_names_for_corpus,
    load_cached_split,
    records_to_metadata_arrays,
    save_cached_split,
    set_deterministic_seed,
)

BACKBONES: Tuple[str, ...] = ("qwen3", "roberta")
CORPORA: Tuple[str, ...] = ("meld", "dailydialog", "emorynlp", "friends", "emotionpush")
ZEROSHOT_TARGETS: Tuple[str, ...] = ("dailydialog", "emorynlp", "friends", "emotionpush")
EPOCHS_BY_CORPUS: Dict[str, int] = {
    "meld": 3,
    "dailydialog": 2,
    "emorynlp": 3,
    "friends": 3,
    "emotionpush": 3,
}
RESULTS_ROOT = PROJECT_ROOT / "results"
CACHE_ROOT = RESULTS_ROOT / "cache_features"
RAW_ROOT = RESULTS_ROOT / "raw"
MAX_CTX_LEN = 128
MAX_CUR_LEN = 64
SEED_TIER1 = 17
VRAM_SAFE_LIMIT_MB = 7.0 * 1024.0


def _atomic_save_cached_split(path: Path, split: CachedSplit) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp.npz")
    save_cached_split(tmp_path, split)
    os.replace(tmp_path, path)


def _atomic_torch_save(payload: Dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp.pt")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _atomic_write_json(payload: Dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp.json")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _is_cached_split_valid(path: Path, corpus: str, split: str, expected_dim: int) -> bool:
    if not path.is_file():
        return False
    exp_total = EXPECTED_SPLIT_COUNTS[(corpus, split)][0]
    cached = load_cached_split(path)
    return cached.num_turns == exp_total and cached.hidden_dim == expected_dim


def _build_length_bucketed_batches(
    records: Sequence[TurnRecord],
    batch_size: int,
    rng: random.Random,
    bucket_mult: int = 32,
) -> List[List[int]]:
    """Group valid indices into length-sorted buckets, shuffle within buckets, then shuffle batches."""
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


def _probe_qwen3_batch_size(
    wrapper: BackboneLoRAWrapper,
    probe_head: nn.Linear,
    records: Sequence[TurnRecord],
    device: torch.device,
    autocast_dtype: torch.dtype,
) -> Tuple[int, int]:
    """Test bs=32 on worst-case longest records; fall back to bs=16, ga=2 if VRAM > 7.0 GB."""
    longest_idx = sorted(
        range(len(records)),
        key=lambda i: len(records[i].context_text) + len(records[i].current_text),
        reverse=True,
    )[:32]
    sub = [records[i] for i in longest_idx]
    wrapper.train()
    probe_head.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        h_ctx = wrapper.encode_texts(
            [r.context_text for r in sub], max_length=MAX_CTX_LEN, device=device, autocast_dtype=autocast_dtype
        )
        h_cur = wrapper.encode_texts(
            [r.current_text for r in sub], max_length=MAX_CUR_LEN, device=device, autocast_dtype=autocast_dtype
        )
        logits = probe_head(torch.cat([h_ctx, h_cur], dim=-1))
        loss = logits.sum() * 0.0 + logits.pow(2).mean()
        loss.backward()
        peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        wrapper.zero_grad(set_to_none=True)
        probe_head.zero_grad(set_to_none=True)
        del h_ctx, h_cur, logits, loss
        gc.collect()
        torch.cuda.empty_cache()
        if peak_mb <= VRAM_SAFE_LIMIT_MB:
            return 32, 1
        return 16, 2
    except torch.cuda.OutOfMemoryError:
        wrapper.zero_grad(set_to_none=True)
        probe_head.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        return 16, 2


@torch.no_grad()
def _eval_linear_probe(
    wrapper: BackboneLoRAWrapper,
    probe_head: nn.Linear,
    dev_records: Sequence[TurnRecord],
    eval_bs: int,
    device: torch.device,
    autocast_dtype: torch.dtype,
    class_names: Sequence[str],
) -> Dict[str, float]:
    wrapper.eval()
    probe_head.eval()
    order = sorted(
        range(len(dev_records)),
        key=lambda i: len(dev_records[i].context_text) + len(dev_records[i].current_text),
    )
    preds = np.empty(len(dev_records), dtype=np.int64)
    y_true = np.asarray([r.label for r in dev_records], dtype=np.int64)
    eval_mask = np.ones(len(dev_records), dtype=bool)

    for s in range(0, len(order), eval_bs):
        b_idx = order[s : s + eval_bs]
        sub = [dev_records[i] for i in b_idx]
        h_ctx = wrapper.encode_texts(
            [r.context_text for r in sub], max_length=MAX_CTX_LEN, device=device, autocast_dtype=autocast_dtype
        )
        h_cur = wrapper.encode_texts(
            [r.current_text for r in sub], max_length=MAX_CUR_LEN, device=device, autocast_dtype=autocast_dtype
        )
        logits = probe_head(torch.cat([h_ctx, h_cur], dim=-1))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite logits during Tier 1 dev probe evaluation")
        preds[b_idx] = logits.argmax(dim=-1).cpu().numpy()

    m = compute_erc_metrics(y_true=y_true, y_pred=preds, eval_mask=eval_mask, class_names=class_names)
    return {
        "macro_f1": float(m["macro_f1"]),
        "weighted_f1": float(m["weighted_f1"]),
        "accuracy": float(m["accuracy"]),
    }


def _train_backbone_lora_for_corpus(
    backbone: str,
    corpus: str,
    device: torch.device,
    autocast_dtype: torch.dtype,
    ckpt_path: Path,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    """Fine-tune rank-8 LoRA + neutral linear probe on train split, select by dev weighted-F1."""
    bb_key = canonical_backbone_key(backbone)
    if ckpt_path.is_file():
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "lora_state_dict" in payload and "summary" in payload:
            return payload["lora_state_dict"], payload["summary"]

    set_deterministic_seed(SEED_TIER1)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    all_train = load_corpus_split(corpus, "train", DATA_ROOT_DEFAULT)
    all_dev = load_corpus_split(corpus, "dev", DATA_ROOT_DEFAULT)
    train_valid = [r for r in all_train if r.eval_mask]
    dev_valid = [r for r in all_dev if r.eval_mask]
    if not train_valid or not dev_valid:
        raise ValueError(f"Empty valid train/dev records for {corpus}")

    class_names = get_class_names_for_corpus(corpus)
    num_classes = len(class_names)
    epochs = EPOCHS_BY_CORPUS[corpus]

    wrapper = BackboneLoRAWrapper(
        backbone=bb_key,
        dtype=autocast_dtype,
        local_files_only=True,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        gradient_checkpointing=False,
    ).to(device)
    dim = wrapper.hidden_size
    probe_head = nn.Linear(dim * 2, num_classes).to(device)

    if bb_key == "qwen3":
        batch_size, grad_accum = _probe_qwen3_batch_size(
            wrapper, probe_head, train_valid, device, autocast_dtype
        )
        eval_bs = 64
    else:
        batch_size, grad_accum = 64, 1
        eval_bs = 128

    # Re-seed cleanly after probe so training init/order is deterministic
    set_deterministic_seed(SEED_TIER1)
    probe_head = nn.Linear(dim * 2, num_classes).to(device)
    labels_t = torch.tensor([r.label for r in train_valid], dtype=torch.long)
    eval_mask_t = torch.ones(len(train_valid), dtype=torch.bool)
    class_weights = compute_class_weights(labels_t, eval_mask_t, num_classes=num_classes).to(device)

    params = list(wrapper.trainable_lora_parameters()) + list(probe_head.parameters())
    optimizer = torch.optim.AdamW(params, lr=2e-4, weight_decay=1e-3)
    steps_per_epoch = math.ceil(math.ceil(len(train_valid) / batch_size) / grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs * steps_per_epoch)
    )

    best_dev_wf1 = -1.0
    best_epoch = 0
    best_lora_state: Dict[str, torch.Tensor] | None = None
    epoch_history: List[Dict[str, object]] = []
    t_total_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        rng = random.Random(SEED_TIER1 + epoch * 1009)
        batches = _build_length_bucketed_batches(train_valid, batch_size=batch_size, rng=rng)
        wrapper.train()
        probe_head.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_batches = 0

        for step_i, b_idx in enumerate(batches):
            sub = [train_valid[i] for i in b_idx]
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
            logits = probe_head(torch.cat([h_ctx, h_cur], dim=-1))
            y_b = labels_t[b_idx].to(device, non_blocking=True)
            em_b = eval_mask_t[b_idx].to(device, non_blocking=True)
            loss = masked_weighted_ce_loss(
                logits, y_b, em_b, weight=class_weights, label_smoothing=0.05
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite Tier 1 loss at {bb_key}/{corpus} ep {epoch}")

            (loss / float(grad_accum)).backward()
            loss_sum += float(loss.item())
            n_batches += 1

            is_boundary = ((step_i + 1) % grad_accum == 0) or (step_i + 1 == len(batches))
            if is_boundary:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        dev_m = _eval_linear_probe(
            wrapper, probe_head, dev_valid, eval_bs, device, autocast_dtype, class_names
        )
        ep_s = time.perf_counter() - t_ep
        if dev_m["weighted_f1"] > best_dev_wf1:
            best_dev_wf1 = dev_m["weighted_f1"]
            best_epoch = epoch
            best_lora_state = wrapper.lora_state_dict()

        rec_ep = {
            "epoch": epoch,
            "train_loss": round(loss_sum / max(1, n_batches), 5),
            "dev_macro_f1": round(dev_m["macro_f1"], 5),
            "dev_weighted_f1": round(dev_m["weighted_f1"], 5),
            "dev_accuracy": round(dev_m["accuracy"], 5),
            "elapsed_s": round(ep_s, 2),
        }
        epoch_history.append(rec_ep)
        print(
            f"[Tier1-Train] {bb_key}/{corpus} ep={epoch}/{epochs} "
            f"loss={rec_ep['train_loss']:.4f} dev_wf1={rec_ep['dev_weighted_f1']:.4f} "
            f"dev_mf1={rec_ep['dev_macro_f1']:.4f} ({ep_s:.1f}s)",
            flush=True,
        )

    if best_lora_state is None:
        raise RuntimeError(f"Failed to save best LoRA state for {bb_key}/{corpus}")

    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
    summary: Dict[str, object] = {
        "backbone": bb_key,
        "corpus": corpus,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "train_valid_turns": len(train_valid),
        "dev_valid_turns": len(dev_valid),
        "lora_trainable_params": count_parameters(wrapper.encoder, trainable_only=True),
        "best_epoch": best_epoch,
        "best_dev_weighted_f1": round(best_dev_wf1, 6),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "train_elapsed_s": round(time.perf_counter() - t_total_start, 2),
        "epoch_history": epoch_history,
    }
    _atomic_torch_save({"lora_state_dict": best_lora_state, "summary": summary}, ckpt_path)

    del wrapper, probe_head, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    return best_lora_state, summary


@torch.no_grad()
def _extract_split_features(
    wrapper: BackboneLoRAWrapper,
    corpus: str,
    split: str,
    out_path: Path,
    eval_bs: int,
    device: torch.device,
    autocast_dtype: torch.dtype,
) -> Dict[str, object]:
    """Extract float16 (h_ctx, h_cur) for ALL turns (preserving EmotionLines non-neutral)."""
    dim = wrapper.hidden_size
    if _is_cached_split_valid(out_path, corpus, split, dim):
        return {"path": str(out_path), "status": "resumed", "turns": EXPECTED_SPLIT_COUNTS[(corpus, split)][0]}

    t0 = time.perf_counter()
    records = load_corpus_split(corpus, split, DATA_ROOT_DEFAULT)
    n = len(records)
    meta = records_to_metadata_arrays(records)

    # Sort indices by length for fast minimal-padding inference, then scatter back to chronological order
    order = sorted(
        range(n),
        key=lambda i: len(records[i].context_text) + len(records[i].current_text),
    )
    h_ctx_all = torch.empty((n, dim), dtype=torch.float16)
    h_cur_all = torch.empty((n, dim), dtype=torch.float16)

    wrapper.eval()
    for s in range(0, n, eval_bs):
        b_idx = order[s : s + eval_bs]
        sub = [records[i] for i in b_idx]
        hc = wrapper.encode_texts(
            [r.context_text for r in sub],
            max_length=MAX_CTX_LEN,
            device=device,
            autocast_dtype=autocast_dtype,
        )
        ho = wrapper.encode_texts(
            [r.current_text for r in sub],
            max_length=MAX_CUR_LEN,
            device=device,
            autocast_dtype=autocast_dtype,
        )
        if not torch.isfinite(hc).all() or not torch.isfinite(ho).all():
            raise FloatingPointError(f"Non-finite extracted features on {corpus}/{split}")
        idx_t = torch.tensor(b_idx, dtype=torch.long)
        h_ctx_all[idx_t] = hc.half().cpu()
        h_cur_all[idx_t] = ho.half().cpu()

    cached = CachedSplit(
        h_ctx=h_ctx_all,
        h_cur=h_cur_all,
        causal_ctx_idx=torch.from_numpy(meta["causal_ctx_idx"]),
        speaker_ids=torch.from_numpy(meta["speaker_ids"]),
        dialog_ids=meta["dialog_ids"],
        labels=torch.from_numpy(meta["labels"]).long(),
        eval_mask=torch.from_numpy(meta["eval_mask"]).bool(),
        shift_labels=torch.from_numpy(meta["shift_labels"]).long(),
        shift_valid=torch.from_numpy(meta["shift_valid"]).bool(),
        label_5class=torch.from_numpy(meta["label_5class"]).long(),
        eval_mask_5class=torch.from_numpy(meta["eval_mask_5class"]).bool(),
        shift_label_5class=torch.from_numpy(meta["shift_label_5class"]).long(),
        shift_valid_5class=torch.from_numpy(meta["shift_valid_5class"]).bool(),
    )
    _atomic_save_cached_split(out_path, cached)
    dt = time.perf_counter() - t0
    print(f"[Tier1-Extract] {wrapper.backbone_key} {corpus}/{split} n={n} -> {out_path.name} ({dt:.1f}s)", flush=True)
    return {"path": str(out_path), "status": "extracted", "turns": n, "elapsed_s": round(dt, 2)}


def _extract_corpus_splits_with_lora(
    backbone: str,
    lora_state: Dict[str, torch.Tensor],
    targets: Sequence[Tuple[str, str, Path]],
    device: torch.device,
    autocast_dtype: torch.dtype,
) -> List[Dict[str, object]]:
    bb_key = canonical_backbone_key(backbone)
    eval_bs = 64 if bb_key == "qwen3" else 128

    # Check if all target files are already cached before loading model weights
    expected_dim = 1024 if bb_key == "qwen3" else 768
    pending = [
        (c, sp, p) for (c, sp, p) in targets if not _is_cached_split_valid(p, c, sp, expected_dim)
    ]
    if not pending:
        return [
            {"path": str(p), "status": "resumed", "turns": EXPECTED_SPLIT_COUNTS[(c, sp)][0]}
            for (c, sp, p) in targets
        ]

    wrapper = BackboneLoRAWrapper(
        backbone=bb_key,
        dtype=autocast_dtype,
        local_files_only=True,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        gradient_checkpointing=False,
    ).to(device)
    wrapper.load_lora_state_dict(lora_state, device=device)

    out: List[Dict[str, object]] = []
    for corpus, split, path in targets:
        out.append(_extract_split_features(wrapper, corpus, split, path, eval_bs, device, autocast_dtype))

    del wrapper
    gc.collect()
    torch.cuda.empty_cache()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier 1 LoRA training & representation extraction.")
    parser.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=list(BACKBONES))
    parser.add_argument("--corpora", nargs="+", default=list(CORPORA), choices=list(CORPORA))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for run_backbone_extract.py")

    device = torch.device("cuda:0")
    autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    RAW_ROOT.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    summaries: Dict[str, object] = {}

    for bb in args.backbones:
        meld_lora_state: Dict[str, torch.Tensor] | None = None
        for corpus in args.corpora:
            cache_dir = CACHE_ROOT / f"{bb}_{corpus}"
            ckpt_path = cache_dir / "lora_ckpt.pt"
            lora_state, train_summary = _train_backbone_lora_for_corpus(
                backbone=bb,
                corpus=corpus,
                device=device,
                autocast_dtype=autocast_dtype,
                ckpt_path=ckpt_path,
            )
            if corpus == "meld":
                meld_lora_state = lora_state

            targets = [
                (corpus, sp, cache_dir / f"{sp}.npz")
                for sp in ("train", "dev", "test")
            ]
            ext_info = _extract_corpus_splits_with_lora(
                backbone=bb,
                lora_state=lora_state,
                targets=targets,
                device=device,
                autocast_dtype=autocast_dtype,
            )
            summaries[f"{bb}_{corpus}"] = {
                "train": train_summary,
                "extract": ext_info,
            }

        # Zero-shot & adaptation features extracted via MELD-adapted LoRA encoder
        if meld_lora_state is None:
            meld_ckpt = CACHE_ROOT / f"{bb}_meld" / "lora_ckpt.pt"
            if not meld_ckpt.is_file():
                raise FileNotFoundError(f"MELD LoRA checkpoint missing for {bb}: {meld_ckpt}")
            meld_lora_state = torch.load(meld_ckpt, map_location="cpu", weights_only=False)["lora_state_dict"]

        zs_dir = CACHE_ROOT / f"{bb}_zeroshot_from_meld"
        zs_targets = [
            (c, sp, zs_dir / f"{c}_{sp}.npz")
            for c in ZEROSHOT_TARGETS
            for sp in ("train", "dev", "test")
        ]
        zs_ext = _extract_corpus_splits_with_lora(
            backbone=bb,
            lora_state=meld_lora_state,
            targets=zs_targets,
            device=device,
            autocast_dtype=autocast_dtype,
        )
        summaries[f"{bb}_zeroshot_from_meld"] = zs_ext

    final_report = {
        "gpu": torch.cuda.get_device_name(device),
        "autocast_dtype": str(autocast_dtype).replace("torch.", ""),
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "runs": summaries,
        "status": "PASS",
    }
    _atomic_write_json(final_report, RAW_ROOT / "tier1_backbone_summary.json")
    print(f"[Tier1-DONE] Completed in {final_report['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
