"""Deterministic seeded trainers, cached evaluation helpers, and CUDA latency/VRAM profiler.

Supports:
  - Tier 2 cached representation training & evaluation across all 7 models
    (including causal window gathering for BiGRU-Context & GraphAttn-Context)
  - Protocol 1 (in-domain), Protocol 2 (zero-shot transfer), Protocol 3 (adaptation + ablations)
  - Per-epoch structured logging matching SPEC.md §4.3
  - Per-turn .npz prediction & activation export (gate_vals, q_pos_norm, q_neg_norm)
  - RTX A2000 CUDA event latency (ms/turn over 1,000 turns) & peak VRAM (MB) profiling

Fail-closed policy: zero silent fallbacks; NaNs, empty masks, or invalid shapes raise immediately.
"""
from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from .datasets_erc import CANONICAL_7_NAMES, EMORY_WILLCOX_NAMES, TurnRecord
from .losses_metrics import (
    build_grl_domain_head,
    compute_class_weights,
    compute_erc_metrics,
    evaluate_aligned_5class,
    masked_dann_loss,
    masked_shift_bce_loss,
    masked_supcon_loss,
    masked_weighted_ce_loss,
)


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def records_to_metadata_arrays(
    records: Sequence[TurnRecord],
    max_window: int = 9,
) -> Dict[str, np.ndarray]:
    """Convert TurnRecord sequence into compact numpy arrays for caching & batching."""
    if not records:
        raise ValueError("Cannot convert empty TurnRecord sequence")
    n = len(records)
    causal_ctx_idx = np.full((n, max_window), -1, dtype=np.int32)

    speaker_vocab: Dict[str, int] = {}
    speaker_ids = np.empty(n, dtype=np.int32)
    dialog_ids = np.empty(n, dtype=object)
    labels = np.empty(n, dtype=np.int64)
    eval_mask = np.empty(n, dtype=bool)
    shift_labels = np.empty(n, dtype=np.int64)
    shift_valid = np.empty(n, dtype=bool)
    label_5class = np.empty(n, dtype=np.int64)
    eval_mask_5class = np.empty(n, dtype=bool)
    shift_label_5class = np.empty(n, dtype=np.int64)
    shift_valid_5class = np.empty(n, dtype=bool)

    for i, r in enumerate(records):
        win = r.causal_ctx_indices
        if not win or len(win) > max_window:
            raise ValueError(
                f"Invalid causal_ctx_indices length {len(win)} at index {i} (expected 1..{max_window})"
            )
        if win[-1] != i or any(j < 0 or j > i for j in win):
            raise ValueError(f"Causal constraint violated at index {i}: {win}")
        causal_ctx_idx[i, : len(win)] = np.asarray(win, dtype=np.int32)

        if r.speaker not in speaker_vocab:
            speaker_vocab[r.speaker] = len(speaker_vocab)
        speaker_ids[i] = speaker_vocab[r.speaker]
        dialog_ids[i] = r.dialog_id
        labels[i] = r.label
        eval_mask[i] = r.eval_mask
        shift_labels[i] = r.shift_label
        shift_valid[i] = r.shift_valid
        label_5class[i] = r.label_5class
        eval_mask_5class[i] = r.eval_mask_5class
        shift_label_5class[i] = r.shift_label_5class
        shift_valid_5class[i] = r.shift_valid_5class

    return {
        "causal_ctx_idx": causal_ctx_idx,
        "speaker_ids": speaker_ids,
        "dialog_ids": dialog_ids.astype(str),
        "labels": labels,
        "eval_mask": eval_mask,
        "shift_labels": shift_labels,
        "shift_valid": shift_valid,
        "label_5class": label_5class,
        "eval_mask_5class": eval_mask_5class,
        "shift_label_5class": shift_label_5class,
        "shift_valid_5class": shift_valid_5class,
    }


@dataclass
class CachedSplit:
    """In-memory representation of a cached split for Tier 2 training/evaluation."""

    h_ctx: torch.Tensor
    h_cur: torch.Tensor
    causal_ctx_idx: torch.Tensor
    speaker_ids: torch.Tensor
    dialog_ids: np.ndarray
    labels: torch.Tensor
    eval_mask: torch.Tensor
    shift_labels: torch.Tensor
    shift_valid: torch.Tensor
    label_5class: torch.Tensor
    eval_mask_5class: torch.Tensor
    shift_label_5class: torch.Tensor
    shift_valid_5class: torch.Tensor

    def __post_init__(self) -> None:
        n = self.h_ctx.size(0)
        if n == 0:
            raise ValueError("CachedSplit cannot be empty")
        if self.h_cur.shape != self.h_ctx.shape:
            raise ValueError(f"h_cur shape {tuple(self.h_cur.shape)} != h_ctx {tuple(self.h_ctx.shape)}")
        if not torch.isfinite(self.h_ctx).all() or not torch.isfinite(self.h_cur).all():
            raise FloatingPointError("Non-finite values in cached h_ctx or h_cur")
        if self.causal_ctx_idx.ndim != 2 or self.causal_ctx_idx.size(0) != n:
            raise ValueError(f"Invalid causal_ctx_idx shape {tuple(self.causal_ctx_idx.shape)}")
        if (
            self.speaker_ids.size(0) != n
            or len(self.dialog_ids) != n
            or self.labels.size(0) != n
            or self.eval_mask.size(0) != n
            or self.shift_labels.size(0) != n
            or self.shift_valid.size(0) != n
        ):
            raise ValueError("Length mismatch among CachedSplit tensors")

        mask = self.causal_ctx_idx >= 0
        if not mask[:, 0].all():
            raise ValueError("causal_ctx_idx column 0 must always be valid (>= 0)")
        if mask.size(1) > 1 and not (mask[:, 1:].long() <= mask[:, :-1].long()).all():
            raise ValueError("causal_ctx_idx must be right-padded with -1")
        lengths = mask.long().sum(dim=1)
        last_idx = self.causal_ctx_idx[torch.arange(n, device=self.causal_ctx_idx.device), lengths - 1]
        if not torch.equal(last_idx, torch.arange(n, dtype=last_idx.dtype, device=last_idx.device)):
            raise ValueError("causal_ctx_idx last valid element must equal current turn index")

    def to(self, device: torch.device) -> "CachedSplit":
        return CachedSplit(
            h_ctx=self.h_ctx.to(device, non_blocking=True),
            h_cur=self.h_cur.to(device, non_blocking=True),
            causal_ctx_idx=self.causal_ctx_idx.to(device, non_blocking=True),
            speaker_ids=self.speaker_ids.to(device, non_blocking=True),
            dialog_ids=self.dialog_ids,
            labels=self.labels.to(device, non_blocking=True),
            eval_mask=self.eval_mask.to(device, non_blocking=True),
            shift_labels=self.shift_labels.to(device, non_blocking=True),
            shift_valid=self.shift_valid.to(device, non_blocking=True),
            label_5class=self.label_5class.to(device, non_blocking=True),
            eval_mask_5class=self.eval_mask_5class.to(device, non_blocking=True),
            shift_label_5class=self.shift_label_5class.to(device, non_blocking=True),
            shift_valid_5class=self.shift_valid_5class.to(device, non_blocking=True),
        )

    @property
    def num_turns(self) -> int:
        return int(self.h_ctx.size(0))

    @property
    def hidden_dim(self) -> int:
        return int(self.h_ctx.size(1))


def save_cached_split(path: Path, split: CachedSplit) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        h_ctx=split.h_ctx.detach().cpu().numpy().astype(np.float16),
        h_cur=split.h_cur.detach().cpu().numpy().astype(np.float16),
        causal_ctx_idx=split.causal_ctx_idx.detach().cpu().numpy().astype(np.int32),
        speaker_ids=split.speaker_ids.detach().cpu().numpy().astype(np.int32),
        dialog_ids=np.asarray(split.dialog_ids, dtype=str),
        labels=split.labels.detach().cpu().numpy().astype(np.int64),
        eval_mask=split.eval_mask.detach().cpu().numpy().astype(bool),
        shift_labels=split.shift_labels.detach().cpu().numpy().astype(np.int64),
        shift_valid=split.shift_valid.detach().cpu().numpy().astype(bool),
        label_5class=split.label_5class.detach().cpu().numpy().astype(np.int64),
        eval_mask_5class=split.eval_mask_5class.detach().cpu().numpy().astype(bool),
        shift_label_5class=split.shift_label_5class.detach().cpu().numpy().astype(np.int64),
        shift_valid_5class=split.shift_valid_5class.detach().cpu().numpy().astype(bool),
    )


def load_cached_split(path: Path) -> CachedSplit:
    if not path.is_file():
        raise FileNotFoundError(f"Cached split missing: {path}")
    with np.load(path, allow_pickle=False) as z:
        required = (
            "h_ctx",
            "h_cur",
            "causal_ctx_idx",
            "speaker_ids",
            "dialog_ids",
            "labels",
            "eval_mask",
            "shift_labels",
            "shift_valid",
            "label_5class",
            "eval_mask_5class",
            "shift_label_5class",
            "shift_valid_5class",
        )
        for k in required:
            if k not in z:
                raise KeyError(f"Missing required key {k!r} in cached split {path}")
        return CachedSplit(
            h_ctx=torch.from_numpy(np.array(z["h_ctx"], dtype=np.float16)),
            h_cur=torch.from_numpy(np.array(z["h_cur"], dtype=np.float16)),
            causal_ctx_idx=torch.from_numpy(np.array(z["causal_ctx_idx"], dtype=np.int32)),
            speaker_ids=torch.from_numpy(np.array(z["speaker_ids"], dtype=np.int32)),
            dialog_ids=np.array(z["dialog_ids"], dtype=str),
            labels=torch.from_numpy(np.array(z["labels"], dtype=np.int64)),
            eval_mask=torch.from_numpy(np.array(z["eval_mask"], dtype=bool)),
            shift_labels=torch.from_numpy(np.array(z["shift_labels"], dtype=np.int64)),
            shift_valid=torch.from_numpy(np.array(z["shift_valid"], dtype=bool)),
            label_5class=torch.from_numpy(np.array(z["label_5class"], dtype=np.int64)),
            eval_mask_5class=torch.from_numpy(np.array(z["eval_mask_5class"], dtype=bool)),
            shift_label_5class=torch.from_numpy(np.array(z["shift_label_5class"], dtype=np.int64)),
            shift_valid_5class=torch.from_numpy(np.array(z["shift_valid_5class"], dtype=bool)),
        )


def gather_causal_windows(
    split: CachedSplit,
    batch_idx: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather dynamic causal windows [B, L_max<=9, d] on-the-fly from cached h_cur."""
    src_dev = split.h_cur.device
    idx_src = batch_idx.to(src_dev, non_blocking=True).long()
    ctx_idx = split.causal_ctx_idx[idx_src]  # [B, 9]
    seq_mask_full = ctx_idx >= 0
    max_len = int(seq_mask_full.sum(dim=1).max().item())
    ctx_trim = ctx_idx[:, :max_len]
    seq_mask = seq_mask_full[:, :max_len]
    safe_idx = ctx_trim.clamp_min(0).long()

    h_seq = split.h_cur[safe_idx].float()
    h_seq = h_seq * seq_mask.unsqueeze(-1).float()
    seq_speakers = split.speaker_ids[safe_idx].long()
    seq_speakers = seq_speakers.masked_fill(~seq_mask, 0)

    return (
        h_seq.to(device, non_blocking=True),
        seq_mask.to(device, non_blocking=True),
        seq_speakers.to(device, non_blocking=True),
    )


def forward_head_cached(
    head: nn.Module,
    split: CachedSplit,
    batch_idx: torch.Tensor,
    device: torch.device,
    return_aux: bool = False,
):
    """Unified forward call for pairwise or causal-context heads from CachedSplit."""
    if getattr(head, "is_context_model", False):
        h_seq, seq_mask, seq_speakers = gather_causal_windows(split, batch_idx, device)
        return head(h_seq, seq_mask, seq_speakers=seq_speakers, return_aux=return_aux)
    src_dev = split.h_ctx.device
    idx_src = batch_idx.to(src_dev, non_blocking=True).long()
    h_ctx = split.h_ctx[idx_src].to(device, non_blocking=True).float()
    h_cur = split.h_cur[idx_src].to(device, non_blocking=True).float()
    return head(h_ctx, h_cur, return_aux=return_aux)


def _extract_batch_aux_arrays(
    aux: Dict[str, torch.Tensor],
    batch_size: int,
) -> Dict[str, np.ndarray]:
    nan_vec = np.full(batch_size, np.nan, dtype=np.float32)

    if "g_pos" in aux and "g_neg" in aux:
        g_cat = torch.cat([aux["g_pos"].detach(), aux["g_neg"].detach()], dim=-1).float()
        gate_vals = g_cat.mean(dim=-1).cpu().numpy().astype(np.float32)
        gate_min_vals = g_cat.min(dim=-1).values.cpu().numpy().astype(np.float32)
        gate_all = g_cat.cpu().numpy().astype(np.float32)
    elif "g_pos" in aux:
        g_pos = aux["g_pos"].detach().float()
        gate_vals = g_pos.mean(dim=-1).cpu().numpy().astype(np.float32)
        gate_min_vals = g_pos.min(dim=-1).values.cpu().numpy().astype(np.float32)
        gate_all = g_pos.cpu().numpy().astype(np.float32)
    else:
        gate_vals = nan_vec.copy()
        gate_min_vals = nan_vec.copy()
        gate_all = np.empty((batch_size, 0), dtype=np.float32)

    if "q_pos" in aux:
        q_pos_norm = aux["q_pos"].detach().float().norm(dim=-1).cpu().numpy().astype(np.float32)
    else:
        q_pos_norm = nan_vec.copy()

    if "q_neg" in aux:
        q_neg_norm = aux["q_neg"].detach().float().norm(dim=-1).cpu().numpy().astype(np.float32)
    else:
        q_neg_norm = nan_vec.copy()

    return {
        "gate_vals": gate_vals,
        "gate_min_vals": gate_min_vals,
        "gate_all": gate_all,
        "q_pos_norm": q_pos_norm,
        "q_neg_norm": q_neg_norm,
    }


def _summarize_aux_arrays(
    gate_all_list: List[np.ndarray],
    q_pos_list: List[np.ndarray],
    q_neg_list: List[np.ndarray],
) -> Dict[str, float]:
    if gate_all_list and gate_all_list[0].shape[1] > 0:
        g = np.concatenate(gate_all_list, axis=0)
        gate_mean = float(np.mean(g))
        gate_min = float(np.min(g))
        gate_std = float(np.std(g))
    else:
        gate_mean = float("nan")
        gate_min = float("nan")
        gate_std = float("nan")

    q_pos = np.concatenate(q_pos_list, axis=0)
    norm_q_pos = float(np.mean(q_pos)) if np.isfinite(q_pos).all() else float("nan")

    q_neg = np.concatenate(q_neg_list, axis=0)
    norm_q_neg = float(np.mean(q_neg)) if np.isfinite(q_neg).all() else float("nan")

    return {
        "gate_mean": gate_mean,
        "gate_min": gate_min,
        "gate_std": gate_std,
        "norm_q_pos": norm_q_pos,
        "norm_q_neg": norm_q_neg,
    }


def evaluate_cached_split(
    head: nn.Module,
    split: CachedSplit,
    device: torch.device,
    batch_size: int = 256,
    class_names: Sequence[str] = CANONICAL_7_NAMES,
    class_weights: Optional[torch.Tensor] = None,
    label_smoothing: float = 0.05,
    shift_loss_weight: float = 0.25,
    return_predictions: bool = False,
    aligned_5class: bool = False,
) -> Dict[str, object]:
    """Evaluate a head on a CachedSplit with exact masked metrics and optional .npz export."""
    head.eval()
    n = split.num_turns
    logits_list: List[np.ndarray] = []
    shift_logits_list: List[np.ndarray] = []
    gate_vals_list: List[np.ndarray] = []
    gate_all_list: List[np.ndarray] = []
    q_pos_list: List[np.ndarray] = []
    q_neg_list: List[np.ndarray] = []
    total_loss_sum = 0.0
    total_eval_turns = 0

    with torch.no_grad():
        lbl_dev = split.labels.device
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b_idx = torch.arange(start, end, dtype=torch.long, device=lbl_dev)
            logits, shift_logits, _, aux = forward_head_cached(
                head, split, b_idx, device, return_aux=True
            )
            if not torch.isfinite(logits).all() or not torch.isfinite(shift_logits).all():
                raise FloatingPointError("Non-finite logits during evaluation")

            y_b = split.labels[b_idx].to(device, non_blocking=True)
            em_b = split.eval_mask[b_idx].to(device, non_blocking=True)
            sy_b = split.shift_labels[b_idx].to(device, non_blocking=True)
            sv_b = split.shift_valid[b_idx].to(device, non_blocking=True)

            if em_b.any():
                ce = masked_weighted_ce_loss(
                    logits, y_b, em_b, weight=class_weights, label_smoothing=label_smoothing
                )
                sbce = masked_shift_bce_loss(shift_logits, sy_b, sv_b, require_valid=False)
                b_loss = float((ce + shift_loss_weight * sbce).item())
                n_em = int(em_b.sum().item())
                total_loss_sum += b_loss * n_em
                total_eval_turns += n_em

            logits_list.append(logits.detach().cpu().numpy().astype(np.float32))
            shift_logits_list.append(shift_logits.detach().cpu().numpy().astype(np.float32))
            aux_np = _extract_batch_aux_arrays(aux, end - start)
            gate_vals_list.append(aux_np["gate_vals"])
            gate_all_list.append(aux_np["gate_all"])
            q_pos_list.append(aux_np["q_pos_norm"])
            q_neg_list.append(aux_np["q_neg_norm"])

    if total_eval_turns == 0:
        raise ValueError("Evaluation split had zero valid turns in eval_mask")

    logits_np = np.concatenate(logits_list, axis=0)
    shift_logits_np = np.concatenate(shift_logits_list, axis=0)
    y_pred = np.argmax(logits_np, axis=-1).astype(np.int64)
    shift_pred = (shift_logits_np >= 0.0).astype(np.int64)

    y_true = split.labels.cpu().numpy()
    eval_mask = split.eval_mask.cpu().numpy()
    shift_true = split.shift_labels.cpu().numpy()
    shift_valid = split.shift_valid.cpu().numpy()

    metrics = compute_erc_metrics(
        y_true=y_true,
        y_pred=y_pred,
        eval_mask=eval_mask,
        shift_true=shift_true,
        shift_pred=shift_pred,
        shift_valid=shift_valid,
        class_names=class_names,
    )
    metrics["loss"] = float(total_loss_sum / total_eval_turns)
    metrics.update(_summarize_aux_arrays(gate_all_list, q_pos_list, q_neg_list))

    if aligned_5class:
        aligned = evaluate_aligned_5class(
            logits_7=logits_np,
            y_true_5=split.label_5class.cpu().numpy(),
            eval_mask_5=split.eval_mask_5class.cpu().numpy(),
            shift_true_5=split.shift_label_5class.cpu().numpy(),
            shift_pred=shift_pred,
            shift_valid_5=split.shift_valid_5class.cpu().numpy(),
            shift_true_native=shift_true,
            shift_valid_native=shift_valid,
        )
        metrics["aligned_5class"] = aligned

    if return_predictions:
        logits_64 = logits_np.astype(np.float64)
        max_l = np.max(logits_64, axis=-1, keepdims=True)
        exp_l = np.exp(logits_64 - max_l)
        probs = (exp_l / np.sum(exp_l, axis=-1, keepdims=True)).astype(np.float32)

        metrics["predictions"] = {
            "y_true": y_true.astype(np.int64),
            "y_pred": y_pred.astype(np.int64),
            "eval_mask": eval_mask.astype(bool),
            "shift_true": shift_true.astype(np.int64),
            "shift_pred": shift_pred.astype(np.int64),
            "shift_valid": shift_valid.astype(bool),
            "dialog_ids": np.asarray(split.dialog_ids, dtype=str),
            "probs_or_margin": probs,
            "logits": logits_np,
            "shift_logits": shift_logits_np,
            "gate_vals": np.concatenate(gate_vals_list, axis=0),
            "q_pos_norm": np.concatenate(q_pos_list, axis=0),
            "q_neg_norm": np.concatenate(q_neg_list, axis=0),
        }

    return metrics


def select_first_budget_indices(
    split: CachedSplit,
    budget: Optional[int],
) -> np.ndarray:
    """Select indices for Protocol 3 target budget B (or all turns if budget is None)."""
    valid_idx = np.flatnonzero(split.eval_mask.cpu().numpy())
    if len(valid_idx) == 0:
        raise ValueError("Training split has zero valid turns")
    if budget is None or budget < 0 or budget >= len(valid_idx):
        return np.arange(split.num_turns, dtype=np.int64)
    if budget == 0:
        return np.empty(0, dtype=np.int64)
    # Deterministic chronological prefix of first B valid turns
    return valid_idx[:budget].astype(np.int64)


def train_tier2_head(
    head: nn.Module,
    train_split: CachedSplit,
    val_split: CachedSplit,
    test_split: CachedSplit,
    device: torch.device,
    seed: int,
    class_names: Sequence[str] = CANONICAL_7_NAMES,
    epochs: int = 15,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    label_smoothing: float = 0.05,
    shift_loss_weight: float = 0.25,
    supcon_weight: float = 0.05,
    supcon_tau: float = 0.1,
    dann_weight: float = 0.0,
    domain_labels: Optional[torch.Tensor] = None,
    train_indices: Optional[np.ndarray] = None,
    init_state_dict: Optional[Dict[str, torch.Tensor]] = None,
    aligned_5class_eval: bool = False,
) -> Dict[str, object]:
    """Train a head on Tier 2 cached representations with cosine LR & dev weighted-F1 selection."""
    set_deterministic_seed(seed)
    if init_state_dict is not None:
        head.load_state_dict(copy.deepcopy(init_state_dict), strict=True)
    head = head.to(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if train_indices is None:
        idx_pool = np.flatnonzero(train_split.eval_mask.cpu().numpy()).astype(np.int64)
    else:
        idx_pool = np.asarray(train_indices, dtype=np.int64)
        idx_pool = idx_pool[train_split.eval_mask.cpu().numpy()[idx_pool]]

    if len(idx_pool) == 0:
        raise ValueError("No valid training turns selected for train_tier2_head")

    num_classes = len(class_names)
    lbl_dev = train_split.labels.device
    pool_t = torch.from_numpy(idx_pool).long().to(lbl_dev)
    class_weights = compute_class_weights(
        train_split.labels[pool_t],
        train_split.eval_mask[pool_t],
        num_classes=num_classes,
    ).to(device)

    dom_head = None
    params = list(head.parameters())
    if dann_weight > 0.0:
        if domain_labels is None:
            raise ValueError("domain_labels must be provided when dann_weight > 0")
        n_dom = int(domain_labels.max().item()) + 1
        dom_head = build_grl_domain_head(head.feat_dim, num_domains=max(2, n_dom)).to(device)
        params = params + list(dom_head.parameters())

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val_wf1 = -1.0
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    epoch_logs: List[Dict[str, object]] = []
    gen = torch.Generator(device=lbl_dev).manual_seed(seed)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        head.train()
        if dom_head is not None:
            dom_head.train()

        perm = pool_t[torch.randperm(len(pool_t), generator=gen, device=lbl_dev)]
        train_loss_sum = 0.0
        train_batches = 0

        for start in range(0, len(perm), batch_size):
            b_idx = perm[start : start + batch_size]
            logits, shift_logits, feat = forward_head_cached(
                head, train_split, b_idx, device, return_aux=False
            )
            y_b = train_split.labels[b_idx].to(device, non_blocking=True)
            em_b = train_split.eval_mask[b_idx].to(device, non_blocking=True)
            sy_b = train_split.shift_labels[b_idx].to(device, non_blocking=True)
            sv_b = train_split.shift_valid[b_idx].to(device, non_blocking=True)

            loss = masked_weighted_ce_loss(
                logits, y_b, em_b, weight=class_weights, label_smoothing=label_smoothing
            )
            loss = loss + shift_loss_weight * masked_shift_bce_loss(
                shift_logits, sy_b, sv_b, require_valid=False
            )
            if supcon_weight > 0.0:
                loss = loss + supcon_weight * masked_supcon_loss(
                    feat, y_b, em_b, tau=supcon_tau
                )
            if dom_head is not None and dann_weight > 0.0:
                d_b = domain_labels[b_idx].to(device)
                loss = loss + dann_weight * masked_dann_loss(
                    feat, d_b, dom_head, lambd=1.0, eval_mask=em_b
                )

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

            train_loss_sum += float(loss.item())
            train_batches += 1

        scheduler.step()

        val_m = evaluate_cached_split(
            head=head,
            split=val_split,
            device=device,
            batch_size=max(256, batch_size),
            class_names=class_names,
            class_weights=class_weights,
            label_smoothing=label_smoothing,
            shift_loss_weight=shift_loss_weight,
            return_predictions=False,
            aligned_5class=aligned_5class_eval,
        )
        elapsed_s = time.perf_counter() - t0

        val_wf1 = float(val_m["weighted_f1"])
        if val_wf1 > best_val_wf1:
            best_val_wf1 = val_wf1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

        epoch_logs.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss_sum / max(1, train_batches)),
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
                "elapsed_s": float(elapsed_s),
            }
        )

    if best_state is None:
        raise RuntimeError("No best checkpoint saved during training")

    head.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
    val_best = evaluate_cached_split(
        head=head,
        split=val_split,
        device=device,
        batch_size=max(256, batch_size),
        class_names=class_names,
        class_weights=class_weights,
        label_smoothing=label_smoothing,
        shift_loss_weight=shift_loss_weight,
        return_predictions=False,
        aligned_5class=aligned_5class_eval,
    )
    test_best = evaluate_cached_split(
        head=head,
        split=test_split,
        device=device,
        batch_size=max(256, batch_size),
        class_names=class_names,
        class_weights=None,
        label_smoothing=label_smoothing,
        shift_loss_weight=shift_loss_weight,
        return_predictions=True,
        aligned_5class=aligned_5class_eval,
    )
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        if device.type == "cuda"
        else 0.0
    )

    return {
        "best_epoch": int(best_epoch),
        "best_val_weighted_f1": float(best_val_wf1),
        "epoch_logs": epoch_logs,
        "best_state_dict": best_state,
        "val_metrics": val_best,
        "test_metrics": test_best,
        "peak_vram_mb": peak_vram_mb,
    }


def profile_head_cuda_latency_vram(
    head: nn.Module,
    split: CachedSplit,
    device: torch.device,
    n_turns: int = 1000,
    warmup: int = 100,
    batch_size: int = 1,
) -> Dict[str, float]:
    """Measure RTX A2000 CUDA event inference latency (ms/turn) and peak VRAM (MB)."""
    head = head.to(device).eval()
    n_avail = split.num_turns
    if n_avail < 1:
        raise ValueError("Empty split for profiling")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    total_steps = math.ceil((warmup + n_turns) / batch_size)
    warmup_steps = math.ceil(warmup / batch_size)

    if device.type == "cuda":
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)

    measured_turns = 0
    t_cpu_start = 0.0
    with torch.no_grad():
        for step in range(total_steps):
            if step == warmup_steps:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    start_ev.record()
                else:
                    t_cpu_start = time.perf_counter()

            s = (step * batch_size) % n_avail
            idx = torch.arange(s, s + batch_size, dtype=torch.long) % n_avail
            _ = forward_head_cached(head, split, idx, device, return_aux=False)
            if step >= warmup_steps:
                measured_turns += batch_size

        if device.type == "cuda":
            end_ev.record()
            torch.cuda.synchronize(device)
            elapsed_ms = float(start_ev.elapsed_time(end_ev))
            peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        else:
            elapsed_ms = (time.perf_counter() - t_cpu_start) * 1000.0
            peak_vram_mb = 0.0

    return {
        "latency_ms_per_turn": float(elapsed_ms / max(1, measured_turns)),
        "total_measured_turns": int(measured_turns),
        "peak_vram_mb": peak_vram_mb,
    }


def get_class_names_for_corpus(corpus: str) -> List[str]:
    c = corpus.strip().lower()
    if c == "emorynlp":
        return list(EMORY_WILLCOX_NAMES)
    if c in ("meld", "dailydialog", "friends", "emotionpush"):
        return list(CANONICAL_7_NAMES)
    raise ValueError(f"Unknown corpus: {corpus!r}")
