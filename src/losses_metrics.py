"""Losses, GRL-DANN, evaluation metrics, aligned 5-class scoring, and dialogue-clustered bootstrap CIs.

Design note:
  - Metric & bootstrap utilities depend ONLY on NumPy / SciPy / scikit-learn so CPU-only
    scripts (e.g., `verify_dsa_bilinear_cpu.py`) can import them without importing PyTorch.
  - PyTorch loss functions import `torch` lazily inside the function/class constructors.
  - Fail-closed policy: empty masks, NaNs, or mismatched shapes raise immediately.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .datasets_erc import CANONICAL_7_NAMES, MELD_TO_5CLASS_INDICES, SHARED_5CLASS_NAMES


def _require_finite_torch(tensor, name: str) -> None:
    import torch

    if not torch.isfinite(tensor).all():
        raise FloatingPointError(f"Non-finite values detected in {name}")


def compute_class_weights(
    labels,
    eval_mask,
    num_classes: int = 7,
    power: float = 0.5,
):
    """Inverse-square-root class weights normalized to mean 1.0 over valid training turns."""
    import torch

    mask = eval_mask.bool()
    if not mask.any():
        raise ValueError("Cannot compute class weights: eval_mask has zero valid turns")
    valid_y = labels[mask].long()
    if (valid_y < 0).any() or (valid_y >= num_classes).any():
        raise ValueError(
            f"Valid labels out of range [0, {num_classes - 1}]: "
            f"min={int(valid_y.min())}, max={int(valid_y.max())}"
        )
    counts = torch.bincount(valid_y, minlength=num_classes).float()
    w = (counts.sum() / counts.clamp_min(1.0)).pow(power)
    return w / w.mean()


def masked_weighted_ce_loss(
    logits,
    labels,
    eval_mask,
    weight=None,
    label_smoothing: float = 0.05,
):
    """Masked class-weighted label-smoothed CrossEntropyLoss over eval_mask."""
    import torch.nn.functional as F

    _require_finite_torch(logits, "logits")
    mask = eval_mask.bool()
    if not mask.any():
        raise ValueError("masked_weighted_ce_loss received empty eval_mask")
    valid_logits = logits[mask].float()
    valid_labels = labels[mask].long()
    if (valid_labels < 0).any() or (valid_labels >= valid_logits.size(-1)).any():
        raise ValueError("Invalid class index inside eval_mask")
    w = weight.float().to(valid_logits.device) if weight is not None else None
    loss = F.cross_entropy(
        valid_logits,
        valid_labels,
        weight=w,
        label_smoothing=float(label_smoothing),
    )
    _require_finite_torch(loss, "ce_loss")
    return loss


def masked_shift_bce_loss(
    shift_logits,
    shift_labels,
    shift_valid,
    require_valid: bool = False,
):
    """Masked BCEWithLogitsLoss strictly on shift_valid == True turns."""
    import torch.nn.functional as F

    _require_finite_torch(shift_logits, "shift_logits")
    valid = shift_valid.bool()
    if not valid.any():
        if require_valid:
            raise ValueError("masked_shift_bce_loss received empty shift_valid mask")
        return shift_logits.float().sum() * 0.0
    loss = F.binary_cross_entropy_with_logits(
        shift_logits[valid].float(),
        shift_labels[valid].float(),
    )
    _require_finite_torch(loss, "shift_bce_loss")
    return loss


def masked_supcon_loss(
    feat,
    labels,
    eval_mask,
    tau: float = 0.1,
):
    """L2-normalized Supervised Contrastive loss (tau=0.1) masked strictly to eval_mask."""
    import torch
    import torch.nn.functional as F

    if tau <= 0.0:
        raise ValueError(f"SupCon temperature tau must be > 0, got {tau}")
    _require_finite_torch(feat, "feat")
    mask = eval_mask.bool()
    if not mask.any():
        raise ValueError("masked_supcon_loss received empty eval_mask")
    f_valid = feat[mask].float()
    y_valid = labels[mask].long()
    if f_valid.size(0) < 2:
        return feat.float().sum() * 0.0

    z = F.normalize(f_valid, dim=-1, eps=1e-8)
    sim = torch.matmul(z, z.T) / float(tau)
    eye = torch.eye(sim.size(0), device=sim.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e4)
    pos = y_valid.view(-1, 1).eq(y_valid.view(1, -1)) & ~eye
    valid_anchors = pos.any(dim=1)
    if not valid_anchors.any():
        return feat.float().sum() * 0.0
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    loss = -(
        logp.masked_fill(~pos, 0.0).sum(dim=1)[valid_anchors]
        / pos.sum(dim=1)[valid_anchors].float()
    ).mean()
    _require_finite_torch(loss, "supcon_loss")
    return loss


def grad_reverse(x, lambd: float = 1.0):
    """Gradient Reversal Layer (GRL) scaling backward gradients by -lambd."""
    import torch

    class _GRL(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inp, lam: float):
            ctx.lam = float(lam)
            return inp.view_as(inp)

        @staticmethod
        def backward(ctx, grad_out):
            return -ctx.lam * grad_out, None

    return _GRL.apply(x, float(lambd))


def build_grl_domain_head(feat_dim: int, num_domains: int = 2):
    """Linear domain discriminator for GRL-DANN."""
    from torch import nn

    if num_domains < 2:
        raise ValueError(f"num_domains must be >= 2, got {num_domains}")
    return nn.Linear(int(feat_dim), int(num_domains))


def masked_dann_loss(
    feat,
    domain_labels,
    domain_head,
    lambd: float = 1.0,
    eval_mask=None,
):
    """GRL-DANN domain classification loss."""
    import torch.nn.functional as F

    _require_finite_torch(feat, "feat_dann")
    if eval_mask is not None:
        mask = eval_mask.bool()
        if not mask.any():
            raise ValueError("masked_dann_loss received empty eval_mask")
        f_in = feat[mask].float()
        d_in = domain_labels[mask].long()
    else:
        f_in = feat.float()
        d_in = domain_labels.long()

    rev = grad_reverse(f_in, lambd=lambd)
    d_logits = domain_head(rev)
    loss = F.cross_entropy(d_logits, d_in)
    _require_finite_torch(loss, "dann_loss")
    return loss


def _as_1d_bool(arr, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=bool)
    if a.ndim != 1:
        raise ValueError(f"Expected 1D {name}, got shape {a.shape}")
    return a


def _as_1d_int(arr, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.int64)
    if a.ndim != 1:
        raise ValueError(f"Expected 1D {name}, got shape {a.shape}")
    return a


def compute_erc_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    eval_mask: Sequence[bool],
    shift_true: Optional[Sequence[int]] = None,
    shift_pred: Optional[Sequence[int]] = None,
    shift_valid: Optional[Sequence[bool]] = None,
    class_names: Sequence[str] = CANONICAL_7_NAMES,
) -> Dict[str, object]:
    """Compute Macro-F1, Weighted-F1, Accuracy, Shift-F1, and per-class F1 with strict mask checks."""
    yt = _as_1d_int(y_true, "y_true")
    yp = _as_1d_int(y_pred, "y_pred")
    em = _as_1d_bool(eval_mask, "eval_mask")
    if not (len(yt) == len(yp) == len(em)):
        raise ValueError(
            f"Length mismatch: y_true={len(yt)}, y_pred={len(yp)}, eval_mask={len(em)}"
        )
    if not np.any(em):
        raise ValueError("eval_mask has zero valid turns")

    n_cls = len(class_names)
    yt_m = yt[em]
    yp_m = yp[em]
    if (yt_m < 0).any() or (yt_m >= n_cls).any():
        raise ValueError(f"y_true inside eval_mask out of [0, {n_cls - 1}]")
    if (yp_m < 0).any() or (yp_m >= n_cls).any():
        raise ValueError(f"y_pred inside eval_mask out of [0, {n_cls - 1}]")

    pc_f1 = f1_score(
        yt_m,
        yp_m,
        labels=list(range(n_cls)),
        average=None,
        zero_division=0,
    )
    macro_f1 = float(f1_score(yt_m, yp_m, labels=list(range(n_cls)), average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt_m, yp_m, average="weighted", zero_division=0))
    accuracy = float(accuracy_score(yt_m, yp_m))
    per_class = {str(class_names[i]): float(pc_f1[i]) for i in range(n_cls)}

    out: Dict[str, object] = {
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "accuracy": accuracy,
        "per_class_f1": per_class,
        "n_eval": int(np.sum(em)),
    }

    if shift_true is not None or shift_pred is not None or shift_valid is not None:
        if shift_true is None or shift_pred is None or shift_valid is None:
            raise ValueError("shift_true, shift_pred, and shift_valid must all be provided together")
        st = _as_1d_int(shift_true, "shift_true")
        sp = _as_1d_int(shift_pred, "shift_pred")
        sv = _as_1d_bool(shift_valid, "shift_valid")
        if not (len(st) == len(sp) == len(sv) == len(yt)):
            raise ValueError("Shift array length mismatch against y_true")
        if not np.any(sv):
            raise ValueError("shift_valid has zero valid turns")
        st_m = st[sv]
        sp_m = sp[sv]
        out["shift_f1"] = float(f1_score(st_m, sp_m, average="binary", zero_division=0))
        out["n_shift_valid"] = int(np.sum(sv))
    return out


def renormalize_logits_5class(
    logits_7: np.ndarray,
    meld_indices: Sequence[int] = MELD_TO_5CLASS_INDICES,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slice MELD 7-class logits to shared 5-class subset and renormalize log-probabilities."""
    arr = np.asarray(logits_7, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < max(meld_indices) + 1:
        raise ValueError(f"Expected logits_7 [N, >=7], got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise FloatingPointError("Non-finite logits passed to renormalize_logits_5class")
    sub = arr[:, list(meld_indices)]
    max_sub = np.max(sub, axis=-1, keepdims=True)
    log_probs = sub - (max_sub + np.log(np.sum(np.exp(sub - max_sub), axis=-1, keepdims=True)))
    preds_5 = np.argmax(log_probs, axis=-1).astype(np.int64)
    return log_probs, preds_5


def evaluate_aligned_5class(
    logits_7: np.ndarray,
    y_true_5: Sequence[int],
    eval_mask_5: Sequence[bool],
    shift_true_5: Sequence[int],
    shift_pred: Sequence[int],
    shift_valid_5: Sequence[bool],
    shift_true_native: Optional[Sequence[int]] = None,
    shift_valid_native: Optional[Sequence[bool]] = None,
    meld_indices: Sequence[int] = MELD_TO_5CLASS_INDICES,
    class_names: Sequence[str] = SHARED_5CLASS_NAMES,
) -> Dict[str, object]:
    """Aligned 5-class evaluation (EmoryNLP zero-shot / adaptation) + 5-class & native Shift-F1."""
    log_probs_5, preds_5 = renormalize_logits_5class(logits_7, meld_indices=meld_indices)
    res_5 = compute_erc_metrics(
        y_true=y_true_5,
        y_pred=preds_5,
        eval_mask=eval_mask_5,
        shift_true=shift_true_5,
        shift_pred=shift_pred,
        shift_valid=shift_valid_5,
        class_names=class_names,
    )
    res_5["shift_f1_5class"] = float(res_5.pop("shift_f1"))
    res_5["n_shift_valid_5class"] = int(res_5.pop("n_shift_valid"))
    res_5["log_probs_5class_shape"] = list(log_probs_5.shape)

    if shift_true_native is not None or shift_valid_native is not None:
        if shift_true_native is None or shift_valid_native is None:
            raise ValueError("shift_true_native and shift_valid_native must both be provided")
        st_n = _as_1d_int(shift_true_native, "shift_true_native")
        sp_n = _as_1d_int(shift_pred, "shift_pred")
        sv_n = _as_1d_bool(shift_valid_native, "shift_valid_native")
        if not (len(st_n) == len(sp_n) == len(sv_n) == len(preds_5)):
            raise ValueError("Native shift array length mismatch")
        if not np.any(sv_n):
            raise ValueError("shift_valid_native has zero valid turns")
        res_5["shift_f1_native"] = float(
            f1_score(st_n[sv_n], sp_n[sv_n], average="binary", zero_division=0)
        )
        res_5["n_shift_valid_native"] = int(np.sum(sv_n))
    return res_5


def build_dialogue_clusters(dialog_ids: Sequence[object]) -> List[np.ndarray]:
    """Group turn indices by dialogue/scene ID in deterministic sorted order."""
    if len(dialog_ids) == 0:
        raise ValueError("dialog_ids cannot be empty")
    groups: Dict[str, List[int]] = {}
    for idx, did in enumerate(dialog_ids):
        key = str(did)
        groups.setdefault(key, []).append(idx)
    return [np.asarray(groups[k], dtype=np.int64) for k in sorted(groups.keys())]


def dialogue_clustered_bootstrap_ci(
    dialog_ids: Sequence[object],
    metric_fn: Callable[[np.ndarray], float],
    n_reps: int = 1000,
    seed: int = 202612,
) -> Dict[str, float]:
    """1,000-replicate dialogue-clustered bootstrap 95% CI (resampling strictly at dialogue unit)."""
    if n_reps < 1:
        raise ValueError(f"n_reps must be >= 1, got {n_reps}")
    clusters = build_dialogue_clusters(dialog_ids)
    n_clusters = len(clusters)
    all_idx = np.arange(len(dialog_ids), dtype=np.int64)
    point = float(metric_fn(all_idx))

    rng = np.random.default_rng(seed)
    vals = np.empty(n_reps, dtype=np.float64)
    for rep in range(n_reps):
        sampled = rng.integers(0, n_clusters, size=n_clusters)
        b_idx = np.concatenate([clusters[int(k)] for k in sampled])
        v = float(metric_fn(b_idx))
        if not np.isfinite(v):
            raise FloatingPointError(f"Non-finite bootstrap metric at rep {rep}")
        vals[rep] = v

    return {
        "point": point,
        "boot_mean": float(np.mean(vals)),
        "boot_sd": float(np.std(vals, ddof=1)) if n_reps > 1 else 0.0,
        "ci95_low": float(np.quantile(vals, 0.025)),
        "ci95_high": float(np.quantile(vals, 0.975)),
        "n_dialogues": int(n_clusters),
        "n_reps": int(n_reps),
    }


def dialogue_clustered_paired_ci(
    dialog_ids: Sequence[object],
    y_true: Sequence[int],
    eval_mask: Sequence[bool],
    shift_true: Sequence[int],
    shift_valid: Sequence[bool],
    preds_a_by_seed: Sequence[Tuple[Sequence[int], Sequence[int]]],
    preds_b_by_seed: Sequence[Tuple[Sequence[int], Sequence[int]]],
    metric: str = "macro_f1",
    n_reps: int = 1000,
    seed: int = 202612,
    class_names: Sequence[str] = CANONICAL_7_NAMES,
) -> Dict[str, float]:
    """Dialogue-clustered paired 95% bootstrap CI comparing Model A minus Model B across seeds."""
    if len(preds_a_by_seed) == 0 or len(preds_a_by_seed) != len(preds_b_by_seed):
        raise ValueError("preds_a_by_seed and preds_b_by_seed must be non-empty and equal length")
    yt = _as_1d_int(y_true, "y_true")
    em = _as_1d_bool(eval_mask, "eval_mask")
    st = _as_1d_int(shift_true, "shift_true")
    sv = _as_1d_bool(shift_valid, "shift_valid")
    n_cls = len(class_names)

    pa_list = [(_as_1d_int(p, "pa"), _as_1d_int(sp, "spa")) for p, sp in preds_a_by_seed]
    pb_list = [(_as_1d_int(p, "pb"), _as_1d_int(sp, "spb")) for p, sp in preds_b_by_seed]

    def _eval_metric_idx(b_idx: np.ndarray) -> float:
        diffs: List[float] = []
        em_b = em[b_idx]
        sv_b = sv[b_idx]
        if not np.any(em_b):
            raise ValueError("Bootstrap sample has empty eval_mask")
        if metric == "shift_f1" and not np.any(sv_b):
            raise ValueError("Bootstrap sample has empty shift_valid")
        yt_b = yt[b_idx][em_b]
        st_b = st[b_idx][sv_b]
        for (pa, spa), (pb, spb) in zip(pa_list, pb_list):
            if metric == "macro_f1":
                ma = f1_score(yt_b, pa[b_idx][em_b], labels=list(range(n_cls)), average="macro", zero_division=0)
                mb = f1_score(yt_b, pb[b_idx][em_b], labels=list(range(n_cls)), average="macro", zero_division=0)
            elif metric == "weighted_f1":
                ma = f1_score(yt_b, pa[b_idx][em_b], average="weighted", zero_division=0)
                mb = f1_score(yt_b, pb[b_idx][em_b], average="weighted", zero_division=0)
            elif metric == "accuracy":
                ma = accuracy_score(yt_b, pa[b_idx][em_b])
                mb = accuracy_score(yt_b, pb[b_idx][em_b])
            elif metric == "shift_f1":
                ma = f1_score(st_b, spa[b_idx][sv_b], average="binary", zero_division=0)
                mb = f1_score(st_b, spb[b_idx][sv_b], average="binary", zero_division=0)
            else:
                raise ValueError(f"Unsupported paired bootstrap metric: {metric!r}")
            diffs.append(float(ma - mb))
        return float(np.mean(diffs))

    return dialogue_clustered_bootstrap_ci(
        dialog_ids=dialog_ids,
        metric_fn=_eval_metric_idx,
        n_reps=n_reps,
        seed=seed,
    )
