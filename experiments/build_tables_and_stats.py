"""Fail-closed aggregator for Tier 1-3 experimental outputs, vectorized 1,000-rep
dialogue-clustered bootstrap CIs, and SHA-256 manifest generation.

Reads ONLY real outputs under `results/raw/` (never fabricates or uses silent defaults):
  - `results/tables/protocol1_indomain_summary.csv`
  - `results/tables/protocol1_paired_bootstrap_cis.csv`
  - `results/tables/protocol1_minority_class_f1.csv`
  - `results/tables/protocol2_zeroshot_summary.csv`
  - `results/tables/protocol2_zeroshot_paired_cis.csv`
  - `results/tables/protocol3_adaptation_budget.csv`
  - `results/tables/protocol3_ablations.csv`
  - `results/tables/protocol3_profiling.csv`
  - `results/tables/tier3_e2e_factorial_summary.csv`
  - `results/tables/tier3_e2e_paired_cis.csv`
  - `results/manifest_sha256.json`
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets_erc import (
    CANONICAL_7_NAMES,
    EMORY_WILLCOX_NAMES,
    MELD_TO_5CLASS_INDICES,
    SHARED_5CLASS_NAMES,
)
from src.losses_metrics import (
    build_dialogue_clusters,
    dialogue_clustered_paired_ci,
    renormalize_logits_5class,
)
from src.models_dsa import ALL_MODEL_NAMES, PAIRWISE_MODEL_NAMES

RESULTS_ROOT = PROJECT_ROOT / "results"
RAW_ROOT = RESULTS_ROOT / "raw"
PREDS_DIR = RAW_ROOT / "preds"
TABLES_ROOT = RESULTS_ROOT / "tables"

BACKBONES: Tuple[str, ...] = ("qwen3", "roberta")
CORPORA: Tuple[str, ...] = ("meld", "dailydialog", "emorynlp", "friends", "emotionpush")
TARGET_CORPORA: Tuple[str, ...] = ("dailydialog", "emorynlp", "friends", "emotionpush")
SEEDS: Tuple[int, ...] = (17, 71, 83, 97, 113)
BOOTSTRAP_REPS = 1000
BOOTSTRAP_SEED = 202612


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required raw CSV missing: {path}")
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return rows


def _atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp.csv")
    with open(tmp_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})
    os.replace(tmp_path, path)


def _atomic_write_json(payload: Dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp.json")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _require_float(val_str: str, context: str) -> float:
    v = float(val_str)
    if not math.isfinite(v):
        raise ValueError(f"Non-finite float {val_str!r} in {context}")
    return v


def _mean_sd(vals: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError(f"Invalid array for mean/sd: {vals!r}")
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return float(np.mean(arr)), sd


def _load_npz_checked(path: Path, required_keys: Sequence[str]) -> Dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Required prediction .npz missing: {path}")
    out: Dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as z:
        for k in required_keys:
            if k not in z:
                raise KeyError(f"Missing key {k!r} in {path}")
            out[k] = np.array(z[k])
    return out


class DialogueBootstrapContext:
    """Precomputed exact dialogue-cluster IDs and 1,000-rep multinomial cluster weights."""

    def __init__(
        self,
        dialog_ids: Sequence[object],
        n_reps: int = BOOTSTRAP_REPS,
        seed: int = BOOTSTRAP_SEED,
    ) -> None:
        clusters = build_dialogue_clusters(dialog_ids)
        self.n_clusters = len(clusters)
        self.n_reps = int(n_reps)
        self.n_turns = len(dialog_ids)
        self.cluster_of_turn = np.empty(self.n_turns, dtype=np.int64)
        for c_idx, turn_indices in enumerate(clusters):
            self.cluster_of_turn[turn_indices] = c_idx

        # Exact RNG call order matching dialogue_clustered_bootstrap_ci in src/losses_metrics.py
        rng = np.random.default_rng(seed)
        weights = np.empty((self.n_reps, self.n_clusters), dtype=np.float64)
        for rep in range(self.n_reps):
            sampled = rng.integers(0, self.n_clusters, size=self.n_clusters)
            weights[rep] = np.bincount(sampled, minlength=self.n_clusters)
        self.weights = weights  # [R, C]


def _extract_model_cluster_stats(
    ctx: DialogueBootstrapContext,
    npz_list: Sequence[Dict[str, np.ndarray]],
    aligned_5class: bool = False,
    use_5class_shift: bool = False,
    slice_start: int = 0,
) -> Dict[str, np.ndarray]:
    """Compute exact per-dialogue sufficient statistics [C, ...] across S seeds."""
    ref = npz_list[0]
    if aligned_5class:
        yt = ref["label_5class"][slice_start:].astype(np.int64)
        em = ref["eval_mask_5class"][slice_start:].astype(bool)
        n_cls = len(SHARED_5CLASS_NAMES)
    else:
        yt = ref["y_true"][slice_start:].astype(np.int64)
        em = ref["eval_mask"][slice_start:].astype(bool)
        n_cls = len(CANONICAL_7_NAMES)

    if use_5class_shift:
        st = ref["shift_label_5class"][slice_start:].astype(np.int64)
        sv = ref["shift_valid_5class"][slice_start:].astype(bool)
    else:
        st = ref["shift_true"][slice_start:].astype(np.int64)
        sv = ref["shift_valid"][slice_start:].astype(bool)

    c_ids = ctx.cluster_of_turn
    n_c = ctx.n_clusters
    n_seeds = len(npz_list)

    # Emotion true counts per cluster [C, K]
    c_em = c_ids[em]
    yt_em = yt[em]
    true_ck = np.zeros((n_c, n_cls), dtype=np.float64)
    np.add.at(true_ck, (c_em, yt_em), 1.0)

    # Shift valid & true counts per cluster [C]
    c_sv = c_ids[sv]
    st_sv = st[sv]
    sv_cnt_c = np.bincount(c_sv, minlength=n_c).astype(np.float64)
    st_pos_c = np.bincount(c_sv[st_sv == 1], minlength=n_c).astype(np.float64)

    # Per-seed pred_ck [C, S, K], tp_ck [C, S, K], sp_pos_c [C, S], s_tp_c [C, S]
    pred_csk = np.zeros((n_c, n_seeds, n_cls), dtype=np.float64)
    tp_csk = np.zeros((n_c, n_seeds, n_cls), dtype=np.float64)
    sp_pos_cs = np.zeros((n_c, n_seeds), dtype=np.float64)
    s_tp_cs = np.zeros((n_c, n_seeds), dtype=np.float64)

    for s_idx, d in enumerate(npz_list):
        if aligned_5class:
            _, p_emo = renormalize_logits_5class(d["logits"][slice_start:], MELD_TO_5CLASS_INDICES)
        else:
            p_emo = d["y_pred"][slice_start:].astype(np.int64)
        p_emo_em = p_emo[em]
        np.add.at(pred_csk[:, s_idx, :], (c_em, p_emo_em), 1.0)
        match = p_emo_em == yt_em
        np.add.at(tp_csk[:, s_idx, :], (c_em[match], yt_em[match]), 1.0)

        p_sh_sv = d["shift_pred"][slice_start:].astype(np.int64)[sv]
        sp_pos_cs[:, s_idx] = np.bincount(c_sv[p_sh_sv == 1], minlength=n_c)
        s_tp_cs[:, s_idx] = np.bincount(c_sv[(p_sh_sv == 1) & (st_sv == 1)], minlength=n_c)

    return {
        "true_ck": true_ck,
        "pred_csk": pred_csk,
        "tp_csk": tp_csk,
        "sv_cnt_c": sv_cnt_c,
        "st_pos_c": st_pos_c,
        "sp_pos_cs": sp_pos_cs,
        "s_tp_cs": s_tp_cs,
    }


def _eval_metrics_from_stats(
    ctx: DialogueBootstrapContext,
    stats: Dict[str, np.ndarray],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Compute point estimates and [R] bootstrap replicate distributions for all 4 metrics."""
    w = ctx.weights  # [R, C]
    n_c = ctx.n_clusters
    _, n_seeds, n_cls = stats["tp_csk"].shape

    # Point sums (weight = 1 for every cluster)
    true_pt = stats["true_ck"].sum(axis=0, keepdims=True)  # [1, K]
    pred_pt = stats["pred_csk"].sum(axis=0)[None, :, :]  # [1, S, K]
    tp_pt = stats["tp_csk"].sum(axis=0)[None, :, :]  # [1, S, K]
    st_pt = stats["st_pos_c"].sum(axis=0, keepdims=True)  # [1]
    sp_pt = stats["sp_pos_cs"].sum(axis=0)[None, :]  # [1, S]
    stp_pt = stats["s_tp_cs"].sum(axis=0)[None, :]  # [1, S]

    # Bootstrap sums via BLAS matmul: [R, C] @ [C, ...]
    true_rep = w @ stats["true_ck"]  # [R, K]
    if (true_rep.sum(axis=-1) <= 0).any():
        raise ValueError("Bootstrap sample has empty eval_mask")
    pred_rep = (w @ stats["pred_csk"].reshape(n_c, n_seeds * n_cls)).reshape(ctx.n_reps, n_seeds, n_cls)
    tp_rep = (w @ stats["tp_csk"].reshape(n_c, n_seeds * n_cls)).reshape(ctx.n_reps, n_seeds, n_cls)
    sv_rep = w @ stats["sv_cnt_c"]  # [R]
    if (sv_rep <= 0).any():
        raise ValueError("Bootstrap sample has empty shift_valid")
    st_rep = w @ stats["st_pos_c"]  # [R]
    sp_rep = w @ stats["sp_pos_cs"]  # [R, S]
    stp_rep = w @ stats["s_tp_cs"]  # [R, S]

    def _compute(
        t_ck: np.ndarray,
        p_csk: np.ndarray,
        tp_sk: np.ndarray,
        st_v: np.ndarray,
        sp_s: np.ndarray,
        stp_s: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        denom = t_ck[:, None, :] + p_csk
        safe_denom = np.where(denom > 0, denom, 1.0)
        f1_k = np.where(denom > 0, (2.0 * tp_sk) / safe_denom, 0.0)
        macro_s = np.mean(f1_k, axis=-1)  # [B, S]
        total_t = np.sum(t_ck, axis=-1, keepdims=True)  # [B, 1]
        weighted_s = np.sum(f1_k * t_ck[:, None, :], axis=-1) / total_t  # [B, S]
        acc_s = np.sum(tp_sk, axis=-1) / total_t  # [B, S]

        s_denom = st_v[:, None] + sp_s
        s_safe = np.where(s_denom > 0, s_denom, 1.0)
        shift_s = np.where(s_denom > 0, (2.0 * stp_s) / s_safe, 0.0)  # [B, S]

        return {
            "macro_f1": np.mean(macro_s, axis=-1),
            "weighted_f1": np.mean(weighted_s, axis=-1),
            "accuracy": np.mean(acc_s, axis=-1),
            "shift_f1": np.mean(shift_s, axis=-1),
        }

    pt = _compute(true_pt, pred_pt, tp_pt, st_pt, sp_pt, stp_pt)
    rep = _compute(true_rep, pred_rep, tp_rep, st_rep, sp_rep, stp_rep)
    return {"point": {k: float(v[0]) for k, v in pt.items()}, "reps": rep}


def _summarize_ci(point_val: float, reps: np.ndarray, n_dialogues: int, n_reps: int) -> Dict[str, float]:
    if not np.isfinite(reps).all():
        raise FloatingPointError("Non-finite bootstrap replicate value")
    return {
        "point": float(point_val),
        "boot_mean": float(np.mean(reps)),
        "boot_sd": float(np.std(reps, ddof=1)) if n_reps > 1 else 0.0,
        "ci95_low": float(np.quantile(reps, 0.025)),
        "ci95_high": float(np.quantile(reps, 0.975)),
        "n_dialogues": int(n_dialogues),
        "n_reps": int(n_reps),
    }


def _verify_vectorized_parity(
    ctx: DialogueBootstrapContext,
    npz_a_list: Sequence[Dict[str, np.ndarray]],
    npz_b_list: Sequence[Dict[str, np.ndarray]],
    vec_a: Dict[str, Dict[str, np.ndarray]],
    vec_b: Dict[str, Dict[str, np.ndarray]],
    aligned_5class: bool = False,
    use_5class_shift: bool = False,
    slice_start: int = 0,
) -> None:
    """Assert vectorized bootstrap matches src/losses_metrics.py dialogue_clustered_paired_ci to < 1e-12."""
    ref = npz_a_list[0]
    dialog_ids = ref["dialog_ids"][slice_start:]
    if aligned_5class:
        yt = ref["label_5class"][slice_start:].astype(np.int64)
        em = ref["eval_mask_5class"][slice_start:].astype(bool)
        class_names = SHARED_5CLASS_NAMES
    else:
        yt = ref["y_true"][slice_start:].astype(np.int64)
        em = ref["eval_mask"][slice_start:].astype(bool)
        class_names = CANONICAL_7_NAMES

    if use_5class_shift:
        st = ref["shift_label_5class"][slice_start:].astype(np.int64)
        sv = ref["shift_valid_5class"][slice_start:].astype(bool)
    else:
        st = ref["shift_true"][slice_start:].astype(np.int64)
        sv = ref["shift_valid"][slice_start:].astype(bool)

    pa_seeds, pb_seeds = [], []
    for da, db in zip(npz_a_list, npz_b_list):
        pa = renormalize_logits_5class(da["logits"][slice_start:], MELD_TO_5CLASS_INDICES)[1] if aligned_5class else da["y_pred"][slice_start:].astype(np.int64)
        pb = renormalize_logits_5class(db["logits"][slice_start:], MELD_TO_5CLASS_INDICES)[1] if aligned_5class else db["y_pred"][slice_start:].astype(np.int64)
        pa_seeds.append((pa, da["shift_pred"][slice_start:].astype(np.int64)))
        pb_seeds.append((pb, db["shift_pred"][slice_start:].astype(np.int64)))

    for metric in ("macro_f1", "shift_f1"):
        ref_ci = dialogue_clustered_paired_ci(
            dialog_ids=dialog_ids,
            y_true=yt,
            eval_mask=em,
            shift_true=st,
            shift_valid=sv,
            preds_a_by_seed=pa_seeds,
            preds_b_by_seed=pb_seeds,
            metric=metric,
            n_reps=BOOTSTRAP_REPS,
            seed=BOOTSTRAP_SEED,
            class_names=class_names,
        )
        vec_ci = _summarize_ci(
            vec_a["point"][metric] - vec_b["point"][metric],
            vec_a["reps"][metric] - vec_b["reps"][metric],
            ctx.n_clusters,
            ctx.n_reps,
        )
        for field in ("point", "boot_mean", "boot_sd", "ci95_low", "ci95_high"):
            diff = abs(float(ref_ci[field]) - float(vec_ci[field]))
            if diff >= 1e-12:
                raise AssertionError(
                    f"Vectorized bootstrap mismatch on {metric}.{field}: "
                    f"ref={ref_ci[field]} vs vec={vec_ci[field]} (diff={diff})"
                )


def build_protocol1_tables(run_rows: Sequence[Dict[str, str]]) -> None:
    p1_rows = [r for r in run_rows if r["protocol"] == "protocol1_indomain"]
    expected_n = len(BACKBONES) * len(CORPORA) * len(ALL_MODEL_NAMES) * len(SEEDS)
    if len(p1_rows) != expected_n:
        raise AssertionError(f"Expected {expected_n} Protocol 1 rows, got {len(p1_rows)}")

    grouped: Dict[Tuple[str, str, str], List[Dict[str, str]]] = {}
    for r in p1_rows:
        grouped.setdefault((r["backbone"], r["eval_corpus"], r["model"]), []).append(r)

    summary_rows: List[Dict[str, object]] = []
    minority_rows: List[Dict[str, object]] = []
    paired_rows: List[Dict[str, object]] = []
    parity_checked = 0

    req_npz = ("y_true", "y_pred", "eval_mask", "shift_true", "shift_pred", "shift_valid", "dialog_ids")

    for bb in BACKBONES:
        for corpus in CORPORA:
            npz_cache: Dict[str, List[Dict[str, np.ndarray]]] = {}
            vec_cache: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
            ctx: DialogueBootstrapContext | None = None

            for model in ALL_MODEL_NAMES:
                rows_g = sorted(grouped[(bb, corpus, model)], key=lambda x: int(x["seed"]))
                if [int(x["seed"]) for x in rows_g] != list(SEEDS):
                    raise AssertionError(f"Missing seeds in P1 {bb}/{corpus}/{model}")

                npz_list = [
                    _load_npz_checked(PREDS_DIR / f"p1__{bb}__{corpus}__{model}__s{s}.npz", req_npz)
                    for s in SEEDS
                ]
                npz_cache[model] = npz_list
                if ctx is None:
                    ctx = DialogueBootstrapContext(npz_list[0]["dialog_ids"])

                st_stats = _extract_model_cluster_stats(ctx, npz_list)
                vec_eval = _eval_metrics_from_stats(ctx, st_stats)
                vec_cache[model] = vec_eval

                mf1_m, mf1_s = _mean_sd([_require_float(x["macro_f1"], "p1.macro_f1") for x in rows_g])
                wf1_m, wf1_s = _mean_sd([_require_float(x["weighted_f1"], "p1.weighted_f1") for x in rows_g])
                acc_m, acc_s = _mean_sd([_require_float(x["accuracy"], "p1.accuracy") for x in rows_g])
                sf1_m, sf1_s = _mean_sd([_require_float(x["shift_f1"], "p1.shift_f1") for x in rows_g])
                vram_m, _ = _mean_sd([_require_float(x["peak_vram_mb"], "p1.vram") for x in rows_g])

                ci_mf1 = _summarize_ci(vec_eval["point"]["macro_f1"], vec_eval["reps"]["macro_f1"], ctx.n_clusters, ctx.n_reps)
                ci_sf1 = _summarize_ci(vec_eval["point"]["shift_f1"], vec_eval["reps"]["shift_f1"], ctx.n_clusters, ctx.n_reps)

                summary_rows.append(
                    {
                        "backbone": bb,
                        "corpus": corpus,
                        "model": model,
                        "head_params": int(rows_g[0]["head_params"]),
                        "n_eval": int(rows_g[0]["n_eval"]),
                        "n_seeds": len(SEEDS),
                        "macro_f1_mean": round(mf1_m, 6),
                        "macro_f1_sd": round(mf1_s, 6),
                        "macro_f1_ci95_low": round(ci_mf1["ci95_low"], 6),
                        "macro_f1_ci95_high": round(ci_mf1["ci95_high"], 6),
                        "weighted_f1_mean": round(wf1_m, 6),
                        "weighted_f1_sd": round(wf1_s, 6),
                        "accuracy_mean": round(acc_m, 6),
                        "accuracy_sd": round(acc_s, 6),
                        "shift_f1_mean": round(sf1_m, 6),
                        "shift_f1_sd": round(sf1_s, 6),
                        "shift_f1_ci95_low": round(ci_sf1["ci95_low"], 6),
                        "shift_f1_ci95_high": round(ci_sf1["ci95_high"], 6),
                        "peak_vram_mb_mean": round(vram_m, 2),
                        "n_dialogues": int(ctx.n_clusters),
                    }
                )

                pc_dicts = [json.loads(x["per_class_f1_json"]) for x in rows_g]
                cls_names = EMORY_WILLCOX_NAMES if corpus == "emorynlp" else CANONICAL_7_NAMES
                for cname in cls_names:
                    cm, cs = _mean_sd([float(d[cname]) for d in pc_dicts])
                    minority_rows.append(
                        {
                            "backbone": bb,
                            "corpus": corpus,
                            "model": model,
                            "emotion_class": cname,
                            "f1_mean": round(cm, 6),
                            "f1_sd": round(cs, 6),
                            "n_seeds": len(SEEDS),
                        }
                    )

            assert ctx is not None
            vec_dsa = vec_cache["dsa_bilinear"]
            for base_model in ALL_MODEL_NAMES:
                if base_model == "dsa_bilinear":
                    continue
                vec_base = vec_cache[base_model]
                if parity_checked < 3 and corpus in ("meld", "emorynlp", "friends") and base_model == "additive_128":
                    _verify_vectorized_parity(
                        ctx, npz_cache["dsa_bilinear"], npz_cache[base_model], vec_dsa, vec_base
                    )
                    parity_checked += 1

                for metric in ("macro_f1", "weighted_f1", "accuracy", "shift_f1"):
                    ci = _summarize_ci(
                        vec_dsa["point"][metric] - vec_base["point"][metric],
                        vec_dsa["reps"][metric] - vec_base["reps"][metric],
                        ctx.n_clusters,
                        ctx.n_reps,
                    )
                    paired_rows.append(
                        {
                            "backbone": bb,
                            "corpus": corpus,
                            "model_a": "dsa_bilinear",
                            "model_b": base_model,
                            "metric": metric,
                            "diff_point": round(ci["point"], 6),
                            "boot_mean": round(ci["boot_mean"], 6),
                            "boot_sd": round(ci["boot_sd"], 6),
                            "ci95_low": round(ci["ci95_low"], 6),
                            "ci95_high": round(ci["ci95_high"], 6),
                            "ci95_excludes_zero": bool(ci["ci95_low"] > 0.0 or ci["ci95_high"] < 0.0),
                            "n_dialogues": int(ci["n_dialogues"]),
                            "n_reps": int(ci["n_reps"]),
                        }
                    )

    if parity_checked < 3:
        raise AssertionError(f"Expected >= 3 exact parity checks against dialogue_clustered_paired_ci, got {parity_checked}")
    print(f"[Parity-OK] Verified {parity_checked} sample contrasts match src/losses_metrics.py to < 1e-12", flush=True)

    _atomic_write_csv(
        TABLES_ROOT / "protocol1_indomain_summary.csv",
        [
            "backbone", "corpus", "model", "head_params", "n_eval", "n_seeds",
            "macro_f1_mean", "macro_f1_sd", "macro_f1_ci95_low", "macro_f1_ci95_high",
            "weighted_f1_mean", "weighted_f1_sd", "accuracy_mean", "accuracy_sd",
            "shift_f1_mean", "shift_f1_sd", "shift_f1_ci95_low", "shift_f1_ci95_high",
            "peak_vram_mb_mean", "n_dialogues",
        ],
        summary_rows,
    )
    _atomic_write_csv(
        TABLES_ROOT / "protocol1_minority_class_f1.csv",
        ["backbone", "corpus", "model", "emotion_class", "f1_mean", "f1_sd", "n_seeds"],
        minority_rows,
    )
    _atomic_write_csv(
        TABLES_ROOT / "protocol1_paired_bootstrap_cis.csv",
        [
            "backbone", "corpus", "model_a", "model_b", "metric",
            "diff_point", "boot_mean", "boot_sd", "ci95_low", "ci95_high",
            "ci95_excludes_zero", "n_dialogues", "n_reps",
        ],
        paired_rows,
    )


def build_protocol2_tables(run_rows: Sequence[Dict[str, str]]) -> None:
    p2_rows = [r for r in run_rows if r["protocol"] == "protocol2_zeroshot"]
    expected_n = len(BACKBONES) * len(TARGET_CORPORA) * len(ALL_MODEL_NAMES) * len(SEEDS)
    if len(p2_rows) != expected_n:
        raise AssertionError(f"Expected {expected_n} Protocol 2 rows, got {len(p2_rows)}")

    grouped: Dict[Tuple[str, str, str], List[Dict[str, str]]] = {}
    for r in p2_rows:
        grouped.setdefault((r["backbone"], r["eval_corpus"], r["model"]), []).append(r)

    summary_rows: List[Dict[str, object]] = []
    paired_rows: List[Dict[str, object]] = []
    req_npz = (
        "y_true", "y_pred", "eval_mask", "shift_true", "shift_pred", "shift_valid",
        "dialog_ids", "logits", "label_5class", "eval_mask_5class",
        "shift_label_5class", "shift_valid_5class",
    )

    for bb in BACKBONES:
        for eval_corpus in TARGET_CORPORA:
            is_emory = eval_corpus == "emorynlp"
            npz_cache: Dict[str, List[Dict[str, np.ndarray]]] = {}
            vec_native_cache: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
            vec_5sh_cache: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
            ctx: DialogueBootstrapContext | None = None

            for model in ALL_MODEL_NAMES:
                rows_g = sorted(grouped[(bb, eval_corpus, model)], key=lambda x: int(x["seed"]))
                if [int(x["seed"]) for x in rows_g] != list(SEEDS):
                    raise AssertionError(f"Missing seeds in P2 {bb}/{eval_corpus}/{model}")

                npz_list = [
                    _load_npz_checked(
                        PREDS_DIR / f"p2__{bb}__meld_to_{eval_corpus}__{model}__s{s}.npz", req_npz
                    )
                    for s in SEEDS
                ]
                npz_cache[model] = npz_list
                if ctx is None:
                    ctx = DialogueBootstrapContext(npz_list[0]["dialog_ids"])

                st_nat = _extract_model_cluster_stats(ctx, npz_list, aligned_5class=is_emory, use_5class_shift=False)
                vec_nat = _eval_metrics_from_stats(ctx, st_nat)
                vec_native_cache[model] = vec_nat

                if is_emory:
                    st_5sh = _extract_model_cluster_stats(ctx, npz_list, aligned_5class=True, use_5class_shift=True)
                    vec_5sh_cache[model] = _eval_metrics_from_stats(ctx, st_5sh)

                mf1_m, mf1_s = _mean_sd([_require_float(x["macro_f1"], "p2.macro_f1") for x in rows_g])
                wf1_m, wf1_s = _mean_sd([_require_float(x["weighted_f1"], "p2.weighted_f1") for x in rows_g])
                acc_m, acc_s = _mean_sd([_require_float(x["accuracy"], "p2.accuracy") for x in rows_g])
                sf1_m, sf1_s = _mean_sd([_require_float(x["shift_f1"], "p2.shift_f1") for x in rows_g])

                if is_emory:
                    sf1_5_vals = [float(json.loads(x["per_class_f1_json"])["shift_f1_5class"]) for x in rows_g]
                    sf1_5_m, sf1_5_s = _mean_sd(sf1_5_vals)
                else:
                    sf1_5_m, sf1_5_s = float("nan"), float("nan")

                ci_mf1 = _summarize_ci(vec_nat["point"]["macro_f1"], vec_nat["reps"]["macro_f1"], ctx.n_clusters, ctx.n_reps)
                ci_sf1 = _summarize_ci(vec_nat["point"]["shift_f1"], vec_nat["reps"]["shift_f1"], ctx.n_clusters, ctx.n_reps)

                summary_rows.append(
                    {
                        "backbone": bb,
                        "train_corpus": "meld",
                        "eval_corpus": eval_corpus,
                        "eval_taxonomy": "aligned_5class" if is_emory else "canonical_7class",
                        "model": model,
                        "n_eval": int(rows_g[0]["n_eval"]),
                        "n_seeds": len(SEEDS),
                        "macro_f1_mean": round(mf1_m, 6),
                        "macro_f1_sd": round(mf1_s, 6),
                        "macro_f1_ci95_low": round(ci_mf1["ci95_low"], 6),
                        "macro_f1_ci95_high": round(ci_mf1["ci95_high"], 6),
                        "weighted_f1_mean": round(wf1_m, 6),
                        "weighted_f1_sd": round(wf1_s, 6),
                        "accuracy_mean": round(acc_m, 6),
                        "accuracy_sd": round(acc_s, 6),
                        "shift_f1_native_mean": round(sf1_m, 6),
                        "shift_f1_native_sd": round(sf1_s, 6),
                        "shift_f1_native_ci95_low": round(ci_sf1["ci95_low"], 6),
                        "shift_f1_native_ci95_high": round(ci_sf1["ci95_high"], 6),
                        "shift_f1_5class_mean": round(sf1_5_m, 6) if math.isfinite(sf1_5_m) else float("nan"),
                        "shift_f1_5class_sd": round(sf1_5_s, 6) if math.isfinite(sf1_5_s) else float("nan"),
                        "n_dialogues": int(ctx.n_clusters),
                    }
                )

            assert ctx is not None
            if is_emory and bb == "qwen3":
                _verify_vectorized_parity(
                    ctx,
                    npz_cache["dsa_bilinear"],
                    npz_cache["additive_128"],
                    vec_native_cache["dsa_bilinear"],
                    vec_native_cache["additive_128"],
                    aligned_5class=True,
                    use_5class_shift=False,
                )

            vec_dsa_nat = vec_native_cache["dsa_bilinear"]
            for base_model in ALL_MODEL_NAMES:
                if base_model == "dsa_bilinear":
                    continue
                vec_base_nat = vec_native_cache[base_model]
                for metric in ("macro_f1", "shift_f1"):
                    ci = _summarize_ci(
                        vec_dsa_nat["point"][metric] - vec_base_nat["point"][metric],
                        vec_dsa_nat["reps"][metric] - vec_base_nat["reps"][metric],
                        ctx.n_clusters,
                        ctx.n_reps,
                    )
                    paired_rows.append(
                        {
                            "backbone": bb,
                            "eval_corpus": eval_corpus,
                            "model_a": "dsa_bilinear",
                            "model_b": base_model,
                            "metric": metric,
                            "diff_point": round(ci["point"], 6),
                            "boot_mean": round(ci["boot_mean"], 6),
                            "boot_sd": round(ci["boot_sd"], 6),
                            "ci95_low": round(ci["ci95_low"], 6),
                            "ci95_high": round(ci["ci95_high"], 6),
                            "ci95_excludes_zero": bool(ci["ci95_low"] > 0.0 or ci["ci95_high"] < 0.0),
                            "n_dialogues": int(ci["n_dialogues"]),
                            "n_reps": int(ci["n_reps"]),
                        }
                    )
                if is_emory:
                    va5 = vec_5sh_cache["dsa_bilinear"]
                    vb5 = vec_5sh_cache[base_model]
                    ci5 = _summarize_ci(
                        va5["point"]["shift_f1"] - vb5["point"]["shift_f1"],
                        va5["reps"]["shift_f1"] - vb5["reps"]["shift_f1"],
                        ctx.n_clusters,
                        ctx.n_reps,
                    )
                    paired_rows.append(
                        {
                            "backbone": bb,
                            "eval_corpus": eval_corpus,
                            "model_a": "dsa_bilinear",
                            "model_b": base_model,
                            "metric": "shift_f1_5class",
                            "diff_point": round(ci5["point"], 6),
                            "boot_mean": round(ci5["boot_mean"], 6),
                            "boot_sd": round(ci5["boot_sd"], 6),
                            "ci95_low": round(ci5["ci95_low"], 6),
                            "ci95_high": round(ci5["ci95_high"], 6),
                            "ci95_excludes_zero": bool(ci5["ci95_low"] > 0.0 or ci5["ci95_high"] < 0.0),
                            "n_dialogues": int(ci5["n_dialogues"]),
                            "n_reps": int(ci5["n_reps"]),
                        }
                    )

    _atomic_write_csv(
        TABLES_ROOT / "protocol2_zeroshot_summary.csv",
        [
            "backbone", "train_corpus", "eval_corpus", "eval_taxonomy", "model",
            "n_eval", "n_seeds", "macro_f1_mean", "macro_f1_sd",
            "macro_f1_ci95_low", "macro_f1_ci95_high",
            "weighted_f1_mean", "weighted_f1_sd", "accuracy_mean", "accuracy_sd",
            "shift_f1_native_mean", "shift_f1_native_sd",
            "shift_f1_native_ci95_low", "shift_f1_native_ci95_high",
            "shift_f1_5class_mean", "shift_f1_5class_sd", "n_dialogues",
        ],
        summary_rows,
    )
    _atomic_write_csv(
        TABLES_ROOT / "protocol2_zeroshot_paired_cis.csv",
        [
            "backbone", "eval_corpus", "model_a", "model_b", "metric",
            "diff_point", "boot_mean", "boot_sd", "ci95_low", "ci95_high",
            "ci95_excludes_zero", "n_dialogues", "n_reps",
        ],
        paired_rows,
    )


def build_protocol3_tables(
    run_rows: Sequence[Dict[str, str]],
    epoch_rows: Sequence[Dict[str, str]],
) -> None:
    p3b_rows = [r for r in run_rows if r["protocol"] == "protocol3_budget"]
    budgets_order = ("0", "500", "1200", "full")
    expected_b = len(BACKBONES) * len(TARGET_CORPORA) * len(PAIRWISE_MODEL_NAMES) * len(budgets_order) * len(SEEDS)
    if len(p3b_rows) != expected_b:
        raise AssertionError(f"Expected {expected_b} Protocol 3 budget rows, got {len(p3b_rows)}")

    b_grouped: Dict[Tuple[str, str, str, str], List[Dict[str, str]]] = {}
    for r in p3b_rows:
        b_grouped.setdefault((r["backbone"], r["eval_corpus"], r["model"], r["budget"]), []).append(r)

    budget_out: List[Dict[str, object]] = []
    for bb in BACKBONES:
        for corpus in TARGET_CORPORA:
            is_emory = corpus == "emorynlp"
            for model in PAIRWISE_MODEL_NAMES:
                for b_str in budgets_order:
                    rows_g = sorted(b_grouped[(bb, corpus, model, b_str)], key=lambda x: int(x["seed"]))
                    if [int(x["seed"]) for x in rows_g] != list(SEEDS):
                        raise AssertionError(f"Missing seeds in P3 budget {bb}/{corpus}/{model}/{b_str}")
                    mf1_m, mf1_s = _mean_sd([_require_float(x["macro_f1"], "p3b.mf1") for x in rows_g])
                    wf1_m, wf1_s = _mean_sd([_require_float(x["weighted_f1"], "p3b.wf1") for x in rows_g])
                    acc_m, acc_s = _mean_sd([_require_float(x["accuracy"], "p3b.acc") for x in rows_g])
                    sf1_m, sf1_s = _mean_sd([_require_float(x["shift_f1"], "p3b.sf1") for x in rows_g])

                    if is_emory:
                        sf1_5_m, sf1_5_s = _mean_sd(
                            [float(json.loads(x["per_class_f1_json"])["shift_f1_5class"]) for x in rows_g]
                        )
                        if b_str != "0":
                            n7_dicts = [json.loads(x["per_class_f1_json"])["native_7class"] for x in rows_g]
                            n7_mf1_m, n7_mf1_s = _mean_sd([float(d["macro_f1"]) for d in n7_dicts])
                            n7_wf1_m, n7_wf1_s = _mean_sd([float(d["weighted_f1"]) for d in n7_dicts])
                            n7_acc_m, n7_acc_s = _mean_sd([float(d["accuracy"]) for d in n7_dicts])
                        else:
                            n7_mf1_m = n7_mf1_s = n7_wf1_m = n7_wf1_s = n7_acc_m = n7_acc_s = float("nan")
                    else:
                        sf1_5_m = sf1_5_s = n7_mf1_m = n7_mf1_s = n7_wf1_m = n7_wf1_s = n7_acc_m = n7_acc_s = float("nan")

                    budget_out.append(
                        {
                            "backbone": bb,
                            "target_corpus": corpus,
                            "model": model,
                            "budget": b_str,
                            "n_seeds": len(SEEDS),
                            "macro_f1_mean": round(mf1_m, 6),
                            "macro_f1_sd": round(mf1_s, 6),
                            "weighted_f1_mean": round(wf1_m, 6),
                            "weighted_f1_sd": round(wf1_s, 6),
                            "accuracy_mean": round(acc_m, 6),
                            "accuracy_sd": round(acc_s, 6),
                            "shift_f1_native_mean": round(sf1_m, 6),
                            "shift_f1_native_sd": round(sf1_s, 6),
                            "shift_f1_5class_mean": round(sf1_5_m, 6) if math.isfinite(sf1_5_m) else float("nan"),
                            "shift_f1_5class_sd": round(sf1_5_s, 6) if math.isfinite(sf1_5_s) else float("nan"),
                            "native7_macro_f1_mean": round(n7_mf1_m, 6) if math.isfinite(n7_mf1_m) else float("nan"),
                            "native7_macro_f1_sd": round(n7_mf1_s, 6) if math.isfinite(n7_mf1_s) else float("nan"),
                            "native7_weighted_f1_mean": round(n7_wf1_m, 6) if math.isfinite(n7_wf1_m) else float("nan"),
                            "native7_accuracy_mean": round(n7_acc_m, 6) if math.isfinite(n7_acc_m) else float("nan"),
                        }
                    )

    _atomic_write_csv(
        TABLES_ROOT / "protocol3_adaptation_budget.csv",
        [
            "backbone", "target_corpus", "model", "budget", "n_seeds",
            "macro_f1_mean", "macro_f1_sd", "weighted_f1_mean", "weighted_f1_sd",
            "accuracy_mean", "accuracy_sd", "shift_f1_native_mean", "shift_f1_native_sd",
            "shift_f1_5class_mean", "shift_f1_5class_sd",
            "native7_macro_f1_mean", "native7_macro_f1_sd",
            "native7_weighted_f1_mean", "native7_accuracy_mean",
        ],
        budget_out,
    )

    ep_best_gate: Dict[Tuple[str, str, str, int, str, str, int], Tuple[float, float]] = {}
    for er in epoch_rows:
        if er["protocol"] not in ("protocol3_ablation_gamma", "protocol3_ablation_rank"):
            continue
        ep_best_gate[
            (er["protocol"], er["backbone"], er["eval_corpus"], int(er["seed"]),
             str(float(er["gamma_min"])), str(int(er["rank"])), int(er["epoch"]))
        ] = (float(er["gate_mean"]), float(er["gate_min"]))

    abl_rows = [
        r for r in run_rows
        if r["protocol"] in ("protocol3_ablation_gamma", "protocol3_ablation_rank")
    ]
    abl_grouped: Dict[Tuple[str, str, str, float, int], List[Dict[str, str]]] = {}
    for r in abl_rows:
        abl_grouped.setdefault(
            (r["protocol"], r["backbone"], r["eval_corpus"], float(r["gamma_min"]), int(r["rank"])),
            [],
        ).append(r)

    abl_out: List[Dict[str, object]] = []
    for (proto, bb, corpus, gm, rk), rows_g in sorted(abl_grouped.items()):
        rows_g = sorted(rows_g, key=lambda x: int(x["seed"]))
        if [int(x["seed"]) for x in rows_g] != list(SEEDS):
            raise AssertionError(f"Missing seeds in ablation {proto}/{bb}/{corpus}/g={gm}/r={rk}")
        mf1_m, mf1_s = _mean_sd([_require_float(x["macro_f1"], "abl.mf1") for x in rows_g])
        wf1_m, wf1_s = _mean_sd([_require_float(x["weighted_f1"], "abl.wf1") for x in rows_g])
        sf1_m, sf1_s = _mean_sd([_require_float(x["shift_f1"], "abl.sf1") for x in rows_g])

        g_means: List[float] = []
        g_mins: List[float] = []
        for x in rows_g:
            ek = (proto, bb, corpus, int(x["seed"]), str(float(x["gamma_min"])), str(int(x["rank"])), int(x["best_epoch"]))
            if ek not in ep_best_gate:
                raise KeyError(f"Missing best_epoch gate metrics for {ek}")
            gm_v, gmin_v = ep_best_gate[ek]
            g_means.append(gm_v)
            g_mins.append(gmin_v)
        gmean_m, _ = _mean_sd(g_means)
        gmin_m, _ = _mean_sd(g_mins)

        abl_out.append(
            {
                "ablation_type": "gamma_min" if proto == "protocol3_ablation_gamma" else "rank",
                "backbone": bb,
                "corpus": corpus,
                "gamma_min": float(gm),
                "rank": int(rk),
                "head_params": int(rows_g[0]["head_params"]),
                "n_seeds": len(SEEDS),
                "macro_f1_mean": round(mf1_m, 6),
                "macro_f1_sd": round(mf1_s, 6),
                "weighted_f1_mean": round(wf1_m, 6),
                "weighted_f1_sd": round(wf1_s, 6),
                "shift_f1_mean": round(sf1_m, 6),
                "shift_f1_sd": round(sf1_s, 6),
                "gate_mean_at_best": round(gmean_m, 6),
                "gate_min_at_best": round(gmin_m, 6),
            }
        )

    _atomic_write_csv(
        TABLES_ROOT / "protocol3_ablations.csv",
        [
            "ablation_type", "backbone", "corpus", "gamma_min", "rank", "head_params", "n_seeds",
            "macro_f1_mean", "macro_f1_sd", "weighted_f1_mean", "weighted_f1_sd",
            "shift_f1_mean", "shift_f1_sd", "gate_mean_at_best", "gate_min_at_best",
        ],
        abl_out,
    )

    prof_path = RAW_ROOT / "tier2_profiling.json"
    if not prof_path.is_file():
        raise FileNotFoundError(f"Missing profiling JSON: {prof_path}")
    prof_records = json.loads(prof_path.read_text(encoding="utf-8"))["records"]
    _atomic_write_csv(
        TABLES_ROOT / "protocol3_profiling.csv",
        [
            "backbone", "model", "head_params", "head_latency_ms_per_turn",
            "head_peak_vram_mb", "e2e_latency_ms_per_turn", "e2e_peak_vram_mb",
            "head_measured_turns", "e2e_measured_turns",
        ],
        prof_records,
    )


def build_tier3_tables(
    run_rows: Sequence[Dict[str, str]],
    epoch_rows: Sequence[Dict[str, str]],
) -> None:
    t3_runs = [r for r in run_rows if r["protocol"] == "tier3_e2e_lora"]
    eval_slices = ("meld_test", "dailydialog_test_full", "dailydialog_test_blind6740")
    expected_n = len(BACKBONES) * len(PAIRWISE_MODEL_NAMES) * len(SEEDS) * len(eval_slices)
    if len(t3_runs) != expected_n:
        raise AssertionError(f"Expected {expected_n} Tier 3 rows, got {len(t3_runs)}")

    t3_epochs = [e for e in epoch_rows if e["protocol"] == "tier3_e2e_lora"]
    ep_gate_lookup: Dict[Tuple[str, str, int, int], Tuple[float, float, float]] = {}
    for e in t3_epochs:
        ep_gate_lookup[(e["backbone"], e["model"], int(e["seed"]), int(e["epoch"]))] = (
            float(e["gate_mean"]),
            float(e["gate_min"]),
            float(e["gate_std"]),
        )

    grouped: Dict[Tuple[str, str, str], List[Dict[str, str]]] = {}
    for r in t3_runs:
        grouped.setdefault((r["backbone"], r["eval_corpus"], r["model"]), []).append(r)

    summary_rows: List[Dict[str, object]] = []
    paired_rows: List[Dict[str, object]] = []
    req_npz = ("y_true", "y_pred", "eval_mask", "shift_true", "shift_pred", "shift_valid", "dialog_ids")

    for bb in BACKBONES:
        meld_npz_map: Dict[str, List[Dict[str, np.ndarray]]] = {}
        dd_npz_map: Dict[str, List[Dict[str, np.ndarray]]] = {}
        for model in PAIRWISE_MODEL_NAMES:
            meld_npz_map[model] = [
                _load_npz_checked(PREDS_DIR / f"t3__{bb}__{model}__s{s}__meld_test.npz", req_npz)
                for s in SEEDS
            ]
            dd_npz_map[model] = [
                _load_npz_checked(PREDS_DIR / f"t3__{bb}__{model}__s{s}__dd_test.npz", req_npz)
                for s in SEEDS
            ]

        for eval_slice in eval_slices:
            sl_start = 1000 if eval_slice == "dailydialog_test_blind6740" else 0
            npz_map = meld_npz_map if eval_slice == "meld_test" else dd_npz_map
            ctx = DialogueBootstrapContext(npz_map["dsa_bilinear"][0]["dialog_ids"][sl_start:])
            vec_cache: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}

            for model in PAIRWISE_MODEL_NAMES:
                rows_g = sorted(grouped[(bb, eval_slice, model)], key=lambda x: int(x["seed"]))
                if [int(x["seed"]) for x in rows_g] != list(SEEDS):
                    raise AssertionError(f"Missing seeds in Tier 3 {bb}/{eval_slice}/{model}")

                st_stats = _extract_model_cluster_stats(ctx, npz_map[model], slice_start=sl_start)
                vec_eval = _eval_metrics_from_stats(ctx, st_stats)
                vec_cache[model] = vec_eval

                mf1_m, mf1_s = _mean_sd([_require_float(x["macro_f1"], "t3.mf1") for x in rows_g])
                wf1_m, wf1_s = _mean_sd([_require_float(x["weighted_f1"], "t3.wf1") for x in rows_g])
                acc_m, acc_s = _mean_sd([_require_float(x["accuracy"], "t3.acc") for x in rows_g])
                sf1_m, sf1_s = _mean_sd([_require_float(x["shift_f1"], "t3.sf1") for x in rows_g])
                vram_m, _ = _mean_sd([_require_float(x["peak_vram_mb"], "t3.vram") for x in rows_g])

                g_means, g_mins, g_stds = [], [], []
                for x in rows_g:
                    gm, gmin, gstd = ep_gate_lookup[(bb, model, int(x["seed"]), int(x["best_epoch"]))]
                    g_means.append(gm)
                    g_mins.append(gmin)
                    g_stds.append(gstd)

                if any(math.isfinite(v) for v in g_means):
                    gm_mean = float(np.mean(g_means))
                    gmin_min = float(np.min(g_mins))
                    gmin_mean = float(np.mean(g_mins))
                    gstd_mean = float(np.mean(g_stds))
                else:
                    gm_mean = gmin_min = gmin_mean = gstd_mean = float("nan")

                ci_mf1 = _summarize_ci(vec_eval["point"]["macro_f1"], vec_eval["reps"]["macro_f1"], ctx.n_clusters, ctx.n_reps)
                ci_sf1 = _summarize_ci(vec_eval["point"]["shift_f1"], vec_eval["reps"]["shift_f1"], ctx.n_clusters, ctx.n_reps)

                summary_rows.append(
                    {
                        "backbone": bb,
                        "eval_corpus": eval_slice,
                        "model": model,
                        "head_params": int(rows_g[0]["head_params"]),
                        "n_eval": int(rows_g[0]["n_eval"]),
                        "n_seeds": len(SEEDS),
                        "macro_f1_mean": round(mf1_m, 6),
                        "macro_f1_sd": round(mf1_s, 6),
                        "macro_f1_ci95_low": round(ci_mf1["ci95_low"], 6),
                        "macro_f1_ci95_high": round(ci_mf1["ci95_high"], 6),
                        "weighted_f1_mean": round(wf1_m, 6),
                        "weighted_f1_sd": round(wf1_s, 6),
                        "accuracy_mean": round(acc_m, 6),
                        "accuracy_sd": round(acc_s, 6),
                        "shift_f1_mean": round(sf1_m, 6),
                        "shift_f1_sd": round(sf1_s, 6),
                        "shift_f1_ci95_low": round(ci_sf1["ci95_low"], 6),
                        "shift_f1_ci95_high": round(ci_sf1["ci95_high"], 6),
                        "gate_mean_avg": round(gm_mean, 6) if math.isfinite(gm_mean) else float("nan"),
                        "gate_min_avg": round(gmin_mean, 6) if math.isfinite(gmin_mean) else float("nan"),
                        "gate_min_worst_seed": round(gmin_min, 6) if math.isfinite(gmin_min) else float("nan"),
                        "gate_std_avg": round(gstd_mean, 6) if math.isfinite(gstd_mean) else float("nan"),
                        "peak_vram_mb_mean": round(vram_m, 2),
                    }
                )

            vec_dsa = vec_cache["dsa_bilinear"]
            for base_model in PAIRWISE_MODEL_NAMES:
                if base_model == "dsa_bilinear":
                    continue
                vec_base = vec_cache[base_model]
                for metric in ("macro_f1", "weighted_f1", "accuracy", "shift_f1"):
                    ci = _summarize_ci(
                        vec_dsa["point"][metric] - vec_base["point"][metric],
                        vec_dsa["reps"][metric] - vec_base["reps"][metric],
                        ctx.n_clusters,
                        ctx.n_reps,
                    )
                    paired_rows.append(
                        {
                            "backbone": bb,
                            "eval_corpus": eval_slice,
                            "model_a": "dsa_bilinear",
                            "model_b": base_model,
                            "metric": metric,
                            "diff_point": round(ci["point"], 6),
                            "boot_mean": round(ci["boot_mean"], 6),
                            "boot_sd": round(ci["boot_sd"], 6),
                            "ci95_low": round(ci["ci95_low"], 6),
                            "ci95_high": round(ci["ci95_high"], 6),
                            "ci95_excludes_zero": bool(ci["ci95_low"] > 0.0 or ci["ci95_high"] < 0.0),
                            "n_dialogues": int(ci["n_dialogues"]),
                            "n_reps": int(ci["n_reps"]),
                        }
                    )

    _atomic_write_csv(
        TABLES_ROOT / "tier3_e2e_factorial_summary.csv",
        [
            "backbone", "eval_corpus", "model", "head_params", "n_eval", "n_seeds",
            "macro_f1_mean", "macro_f1_sd", "macro_f1_ci95_low", "macro_f1_ci95_high",
            "weighted_f1_mean", "weighted_f1_sd", "accuracy_mean", "accuracy_sd",
            "shift_f1_mean", "shift_f1_sd", "shift_f1_ci95_low", "shift_f1_ci95_high",
            "gate_mean_avg", "gate_min_avg", "gate_min_worst_seed", "gate_std_avg",
            "peak_vram_mb_mean",
        ],
        summary_rows,
    )
    _atomic_write_csv(
        TABLES_ROOT / "tier3_e2e_paired_cis.csv",
        [
            "backbone", "eval_corpus", "model_a", "model_b", "metric",
            "diff_point", "boot_mean", "boot_sd", "ci95_low", "ci95_high",
            "ci95_excludes_zero", "n_dialogues", "n_reps",
        ],
        paired_rows,
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest_sha256() -> None:
    files_manifest: Dict[str, Dict[str, object]] = {}
    for sub_dir in (TABLES_ROOT, RAW_ROOT, RESULTS_ROOT / "cache_features"):
        if not sub_dir.exists():
            continue
        for p in sorted(sub_dir.rglob("*")):
            if not p.is_file() or p.name == "manifest_sha256.json":
                continue
            rel = p.relative_to(RESULTS_ROOT).as_posix()
            files_manifest[rel] = {
                "size_bytes": int(p.stat().st_size),
                "sha256": _sha256_file(p),
            }
    _atomic_write_json(
        {
            "schema_version": "1.0",
            "bootstrap_reps": BOOTSTRAP_REPS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "file_count": len(files_manifest),
            "files": files_manifest,
        },
        RESULTS_ROOT / "manifest_sha256.json",
    )


def main() -> None:
    t0 = time.perf_counter()
    TABLES_ROOT.mkdir(parents=True, exist_ok=True)
    run_rows = _read_csv_rows(RAW_ROOT / "run_metrics.csv")
    epoch_rows = _read_csv_rows(RAW_ROOT / "epoch_logs.csv")

    build_protocol1_tables(run_rows)
    build_protocol2_tables(run_rows)
    build_protocol3_tables(run_rows, epoch_rows)
    build_tier3_tables(run_rows, epoch_rows)
    build_manifest_sha256()
    print(
        f"[BuildTables-DONE] All 10 summary/CI tables and manifest_sha256.json verified in {time.perf_counter() - t0:.2f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
