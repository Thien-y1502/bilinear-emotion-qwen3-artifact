"""Tier 2: Full 3-Protocol Multi-Seed GPU Matrix, Ablations, and RTX A2000 Profiling.

Executes on cached Tier 1 float16 representations (`results/cache_features/`) with
CachedSplit resident on GPU and incremental atomic per-run resume caching:
  - Protocol 1: In-Domain Full-Corpus (5 sub-domains x 2 backbones x 7 models x 5 seeds = 350 runs)
  - Protocol 2: Zero-Shot Cross-Corpus (MELD -> DailyDialog, EmoryNLP [aligned 5-class + native & 5-class Shift-F1],
                Friends, EmotionPush x 2 backbones x 7 models x 5 seeds = 280 evaluations)
  - Protocol 3:
      (a) Target Adaptation Budget Sweep (B in {0, 500, 1200, Full} from MELD checkpoint
          across 5 factorial arms x 5 seeds x 4 target corpora x 2 backbones = 800 runs)
      (b) DSA-Bilinear Sensitivity Ablations:
          gamma_min in {0.0, 0.25, 0.5, 0.75, 1.0} (r=32) and r in {8, 16, 32, 64} (gamma_min=0.5)
          across 5 seeds x 5 sub-domains x 2 backbones
      (c) Real RTX A2000 CUDA Profiling (head-only over 1,000 turns + E2E backbone+head over 200 turns, bs=1)

Outputs:
  - `results/raw/runs_tier2/*.json` (atomic per-run checkpoints)
  - `results/raw/preds/*.npz` (Protocol 1 & Protocol 2 per-turn test predictions)
  - `results/raw/tier2_profiling.json`
  - `results/raw/tier2_epoch_logs.csv`, `results/raw/tier2_run_metrics.csv`
  - `results/raw/epoch_logs.csv`, `results/raw/run_metrics.csv` (merged Tier 2 + Tier 3 if present)
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets_erc import (
    CANONICAL_7_NAMES,
    DATA_ROOT_DEFAULT,
    EMORY_WILLCOX_NAMES,
    MELD_TO_5CLASS_INDICES,
    load_corpus_split,
)
from src.losses_metrics import evaluate_aligned_5class
from src.models_dsa import (
    ALL_MODEL_NAMES,
    CONTEXT_MODEL_NAMES,
    PAIRWISE_MODEL_NAMES,
    BackboneLoRAWrapper,
    build_dsa_model,
    count_parameters,
)
from src.train_eval import (
    CachedSplit,
    evaluate_cached_split,
    get_class_names_for_corpus,
    load_cached_split,
    profile_head_cuda_latency_vram,
    select_first_budget_indices,
    train_tier2_head,
)

BACKBONES: Tuple[str, ...] = ("qwen3", "roberta")
CORPORA: Tuple[str, ...] = ("meld", "dailydialog", "emorynlp", "friends", "emotionpush")
TARGET_CORPORA: Tuple[str, ...] = ("dailydialog", "emorynlp", "friends", "emotionpush")
SEEDS: Tuple[int, ...] = (17, 71, 83, 97, 113)
BUDGETS: Tuple[int, ...] = (0, 500, 1200, -1)  # -1 == Full
GAMMA_GRID: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
RANK_GRID: Tuple[int, ...] = (8, 16, 32, 64)
EMORY_NATIVE_TO_5CLASS_INDICES: List[int] = [0, 1, 4, 6, 5]  # neutral, joyful, scared, sad, mad

RESULTS_ROOT = PROJECT_ROOT / "results"
CACHE_ROOT = RESULTS_ROOT / "cache_features"
RAW_ROOT = RESULTS_ROOT / "raw"
RUNS_DIR = RAW_ROOT / "runs_tier2"
PREDS_DIR = RAW_ROOT / "preds"
CKPTS_DIR = RAW_ROOT / "meld_ckpts"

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


def _atomic_torch_save(payload: Dict[str, torch.Tensor], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp.pt")
    torch.save(payload, tmp_path)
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


def _backbone_dim(backbone: str) -> int:
    if backbone == "qwen3":
        return 1024
    if backbone == "roberta":
        return 768
    raise ValueError(f"Unknown backbone: {backbone!r}")


def _batch_size_for_model(model_name: str, budget: Optional[int] = None) -> int:
    if budget is not None and 0 < budget <= 1200:
        return 128
    if model_name in CONTEXT_MODEL_NAMES:
        return 256
    return 512


def _canonical_f1_columns(corpus: str, per_class_f1: Dict[str, float], aligned: bool = False) -> Dict[str, float]:
    nan_val = float("nan")
    if corpus == "emorynlp":
        if aligned:
            return {
                "f1_neutral": float(per_class_f1["neutral"]),
                "f1_surprise": nan_val,
                "f1_fear": float(per_class_f1["fear"]),
                "f1_sadness": float(per_class_f1["sadness"]),
                "f1_joy": float(per_class_f1["joy"]),
                "f1_disgust": nan_val,
                "f1_anger": float(per_class_f1["anger"]),
            }
        return {
            "f1_neutral": float(per_class_f1["neutral"]),
            "f1_surprise": nan_val,
            "f1_fear": float(per_class_f1["scared"]),
            "f1_sadness": float(per_class_f1["sad"]),
            "f1_joy": float(per_class_f1["joyful"]),
            "f1_disgust": nan_val,
            "f1_anger": float(per_class_f1["mad"]),
        }
    return {
        "f1_neutral": float(per_class_f1["neutral"]),
        "f1_surprise": float(per_class_f1["surprise"]),
        "f1_fear": float(per_class_f1["fear"]),
        "f1_sadness": float(per_class_f1["sadness"]),
        "f1_joy": float(per_class_f1["joy"]),
        "f1_disgust": float(per_class_f1["disgust"]),
        "f1_anger": float(per_class_f1["anger"]),
    }


def _budget_label(budget: int) -> str:
    return "full" if budget < 0 else str(budget)


def _format_epoch_rows(
    protocol: str,
    backbone: str,
    train_corpus: str,
    eval_corpus: str,
    model_name: str,
    seed: int,
    gamma_min: float,
    rank: int,
    budget_str: str,
    epoch_logs: Sequence[Dict[str, object]],
) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for ep in epoch_logs:
        out.append(
            {
                "tier": "tier2",
                "protocol": protocol,
                "backbone": backbone,
                "train_corpus": train_corpus,
                "eval_corpus": eval_corpus,
                "model": model_name,
                "seed": int(seed),
                "gamma_min": float(gamma_min) if model_name == "dsa_bilinear" else float("nan"),
                "rank": int(rank) if model_name != "additive_128" else 0,
                "budget": budget_str,
                "epoch": int(ep["epoch"]),
                "train_loss": float(ep["train_loss"]),
                "val_loss": float(ep["val_loss"]),
                "val_macro_f1": float(ep["val_macro_f1"]),
                "val_weighted_f1": float(ep["val_weighted_f1"]),
                "val_accuracy": float(ep["val_accuracy"]),
                "val_shift_f1": float(ep["val_shift_f1"]),
                "gate_mean": float(ep["gate_mean"]),
                "gate_min": float(ep["gate_min"]),
                "gate_std": float(ep["gate_std"]),
                "norm_q_pos": float(ep["norm_q_pos"]),
                "norm_q_neg": float(ep["norm_q_neg"]),
                "elapsed_s": float(ep["elapsed_s"]),
            }
        )
    return out


def _save_pred_npz(
    npz_path: Path,
    predictions: Dict[str, np.ndarray],
    split: CachedSplit,
) -> None:
    payload = dict(predictions)
    payload["label_5class"] = split.label_5class.detach().cpu().numpy().astype(np.int64)
    payload["eval_mask_5class"] = split.eval_mask_5class.detach().cpu().numpy().astype(bool)
    payload["shift_label_5class"] = split.shift_label_5class.detach().cpu().numpy().astype(np.int64)
    payload["shift_valid_5class"] = split.shift_valid_5class.detach().cpu().numpy().astype(bool)
    _atomic_save_npz(npz_path, payload)


def _run_protocol1(device: torch.device) -> None:
    """Protocol 1: In-Domain Full-Corpus (5 sub-domains x 2 backbones x 7 models x 5 seeds)."""
    for bb in BACKBONES:
        dim = _backbone_dim(bb)
        for corpus in CORPORA:
            cdir = CACHE_ROOT / f"{bb}_{corpus}"
            tr = load_cached_split(cdir / "train.npz").to(device)
            dv = load_cached_split(cdir / "dev.npz").to(device)
            te = load_cached_split(cdir / "test.npz").to(device)
            class_names = get_class_names_for_corpus(corpus)
            n_cls = len(class_names)

            for model_name in ALL_MODEL_NAMES:
                bs = _batch_size_for_model(model_name, budget=None)
                for seed in SEEDS:
                    run_key = f"p1__{bb}__{corpus}__{model_name}__s{seed}"
                    json_path = RUNS_DIR / f"{run_key}.json"
                    npz_path = PREDS_DIR / f"{run_key}.npz"
                    ckpt_path = CKPTS_DIR / f"{bb}_{model_name}_seed{seed}.pt"

                    need_ckpt = (corpus == "meld") and (not ckpt_path.is_file())
                    if json_path.is_file() and npz_path.is_file() and not need_ckpt:
                        continue

                    head = build_dsa_model(
                        model_name, dim=dim, proj=128, rank=32, num_classes=n_cls, gamma_min=0.5
                    )
                    head_params = count_parameters(head)
                    res = train_tier2_head(
                        head=head,
                        train_split=tr,
                        val_split=dv,
                        test_split=te,
                        device=device,
                        seed=seed,
                        class_names=class_names,
                        epochs=15,
                        batch_size=bs,
                        lr=1e-3,
                        weight_decay=1e-3,
                        label_smoothing=0.05,
                        shift_loss_weight=0.25,
                        supcon_weight=0.05,
                        supcon_tau=0.1,
                        aligned_5class_eval=False,
                    )

                    if corpus == "meld":
                        _atomic_torch_save(res["best_state_dict"], ckpt_path)

                    tm = res["test_metrics"]
                    preds = tm["predictions"]
                    _save_pred_npz(npz_path, preds, te)

                    f1_cols = _canonical_f1_columns(corpus, tm["per_class_f1"], aligned=False)
                    run_row = {
                        "tier": "tier2",
                        "protocol": "protocol1_indomain",
                        "backbone": bb,
                        "train_corpus": corpus,
                        "eval_corpus": corpus,
                        "model": model_name,
                        "seed": int(seed),
                        "gamma_min": 0.5 if model_name == "dsa_bilinear" else float("nan"),
                        "rank": 32 if model_name != "additive_128" else 0,
                        "budget": "full",
                        "head_params": head_params,
                        "best_epoch": int(res["best_epoch"]),
                        "macro_f1": float(tm["macro_f1"]),
                        "weighted_f1": float(tm["weighted_f1"]),
                        "accuracy": float(tm["accuracy"]),
                        "shift_f1": float(tm["shift_f1"]),
                        **f1_cols,
                        "peak_vram_mb": float(res["peak_vram_mb"]),
                        "latency_ms_per_turn": float("nan"),
                        "n_eval": int(tm["n_eval"]),
                        "per_class_f1_json": json.dumps(tm["per_class_f1"]),
                    }
                    epoch_rows = _format_epoch_rows(
                        protocol="protocol1_indomain",
                        backbone=bb,
                        train_corpus=corpus,
                        eval_corpus=corpus,
                        model_name=model_name,
                        seed=seed,
                        gamma_min=0.5,
                        rank=32,
                        budget_str="full",
                        epoch_logs=res["epoch_logs"],
                    )
                    _atomic_write_json({"run_row": run_row, "epoch_rows": epoch_rows}, json_path)
                    print(
                        f"[P1] {bb}/{corpus}/{model_name} s={seed} "
                        f"mf1={run_row['macro_f1']:.4f} wf1={run_row['weighted_f1']:.4f} "
                        f"sf1={run_row['shift_f1']:.4f}",
                        flush=True,
                    )

            del tr, dv, te
            gc.collect()
            torch.cuda.empty_cache()


def _eval_zeroshot_single(
    head: torch.nn.Module,
    test_split: CachedSplit,
    eval_corpus: str,
    device: torch.device,
) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    is_emory = eval_corpus == "emorynlp"
    tm = evaluate_cached_split(
        head=head,
        split=test_split,
        device=device,
        batch_size=512,
        class_names=EMORY_WILLCOX_NAMES if is_emory else CANONICAL_7_NAMES,
        return_predictions=True,
        aligned_5class=is_emory,
    )
    preds = tm["predictions"]
    if is_emory:
        al = tm["aligned_5class"]
        summary_m = {
            "macro_f1": float(al["macro_f1"]),
            "weighted_f1": float(al["weighted_f1"]),
            "accuracy": float(al["accuracy"]),
            "shift_f1": float(al["shift_f1_native"]),
            "n_eval": int(al["n_eval"]),
            "per_class_f1": al["per_class_f1"],
            "per_class_f1_extra": {
                "aligned_5class": al["per_class_f1"],
                "shift_f1_native": float(al["shift_f1_native"]),
                "shift_f1_5class": float(al["shift_f1_5class"]),
                "n_shift_valid_native": int(al["n_shift_valid_native"]),
                "n_shift_valid_5class": int(al["n_shift_valid_5class"]),
            },
        }
    else:
        summary_m = {
            "macro_f1": float(tm["macro_f1"]),
            "weighted_f1": float(tm["weighted_f1"]),
            "accuracy": float(tm["accuracy"]),
            "shift_f1": float(tm["shift_f1"]),
            "n_eval": int(tm["n_eval"]),
            "per_class_f1": tm["per_class_f1"],
            "per_class_f1_extra": tm["per_class_f1"],
        }
    return summary_m, preds


def _run_protocol2(device: torch.device) -> None:
    """Protocol 2: True Zero-Shot Cross-Corpus Transfer (MELD -> 4 target sub-domains)."""
    for bb in BACKBONES:
        dim = _backbone_dim(bb)
        zs_dir = CACHE_ROOT / f"{bb}_zeroshot_from_meld"
        for eval_corpus in TARGET_CORPORA:
            te = load_cached_split(zs_dir / f"{eval_corpus}_test.npz").to(device)
            for model_name in ALL_MODEL_NAMES:
                for seed in SEEDS:
                    run_key = f"p2__{bb}__meld_to_{eval_corpus}__{model_name}__s{seed}"
                    json_path = RUNS_DIR / f"{run_key}.json"
                    npz_path = PREDS_DIR / f"{run_key}.npz"
                    if json_path.is_file() and npz_path.is_file():
                        continue

                    ckpt_path = CKPTS_DIR / f"{bb}_{model_name}_seed{seed}.pt"
                    if not ckpt_path.is_file():
                        raise FileNotFoundError(f"MELD checkpoint missing for Protocol 2: {ckpt_path}")

                    head = build_dsa_model(
                        model_name, dim=dim, proj=128, rank=32, num_classes=7, gamma_min=0.5
                    ).to(device)
                    state = torch.load(ckpt_path, map_location=device, weights_only=False)
                    head.load_state_dict(state, strict=True)
                    head_params = count_parameters(head)

                    torch.cuda.reset_peak_memory_stats(device)
                    sm, preds = _eval_zeroshot_single(head, te, eval_corpus, device)
                    peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
                    _save_pred_npz(npz_path, preds, te)

                    f1_cols = _canonical_f1_columns(
                        eval_corpus, sm["per_class_f1"], aligned=(eval_corpus == "emorynlp")
                    )
                    run_row = {
                        "tier": "tier2",
                        "protocol": "protocol2_zeroshot",
                        "backbone": bb,
                        "train_corpus": "meld",
                        "eval_corpus": eval_corpus,
                        "model": model_name,
                        "seed": int(seed),
                        "gamma_min": 0.5 if model_name == "dsa_bilinear" else float("nan"),
                        "rank": 32 if model_name != "additive_128" else 0,
                        "budget": "0",
                        "head_params": head_params,
                        "best_epoch": 0,
                        "macro_f1": float(sm["macro_f1"]),
                        "weighted_f1": float(sm["weighted_f1"]),
                        "accuracy": float(sm["accuracy"]),
                        "shift_f1": float(sm["shift_f1"]),
                        **f1_cols,
                        "peak_vram_mb": peak_vram,
                        "latency_ms_per_turn": float("nan"),
                        "n_eval": int(sm["n_eval"]),
                        "per_class_f1_json": json.dumps(sm["per_class_f1_extra"]),
                    }
                    _atomic_write_json({"run_row": run_row, "epoch_rows": []}, json_path)
                    print(
                        f"[P2] {bb} MELD->{eval_corpus} {model_name} s={seed} "
                        f"mf1={run_row['macro_f1']:.4f} sf1={run_row['shift_f1']:.4f}",
                        flush=True,
                    )

            del te
            gc.collect()
            torch.cuda.empty_cache()


def _run_protocol3_budget(device: torch.device) -> None:
    """Protocol 3(a): Target Adaptation Budget Sweep (B in {0, 500, 1200, Full})."""
    for bb in BACKBONES:
        dim = _backbone_dim(bb)
        zs_dir = CACHE_ROOT / f"{bb}_zeroshot_from_meld"
        for target_corpus in TARGET_CORPORA:
            tr = load_cached_split(zs_dir / f"{target_corpus}_train.npz").to(device)
            dv = load_cached_split(zs_dir / f"{target_corpus}_dev.npz").to(device)
            te = load_cached_split(zs_dir / f"{target_corpus}_test.npz").to(device)
            class_names = get_class_names_for_corpus(target_corpus)
            is_emory = target_corpus == "emorynlp"

            for model_name in PAIRWISE_MODEL_NAMES:
                for budget in BUDGETS:
                    b_str = _budget_label(budget)
                    bs = _batch_size_for_model(model_name, budget=budget if budget > 0 else None)
                    for seed in SEEDS:
                        run_key = f"p3b__{bb}__{target_corpus}__{model_name}__b{b_str}__s{seed}"
                        json_path = RUNS_DIR / f"{run_key}.json"
                        if json_path.is_file():
                            continue

                        ckpt_path = CKPTS_DIR / f"{bb}_{model_name}_seed{seed}.pt"
                        if not ckpt_path.is_file():
                            raise FileNotFoundError(f"MELD checkpoint missing for Protocol 3: {ckpt_path}")
                        meld_state = torch.load(ckpt_path, map_location="cpu", weights_only=False)

                        head = build_dsa_model(
                            model_name, dim=dim, proj=128, rank=32, num_classes=7, gamma_min=0.5
                        )
                        head_params = count_parameters(head)

                        if budget == 0:
                            head = head.to(device)
                            head.load_state_dict({k: v.to(device) for k, v in meld_state.items()}, strict=True)
                            torch.cuda.reset_peak_memory_stats(device)
                            sm, _ = _eval_zeroshot_single(head, te, target_corpus, device)
                            peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
                            f1_cols = _canonical_f1_columns(
                                target_corpus, sm["per_class_f1"], aligned=is_emory
                            )
                            run_row = {
                                "tier": "tier2",
                                "protocol": "protocol3_budget",
                                "backbone": bb,
                                "train_corpus": target_corpus,
                                "eval_corpus": target_corpus,
                                "model": model_name,
                                "seed": int(seed),
                                "gamma_min": 0.5 if model_name == "dsa_bilinear" else float("nan"),
                                "rank": 32 if model_name != "additive_128" else 0,
                                "budget": "0",
                                "head_params": head_params,
                                "best_epoch": 0,
                                "macro_f1": float(sm["macro_f1"]),
                                "weighted_f1": float(sm["weighted_f1"]),
                                "accuracy": float(sm["accuracy"]),
                                "shift_f1": float(sm["shift_f1"]),
                                **f1_cols,
                                "peak_vram_mb": peak_vram,
                                "latency_ms_per_turn": float("nan"),
                                "n_eval": int(sm["n_eval"]),
                                "per_class_f1_json": json.dumps(sm["per_class_f1_extra"]),
                            }
                            _atomic_write_json({"run_row": run_row, "epoch_rows": []}, json_path)
                            continue

                        tr_idx = select_first_budget_indices(tr, None if budget < 0 else budget)
                        res = train_tier2_head(
                            head=head,
                            train_split=tr,
                            val_split=dv,
                            test_split=te,
                            device=device,
                            seed=seed,
                            class_names=class_names,
                            epochs=15,
                            batch_size=bs,
                            lr=1e-3,
                            weight_decay=1e-3,
                            label_smoothing=0.05,
                            shift_loss_weight=0.25,
                            supcon_weight=0.05,
                            supcon_tau=0.1,
                            train_indices=tr_idx,
                            init_state_dict=meld_state,
                            aligned_5class_eval=False,
                        )
                        tm = res["test_metrics"]

                        if is_emory:
                            preds = tm["predictions"]
                            al = evaluate_aligned_5class(
                                logits_7=preds["logits"],
                                y_true_5=te.label_5class.cpu().numpy(),
                                eval_mask_5=te.eval_mask_5class.cpu().numpy(),
                                shift_true_5=te.shift_label_5class.cpu().numpy(),
                                shift_pred=preds["shift_pred"],
                                shift_valid_5=te.shift_valid_5class.cpu().numpy(),
                                shift_true_native=preds["shift_true"],
                                shift_valid_native=preds["shift_valid"],
                                meld_indices=EMORY_NATIVE_TO_5CLASS_INDICES,
                            )
                            f1_cols = _canonical_f1_columns(
                                target_corpus, al["per_class_f1"], aligned=True
                            )
                            extra_json = {
                                "aligned_5class": al["per_class_f1"],
                                "shift_f1_native": float(al["shift_f1_native"]),
                                "shift_f1_5class": float(al["shift_f1_5class"]),
                                "n_eval_5class": int(al["n_eval"]),
                                "native_7class": {
                                    "macro_f1": float(tm["macro_f1"]),
                                    "weighted_f1": float(tm["weighted_f1"]),
                                    "accuracy": float(tm["accuracy"]),
                                    "shift_f1": float(tm["shift_f1"]),
                                    "n_eval": int(tm["n_eval"]),
                                    "per_class_f1": tm["per_class_f1"],
                                },
                            }
                            macro_out = float(al["macro_f1"])
                            wf1_out = float(al["weighted_f1"])
                            acc_out = float(al["accuracy"])
                            sf1_out = float(al["shift_f1_native"])
                            n_eval_out = int(al["n_eval"])
                        else:
                            f1_cols = _canonical_f1_columns(
                                target_corpus, tm["per_class_f1"], aligned=False
                            )
                            extra_json = tm["per_class_f1"]
                            macro_out = float(tm["macro_f1"])
                            wf1_out = float(tm["weighted_f1"])
                            acc_out = float(tm["accuracy"])
                            sf1_out = float(tm["shift_f1"])
                            n_eval_out = int(tm["n_eval"])

                        run_row = {
                            "tier": "tier2",
                            "protocol": "protocol3_budget",
                            "backbone": bb,
                            "train_corpus": target_corpus,
                            "eval_corpus": target_corpus,
                            "model": model_name,
                            "seed": int(seed),
                            "gamma_min": 0.5 if model_name == "dsa_bilinear" else float("nan"),
                            "rank": 32 if model_name != "additive_128" else 0,
                            "budget": b_str,
                            "head_params": head_params,
                            "best_epoch": int(res["best_epoch"]),
                            "macro_f1": macro_out,
                            "weighted_f1": wf1_out,
                            "accuracy": acc_out,
                            "shift_f1": sf1_out,
                            **f1_cols,
                            "peak_vram_mb": float(res["peak_vram_mb"]),
                            "latency_ms_per_turn": float("nan"),
                            "n_eval": n_eval_out,
                            "per_class_f1_json": json.dumps(extra_json),
                        }
                        epoch_rows = _format_epoch_rows(
                            protocol="protocol3_budget",
                            backbone=bb,
                            train_corpus=target_corpus,
                            eval_corpus=target_corpus,
                            model_name=model_name,
                            seed=seed,
                            gamma_min=0.5,
                            rank=32,
                            budget_str=b_str,
                            epoch_logs=res["epoch_logs"],
                        )
                        _atomic_write_json({"run_row": run_row, "epoch_rows": epoch_rows}, json_path)

                print(f"[P3-Budget] {bb}/{target_corpus}/{model_name} B={b_str} done", flush=True)

            del tr, dv, te
            gc.collect()
            torch.cuda.empty_cache()


def _run_protocol3_ablations(device: torch.device) -> None:
    """Protocol 3(b): DSA-Bilinear sensitivity on gamma_min and rank across 5 sub-domains x 5 seeds."""
    bs = _batch_size_for_model("dsa_bilinear", budget=None)
    for bb in BACKBONES:
        dim = _backbone_dim(bb)
        for corpus in CORPORA:
            cdir = CACHE_ROOT / f"{bb}_{corpus}"
            tr = load_cached_split(cdir / "train.npz").to(device)
            dv = load_cached_split(cdir / "dev.npz").to(device)
            te = load_cached_split(cdir / "test.npz").to(device)
            class_names = get_class_names_for_corpus(corpus)
            n_cls = len(class_names)

            configs: List[Tuple[str, float, int]] = []
            for gm in GAMMA_GRID:
                configs.append(("protocol3_ablation_gamma", gm, 32))
            for rk in RANK_GRID:
                configs.append(("protocol3_ablation_rank", 0.5, rk))

            for proto, gm, rk in configs:
                for seed in SEEDS:
                    run_key = f"p3a__{proto}__{bb}__{corpus}__g{gm}__r{rk}__s{seed}"
                    json_path = RUNS_DIR / f"{run_key}.json"
                    if json_path.is_file():
                        continue

                    # Canonical default (gamma_min=0.5, rank=32) matches Protocol 1 dsa_bilinear identically
                    if abs(gm - 0.5) < 1e-9 and rk == 32:
                        p1_json = RUNS_DIR / f"p1__{bb}__{corpus}__dsa_bilinear__s{seed}.json"
                        if p1_json.is_file():
                            p1_data = json.loads(p1_json.read_text(encoding="utf-8"))
                            row_copy = dict(p1_data["run_row"])
                            row_copy["protocol"] = proto
                            ep_copy = [dict(e, protocol=proto) for e in p1_data["epoch_rows"]]
                            _atomic_write_json({"run_row": row_copy, "epoch_rows": ep_copy}, json_path)
                            continue

                    head = build_dsa_model(
                        "dsa_bilinear", dim=dim, proj=128, rank=rk, num_classes=n_cls, gamma_min=gm
                    )
                    head_params = count_parameters(head)
                    res = train_tier2_head(
                        head=head,
                        train_split=tr,
                        val_split=dv,
                        test_split=te,
                        device=device,
                        seed=seed,
                        class_names=class_names,
                        epochs=15,
                        batch_size=bs,
                        lr=1e-3,
                        weight_decay=1e-3,
                        label_smoothing=0.05,
                        shift_loss_weight=0.25,
                        supcon_weight=0.05,
                        supcon_tau=0.1,
                        aligned_5class_eval=False,
                    )
                    tm = res["test_metrics"]
                    f1_cols = _canonical_f1_columns(corpus, tm["per_class_f1"], aligned=False)
                    run_row = {
                        "tier": "tier2",
                        "protocol": proto,
                        "backbone": bb,
                        "train_corpus": corpus,
                        "eval_corpus": corpus,
                        "model": "dsa_bilinear",
                        "seed": int(seed),
                        "gamma_min": float(gm),
                        "rank": int(rk),
                        "budget": "full",
                        "head_params": head_params,
                        "best_epoch": int(res["best_epoch"]),
                        "macro_f1": float(tm["macro_f1"]),
                        "weighted_f1": float(tm["weighted_f1"]),
                        "accuracy": float(tm["accuracy"]),
                        "shift_f1": float(tm["shift_f1"]),
                        **f1_cols,
                        "peak_vram_mb": float(res["peak_vram_mb"]),
                        "latency_ms_per_turn": float("nan"),
                        "n_eval": int(tm["n_eval"]),
                        "per_class_f1_json": json.dumps(tm["per_class_f1"]),
                    }
                    epoch_rows = _format_epoch_rows(
                        protocol=proto,
                        backbone=bb,
                        train_corpus=corpus,
                        eval_corpus=corpus,
                        model_name="dsa_bilinear",
                        seed=seed,
                        gamma_min=gm,
                        rank=rk,
                        budget_str="full",
                        epoch_logs=res["epoch_logs"],
                    )
                    _atomic_write_json({"run_row": run_row, "epoch_rows": epoch_rows}, json_path)

                print(f"[P3-Abl] {proto} {bb}/{corpus} gm={gm} r={rk} done", flush=True)

            del tr, dv, te
            gc.collect()
            torch.cuda.empty_cache()


def _profile_e2e_turn_latency(
    wrapper: BackboneLoRAWrapper,
    head: torch.nn.Module,
    records: Sequence,
    device: torch.device,
    autocast_dtype: torch.dtype,
    n_turns: int = 200,
    warmup: int = 20,
) -> Dict[str, float]:
    """Measure real RTX A2000 E2E backbone + head inference latency (batch_size=1) via CUDA events."""
    wrapper.eval()
    head = head.to(device).eval()
    is_ctx = bool(getattr(head, "is_context_model", False))

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    history_embs: List[torch.Tensor] = []
    history_spks: List[int] = []
    speaker_vocab: Dict[str, int] = {}
    prev_dlg = ""

    total = warmup + n_turns
    with torch.no_grad():
        for i in range(total):
            if i == warmup:
                torch.cuda.synchronize(device)
                start_ev.record()
            rec = records[i % len(records)]
            if rec.dialog_id != prev_dlg:
                history_embs.clear()
                history_spks.clear()
                prev_dlg = rec.dialog_id

            if rec.speaker not in speaker_vocab:
                speaker_vocab[rec.speaker] = len(speaker_vocab)
            spk_id = speaker_vocab[rec.speaker]

            if is_ctx:
                h_cur = wrapper.encode_texts(
                    [rec.current_text], max_length=64, device=device, autocast_dtype=autocast_dtype
                )
                history_embs.append(h_cur.squeeze(0))
                history_spks.append(spk_id)
                if len(history_embs) > 9:
                    history_embs.pop(0)
                    history_spks.pop(0)
                h_seq = torch.stack(history_embs, dim=0).unsqueeze(0)
                seq_mask = torch.ones((1, h_seq.size(1)), dtype=torch.bool, device=device)
                seq_spks = torch.tensor([history_spks], dtype=torch.long, device=device)
                _ = head(h_seq, seq_mask, seq_speakers=seq_spks, return_aux=False)
            else:
                h_ctx = wrapper.encode_texts(
                    [rec.context_text], max_length=128, device=device, autocast_dtype=autocast_dtype
                )
                h_cur = wrapper.encode_texts(
                    [rec.current_text], max_length=64, device=device, autocast_dtype=autocast_dtype
                )
                _ = head(h_ctx, h_cur, return_aux=False)

        end_ev.record()
        torch.cuda.synchronize(device)
        elapsed_ms = float(start_ev.elapsed_time(end_ev))
        peak_vram = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))

    return {
        "e2e_latency_ms_per_turn": float(elapsed_ms / n_turns),
        "e2e_peak_vram_mb": peak_vram,
        "e2e_measured_turns": int(n_turns),
    }


def _run_protocol3_profiling(device: torch.device) -> Dict[Tuple[str, str], float]:
    """Protocol 3(c): Real RTX A2000 CUDA head-only (1,000 turns) + E2E (200 turns) profiling."""
    prof_path = RAW_ROOT / "tier2_profiling.json"
    if prof_path.is_file():
        payload = json.loads(prof_path.read_text(encoding="utf-8"))
        rows = payload["records"]
        return {(r["backbone"], r["model"]): float(r["head_latency_ms_per_turn"]) for r in rows}

    autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    meld_test_recs = load_corpus_split("meld", "test", DATA_ROOT_DEFAULT)
    records_out: List[Dict[str, object]] = []

    for bb in BACKBONES:
        dim = _backbone_dim(bb)
        te = load_cached_split(CACHE_ROOT / f"{bb}_meld" / "test.npz").to(device)

        head_results: Dict[str, Dict[str, float]] = {}
        for model_name in ALL_MODEL_NAMES:
            head = build_dsa_model(
                model_name, dim=dim, proj=128, rank=32, num_classes=7, gamma_min=0.5
            )
            ckpt = CKPTS_DIR / f"{bb}_{model_name}_seed17.pt"
            if ckpt.is_file():
                head.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=True)
            hp = profile_head_cuda_latency_vram(
                head, te, device=device, n_turns=1000, warmup=100, batch_size=1
            )
            head_results[model_name] = {
                "params": float(count_parameters(head)),
                "head_latency_ms_per_turn": float(hp["latency_ms_per_turn"]),
                "head_peak_vram_mb": float(hp["peak_vram_mb"]),
            }
            del head
            torch.cuda.empty_cache()

        del te
        gc.collect()
        torch.cuda.empty_cache()

        wrapper = BackboneLoRAWrapper(
            backbone=bb,
            dtype=autocast_dtype,
            local_files_only=True,
            lora_r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            gradient_checkpointing=False,
        ).to(device)
        for model_name in ALL_MODEL_NAMES:
            head = build_dsa_model(
                model_name, dim=dim, proj=128, rank=32, num_classes=7, gamma_min=0.5
            )
            e2e = _profile_e2e_turn_latency(
                wrapper, head, meld_test_recs, device, autocast_dtype, n_turns=200, warmup=20
            )
            hr = head_results[model_name]
            rec = {
                "backbone": bb,
                "model": model_name,
                "head_params": int(hr["params"]),
                "head_latency_ms_per_turn": round(hr["head_latency_ms_per_turn"], 5),
                "head_peak_vram_mb": round(hr["head_peak_vram_mb"], 2),
                "e2e_latency_ms_per_turn": round(e2e["e2e_latency_ms_per_turn"], 4),
                "e2e_peak_vram_mb": round(e2e["e2e_peak_vram_mb"], 2),
                "head_measured_turns": 1000,
                "e2e_measured_turns": int(e2e["e2e_measured_turns"]),
            }
            records_out.append(rec)
            print(
                f"[P3-Prof] {bb}/{model_name} head={rec['head_latency_ms_per_turn']:.3f}ms "
                f"e2e={rec['e2e_latency_ms_per_turn']:.2f}ms vram={rec['e2e_peak_vram_mb']:.1f}MB",
                flush=True,
            )
            del head
            torch.cuda.empty_cache()

        del wrapper
        gc.collect()
        torch.cuda.empty_cache()

    _atomic_write_json(
        {"gpu": torch.cuda.get_device_name(device), "records": records_out},
        prof_path,
    )
    return {(r["backbone"], r["model"]): float(r["head_latency_ms_per_turn"]) for r in records_out}


def consolidate_raw_csvs(latency_map: Dict[Tuple[str, str], float]) -> None:
    """Deterministically assemble tier2_run_metrics.csv, tier2_epoch_logs.csv, and merged raw CSVs."""
    run_rows: List[Dict[str, object]] = []
    epoch_rows: List[Dict[str, object]] = []

    for json_path in sorted(RUNS_DIR.glob("*.json")):
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        rr = dict(payload["run_row"])
        key = (str(rr["backbone"]), str(rr["model"]))
        if key not in latency_map:
            raise KeyError(f"Missing profiling latency for {key}")
        rr["latency_ms_per_turn"] = latency_map[key]
        run_rows.append(rr)
        epoch_rows.extend(payload["epoch_rows"])

    _atomic_write_csv(RAW_ROOT / "tier2_run_metrics.csv", RUN_METRIC_COLUMNS, run_rows)
    _atomic_write_csv(RAW_ROOT / "tier2_epoch_logs.csv", EPOCH_LOG_COLUMNS, epoch_rows)

    # Merge with Tier 3 CSVs if already generated
    all_runs = list(run_rows)
    all_epochs = list(epoch_rows)
    t3_runs_csv = RAW_ROOT / "tier3_run_metrics.csv"
    t3_epochs_csv = RAW_ROOT / "tier3_epoch_logs.csv"
    if t3_runs_csv.is_file():
        with open(t3_runs_csv, "r", encoding="utf-8", newline="") as f:
            all_runs.extend(list(csv.DictReader(f)))
    if t3_epochs_csv.is_file():
        with open(t3_epochs_csv, "r", encoding="utf-8", newline="") as f:
            all_epochs.extend(list(csv.DictReader(f)))

    _atomic_write_csv(RAW_ROOT / "run_metrics.csv", RUN_METRIC_COLUMNS, all_runs)
    _atomic_write_csv(RAW_ROOT / "epoch_logs.csv", EPOCH_LOG_COLUMNS, all_epochs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 2 Protocols 1, 2, 3.")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["p1", "p2", "p3_budget", "p3_ablation", "p3_profile"],
        choices=["p1", "p2", "p3_budget", "p3_ablation", "p3_profile"],
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for run_all_protocols.py")

    device = torch.device("cuda:0")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    CKPTS_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    if "p1" in args.stages:
        _run_protocol1(device)
    if "p2" in args.stages:
        _run_protocol2(device)
    if "p3_budget" in args.stages:
        _run_protocol3_budget(device)
    if "p3_ablation" in args.stages:
        _run_protocol3_ablations(device)

    latency_map = _run_protocol3_profiling(device)
    consolidate_raw_csvs(latency_map)

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"[Tier2-DONE] Completed in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
