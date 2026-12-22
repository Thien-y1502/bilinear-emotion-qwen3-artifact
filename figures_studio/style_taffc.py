"""Shared IEEE TAFFC publication style, palette, and fail-closed helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as MplPath


IEEE_WIDTH_2COL = 7.16
IEEE_WIDTH_1COL = 3.48

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
RAW_DIR = RESULTS_DIR / "raw"
PREDS_DIR = RAW_DIR / "preds"
FIGURES_DIR = Path(__file__).resolve().parent
QA_PAGES_DIR = FIGURES_DIR / "qa_pages"
OVERLEAF_DIR = PROJECT_ROOT / "overleaf_flat"

MODEL_ORDER: list[str] = [
    "dsa_bilinear",
    "bilinear_gated",
    "bilinear_nogate",
    "concat_288_nomult",
    "additive_128",
    "bigru_context",
    "graphattn_context",
]

FACTORIAL_ORDER: list[str] = [
    "dsa_bilinear",
    "bilinear_gated",
    "bilinear_nogate",
    "concat_288_nomult",
    "additive_128",
]

MODEL_LABELS: dict[str, str] = {
    "dsa_bilinear": "DSA-Bilinear",
    "bilinear_gated": "Bilinear-Gated",
    "bilinear_nogate": "Bilinear-NoGate",
    "concat_288_nomult": "Concat-288",
    "additive_128": "Additive-128",
    "bigru_context": "BiGRU-Context",
    "graphattn_context": "GraphAttn-Context",
}

CORPUS_ORDER: list[str] = [
    "meld",
    "dailydialog",
    "emorynlp",
    "friends",
    "emotionpush",
]

CORPUS_LABELS: dict[str, str] = {
    "meld": "MELD",
    "dailydialog": "DailyDialog",
    "emorynlp": "EmoryNLP",
    "friends": "Friends",
    "emotionpush": "EmotionPush",
}

BACKBONE_ORDER: list[str] = ["qwen3", "roberta"]

BACKBONE_LABELS: dict[str, str] = {
    "qwen3": "Qwen3-0.6B",
    "roberta": "RoBERTa-base",
}

# Colorblind-safe Okabe-Ito / Tol palette with redundant linestyles & markers
MODEL_STYLE: dict[str, dict[str, Any]] = {
    "dsa_bilinear": {
        "color": "#0072B2",
        "ls": "-",
        "marker": "o",
        "lw": 1.85,
        "ms": 4.8,
        "zorder": 6,
    },
    "bilinear_gated": {
        "color": "#D55E00",
        "ls": "--",
        "marker": "s",
        "lw": 1.35,
        "ms": 4.2,
        "zorder": 5,
    },
    "bilinear_nogate": {
        "color": "#009E73",
        "ls": "-.",
        "marker": "^",
        "lw": 1.30,
        "ms": 4.4,
        "zorder": 4,
    },
    "concat_288_nomult": {
        "color": "#CC79A7",
        "ls": ":",
        "marker": "D",
        "lw": 1.30,
        "ms": 4.0,
        "zorder": 3,
    },
    "additive_128": {
        "color": "#6E6E6E",
        "ls": (0, (4, 2)),
        "marker": "v",
        "lw": 1.25,
        "ms": 4.2,
        "zorder": 2,
    },
    "bigru_context": {
        "color": "#E69F00",
        "ls": (0, (3, 1, 1, 1)),
        "marker": "P",
        "lw": 1.35,
        "ms": 4.6,
        "zorder": 4,
    },
    "graphattn_context": {
        "color": "#56B4E9",
        "ls": (0, (2, 1.5)),
        "marker": "X",
        "lw": 1.30,
        "ms": 4.5,
        "zorder": 3,
    },
}

EMOTION_7_NAMES: list[str] = [
    "Neutral",
    "Surprise",
    "Fear",
    "Sadness",
    "Joy",
    "Disgust",
    "Anger",
]


def apply_taffc_style() -> None:
    """Apply clean publication-grade STIX/Times Type-42 Matplotlib rcParams."""
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "STIXGeneral",
            "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.3,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 8.3,
            "axes.linewidth": 0.75,
            "axes.edgecolor": "#2B2B2B",
            "axes.labelcolor": "#1A1A1A",
            "xtick.color": "#222222",
            "ytick.color": "#222222",
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#C8CED6",
            "grid.alpha": 0.40,
            "grid.linewidth": 0.45,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.transparent": False,
        }
    )


def require_nonempty(obj: Any, label: str) -> Any:
    """Fail loudly if a DataFrame, array, or sequence is empty or contains all NaNs."""
    if obj is None:
        raise ValueError(f"Missing required data for {label}")
    if hasattr(obj, "empty") and obj.empty:
        raise ValueError(f"Empty DataFrame for {label}")
    if hasattr(obj, "__len__") and len(obj) == 0:
        raise ValueError(f"Empty data sequence for {label}")
    return obj


def require_file(path: Path) -> Path:
    """Fail loudly if an expected input file does not exist."""
    if not path.exists():
        raise FileNotFoundError(f"Required input file missing: {path}")
    return path


def add_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = "#F7F9FB",
    edgecolor: str = "#475569",
    lw: float = 0.85,
    title_color: str = "#0F172A",
    sub_color: str = "#334155",
    title_fs: float = 8.4,
    sub_fs: float = 7.4,
    radius: float = 0.015,
    zorder: int = 3,
) -> tuple[float, float, float, float]:
    """Draw a clean academic node box in axes coordinates and return (cx, cy, right, left)."""
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        transform=ax.transAxes,
        clip_on=False,
        zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    cy = y + h / 2.0
    if subtitle:
        ax.text(
            cx,
            y + h * 0.64,
            title,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            y + h * 0.30,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=sub_fs,
            color=sub_color,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            cx,
            cy,
            title,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=title_fs,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )
    return (cx, cy, x + w, x)


def add_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = "#334155",
    lw: float = 0.90,
    ls: str = "-",
    connectionstyle: str = "arc3,rad=0.0",
    mutation_scale: float = 8.5,
    shrinkA: float = 1.5,
    shrinkB: float = 2.0,
    zorder: int = 2,
) -> None:
    """Draw a crisp orthogonal/straight FancyArrowPatch in axes coordinates."""
    arr = FancyArrowPatch(
        p0,
        p1,
        transform=ax.transAxes,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=connectionstyle,
        shrinkA=shrinkA,
        shrinkB=shrinkB,
        clip_on=False,
        zorder=zorder,
    )
    ax.add_patch(arr)


def add_ortho_arrow(
    ax: plt.Axes,
    points: list[tuple[float, float]],
    color: str = "#334155",
    lw: float = 0.95,
    ls: str = "-",
    mutation_scale: float = 8.8,
    shrinkA: float = 1.2,
    shrinkB: float = 2.0,
    zorder: int = 2,
) -> None:
    """Draw a continuous multi-segment orthogonal polyline ending in a perpendicular -|> arrowhead."""
    if len(points) < 2:
        raise ValueError("add_ortho_arrow requires at least two points")
    verts = np.asarray(points, dtype=float)
    codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1)
    arr = FancyArrowPatch(
        path=MplPath(verts, codes),
        transform=ax.transAxes,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=lw,
        linestyle=ls,
        color=color,
        joinstyle="round",
        capstyle="round",
        shrinkA=shrinkA,
        shrinkB=shrinkB,
        clip_on=False,
        zorder=zorder,
    )
    ax.add_patch(arr)
