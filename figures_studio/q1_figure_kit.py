"""Reusable Q1 / Top-Journal Figure Craftsmanship Kit (V2).

Enforces:
- LaTeX-matched serif typography:
  * IEEE (`IEEEtran`) & Elsevier (`cas-sc`) -> STIXGeneral / Times New Roman + mathtext.fontset='stix'
  * Springer (`sn-jnl`) -> Computer Modern (cmr10) + mathtext.fontset='cm'
- Effective printed font floor >= 9.0 pt at exact target column width
- Colorblind-safe Okabe-Ito palette with distinct markers/linestyles
- Strict orthogonal (`--|` / `|-`) elbow callouts (zero diagonal arrows crossing data)
- Traceable export: Type-42 PDF + editable live-<text> SVG + 600 DPI PNG + provenance.json
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Okabe-Ito colorblind-safe publication palette
OI: Dict[str, str] = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "gold": "#B87D00",
    "sky": "#56B4E9",
    "vermilion": "#D55E00",
    "slate": "#2C3E50",
    "grey": "#64748B",
    "black": "#111827",
    "blue_bg": "#EFF6FB",
    "orange_bg": "#FDF2EB",
    "green_bg": "#EEF8F4",
    "purple_bg": "#FAF1F6",
    "gold_bg": "#FDF8EA",
    "slate_bg": "#F4F6F8",
}

PRESETS: Dict[str, Dict] = {
    "ieee_journal": {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "width_1col": 3.50,
        "width_2col": 7.16,
    },
    "elsevier_cassc": {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "width_1col": 4.80,
        "width_2col": 6.60,
    },
    "springer_snjnl": {
        "font.family": "serif",
        "font.serif": ["cmr10", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "width_1col": 4.80,
        "width_2col": 6.20,
    },
}


def apply_style(
    preset: str = "ieee_journal",
    base_font: float = 10.0,
    title_font: float = 10.5,
    tick_font: float = 9.5,
    legend_font: float = 9.0,
) -> Dict:
    """Apply LaTeX-matched publication typography with strict >= 9.0 pt floor."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {list(PRESETS)}")
    p = PRESETS[preset]
    base_font = max(9.5, float(base_font))
    title_font = max(10.0, float(title_font))
    tick_font = max(9.0, float(tick_font))
    legend_font = max(9.0, float(legend_font))

    rc = {
        "font.family": p["font.family"],
        "font.serif": p["font.serif"],
        "mathtext.fontset": p["mathtext.fontset"],
        "axes.formatter.use_mathtext": p.get("axes.formatter.use_mathtext", False),
        "font.size": base_font,
        "axes.titlesize": title_font,
        "axes.titleweight": "bold",
        "axes.labelsize": base_font,
        "xtick.labelsize": tick_font,
        "ytick.labelsize": tick_font,
        "legend.fontsize": legend_font,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.framealpha": 0.96,
        "legend.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.edgecolor": "#334155",
        "grid.linestyle": ":",
        "grid.linewidth": 0.65,
        "grid.alpha": 0.45,
        "lines.linewidth": 1.85,
        "lines.markersize": 5.8,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",  # keep live editable <text> nodes in SVG
    }
    plt.rcParams.update(rc)
    return p


def style_axes(ax, grid: str = "major") -> None:
    """Clean journal axes: despined top/right, subtle grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, which=grid, linestyle=":", linewidth=0.65, alpha=0.45)


def ortho_callout(
    ax,
    text: str,
    xy: Tuple[float, float],
    xytext: Tuple[float, float],
    color: str = OI["blue"],
    mode: str = "hv",
    fontsize: float = 9.2,
    ha: str = "center",
    va: str = "center",
    bold: bool = True,
):
    """Add a strict right-angle (--| or |-) callout arrow — ZERO diagonal hypotenuses.

    mode='hv': leaves xytext horizontally (0/180 deg), then turns vertically (90 deg) into xy.
    mode='vh': leaves xytext vertically (90 deg), then turns horizontally (0 deg) into xy.
    """
    fontsize = max(9.0, float(fontsize))
    if mode == "hv":
        ang_a = 0 if xy[0] >= xytext[0] else 180
        ang_b = 90
    elif mode == "vh":
        ang_a = 90
        ang_b = 0 if xy[0] >= xytext[0] else 180
    else:
        raise ValueError("mode must be 'hv' or 'vh'")

    return ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=color,
        ha=ha,
        va=va,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=color, lw=0.85),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=1.2,
            connectionstyle=f"angle,angleA={ang_a},angleB={ang_b},rad=3",
        ),
        zorder=10,
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_figure(
    fig,
    out_dir: Path,
    stem: str,
    overleaf_pdf: Optional[Path] = None,
    source_csvs: Optional[Sequence[Path]] = None,
    preset: str = "ieee_journal",
    dpi: int = 600,
    notes: str = "",
) -> Dict[str, str]:
    """Export Type-42 PDF, live-text SVG, 600 DPI PNG, and provenance.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = out_dir / f"{stem}.pdf"
    svg_p = out_dir / f"{stem}.svg"
    png_p = out_dir / f"{stem}.png"

    fig.savefig(pdf_p, format="pdf")
    fig.savefig(svg_p, format="svg")
    fig.savefig(png_p, format="png", dpi=dpi)
    plt.close(fig)

    if overleaf_pdf is not None:
        overleaf_pdf = Path(overleaf_pdf)
        overleaf_pdf.parent.mkdir(parents=True, exist_ok=True)
        overleaf_pdf.write_bytes(pdf_p.read_bytes())

    prov = {
        "stem": stem,
        "preset": preset,
        "style_version": "V2_LaTeX_Serif_Ortho",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dpi_png": dpi,
        "outputs": {
            "pdf": {"file": pdf_p.name, "sha256": sha256_file(pdf_p)},
            "svg": {"file": svg_p.name, "sha256": sha256_file(svg_p)},
            "png": {"file": png_p.name, "sha256": sha256_file(png_p)},
        },
        "source_csvs": [
            {"path": str(Path(c).name), "sha256": sha256_file(Path(c))}
            for c in (source_csvs or [])
            if Path(c).exists()
        ],
        "notes": notes,
    }
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    return {"pdf": str(pdf_p), "svg": str(svg_p), "png": str(png_p)}
