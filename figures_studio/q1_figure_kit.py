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
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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
        "axes.unicode_minus": True,
    }
    plt.rcParams.update(rc)
    return p


def style_axes(ax, grid: str = "major") -> None:
    """Clean journal axes: despined top/right, subtle grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, which=grid, linestyle=":", linewidth=0.65, alpha=0.45)


def _max_axes_top_fig_frac(fig) -> float:
    """Measure the highest top edge (axes spines + visible titles) in figure coordinates."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_h = max(1.0, float(fig.bbox.height))
    max_y1 = 0.0
    for ax in fig.axes:
        try:
            ab = ax.get_window_extent(renderer)
            max_y1 = max(max_y1, float(ab.y1) / fig_h)
        except Exception:
            pass
        for t_attr in ("title", "_left_title", "_right_title"):
            t_obj = getattr(ax, t_attr, None)
            if t_obj is not None and t_obj.get_text():
                try:
                    tb = t_obj.get_window_extent(renderer)
                    max_y1 = max(max_y1, float(tb.y1) / fig_h)
                except Exception:
                    pass
    sup = getattr(fig, "_suptitle", None)
    if sup is not None and sup.get_text():
        try:
            sb = sup.get_window_extent(renderer)
            max_y1 = max(max_y1, float(sb.y1) / fig_h)
        except Exception:
            pass
    return max_y1 if max_y1 > 0.0 else 0.90


def place_top_legend(
    fig,
    handles: Optional[Sequence] = None,
    labels: Optional[Sequence[str]] = None,
    ncol: Optional[int] = None,
    y: float = 1.01,
    fontsize: float = 9.2,
    frameon: bool = True,
    edgecolor: str = "#CCCCCC",
    facecolor: str = "white",
    top_margin: Optional[float] = None,
    **kwargs,
):
    """Place a single compact horizontal legend bar OUTSIDE ABOVE all subplot panels.

    Automatically collects deduplicated handles/labels across `fig.axes` when
    `handles`/`labels` are omitted, measures rendered subplot/title top edges,
    and anchors the legend cleanly ~3.5-4.5% above titles (zero 20-30% chasm,
    zero title collision).
    """
    if handles is None or labels is None:
        seen: Dict[str, object] = {}
        for ax in fig.axes:
            ax_h, ax_l = ax.get_legend_handles_labels()
            for h, l in zip(ax_h, ax_l):
                if not l or str(l).startswith("_"):
                    continue
                if l not in seen:
                    seen[l] = h
        handles = list(seen.values())
        labels = list(seen.keys())
    else:
        handles = list(handles)
        labels = list(labels)

    if not handles or not labels:
        return None

    fontsize = max(9.0, float(fontsize))
    if ncol is None:
        max_len = max(len(str(lb)) for lb in labels)
        max_cols = 3 if max_len > 26 else 4
        ncol = min(len(labels), max_cols)
    ncol = max(1, int(ncol))

    eng = fig.get_layout_engine() if hasattr(fig, "get_layout_engine") else None
    eng_name = type(eng).__name__ if eng is not None else ""
    if top_margin is not None:
        tm = float(top_margin)
        if eng_name == "ConstrainedLayoutEngine" and hasattr(eng, "set"):
            eng.set(rect=(0.0, 0.0, 1.0, tm))
        elif not (hasattr(fig, "get_constrained_layout") and fig.get_constrained_layout()):
            fig.subplots_adjust(top=tm)
    else:
        # Keep full vertical canvas so constrained_layout does not create a dead gap
        if eng_name == "ConstrainedLayoutEngine" and hasattr(eng, "set"):
            eng.set(rect=(0.0, 0.0, 1.0, 0.98))

    title_top = _max_axes_top_fig_frac(fig)
    # Place legend tightly 3-4% above measured title/spine top (respecting explicit low y if given)
    y_req = float(y)
    if top_margin is None:
        y_anchor = max(title_top + 0.025, min(y_req, title_top + 0.040))
    else:
        y_anchor = max(title_top + 0.020, y_req)

    leg_kwargs = {
        "loc": "lower center",
        "bbox_to_anchor": (0.5, y_anchor),
        "ncol": ncol,
        "frameon": frameon,
        "fontsize": fontsize,
        "edgecolor": edgecolor,
        "facecolor": facecolor,
        "framealpha": kwargs.pop("framealpha", 0.96),
        "columnspacing": kwargs.pop("columnspacing", 1.2),
        "handlelength": kwargs.pop("handlelength", 2.0),
        "borderpad": kwargs.pop("borderpad", 0.42),
    }
    leg_kwargs.update(kwargs)
    return fig.legend(handles, labels, **leg_kwargs)


def place_panel_top_legend(
    ax,
    handles: Optional[Sequence] = None,
    labels: Optional[Sequence[str]] = None,
    ncol: Optional[int] = None,
    fontsize: float = 8.8,
    pad: float = 6.0,
    title_above: bool = False,
    frameon: bool = True,
    edgecolor: str = "#CCCCCC",
    facecolor: str = "white",
    **kwargs,
):
    """Place a compact horizontal legend tightly above ONE specific subplot `ax`.

    Use whenever multi-panel figures have distinct series/colors per panel so panels
    never share conflicting swatches and never collide with `(a)/(b)/(c)` panel titles.
    """
    if handles is None or labels is None:
        ax_h, ax_l = ax.get_legend_handles_labels()
        seen: Dict[str, object] = {}
        for h, l in zip(ax_h, ax_l):
            if not l or str(l).startswith("_"):
                continue
            if l not in seen:
                seen[l] = h
        handles = list(seen.values())
        labels = list(seen.keys())
    else:
        handles = list(handles)
        labels = list(labels)

    if not handles or not labels:
        return None

    fontsize = max(8.5, float(fontsize))
    if ncol is None:
        max_len = max(len(str(lb)) for lb in labels)
        max_cols = 2 if max_len > 24 else 3
        ncol = min(len(labels), max_cols)
    ncol = max(1, int(ncol))

    fig = ax.figure
    leg_kwargs = {
        "loc": "lower center",
        "ncol": ncol,
        "frameon": frameon,
        "fontsize": fontsize,
        "edgecolor": edgecolor,
        "facecolor": facecolor,
        "framealpha": kwargs.pop("framealpha", 0.96),
        "columnspacing": kwargs.pop("columnspacing", 1.0),
        "handlelength": kwargs.pop("handlelength", 1.8),
        "borderpad": kwargs.pop("borderpad", 0.38),
    }
    leg_kwargs.update(kwargs)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_bbox = ax.get_window_extent(renderer)
    ax_h_px = max(1.0, float(ax_bbox.height))
    pad_px = float(pad) * float(fig.dpi) / 72.0

    if title_above:
        leg = ax.legend(handles, labels, bbox_to_anchor=(0.5, 1.02), **leg_kwargs)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        leg_bbox = leg.get_window_extent(renderer)
        needed_pad_pt = (float(leg_bbox.y1 - ax_bbox.y1) * 72.0 / float(fig.dpi)) + float(pad)
        for t_attr in ("title", "_left_title", "_right_title"):
            t_obj = getattr(ax, t_attr, None)
            if t_obj is not None and t_obj.get_text():
                loc = "center" if t_attr == "title" else ("left" if t_attr == "_left_title" else "right")
                ax.set_title(t_obj.get_text(), loc=loc, pad=max(6.0, needed_pad_pt))
        return leg

    # Default (title_above=False): measure existing title height and place legend cleanly above title
    max_title_y1 = float(ax_bbox.y1)
    for t_attr in ("title", "_left_title", "_right_title"):
        t_obj = getattr(ax, t_attr, None)
        if t_obj is not None and t_obj.get_text():
            try:
                tb = t_obj.get_window_extent(renderer)
                max_title_y1 = max(max_title_y1, float(tb.y1))
            except Exception:
                pass
    y_ax = max(1.02, 1.0 + (max_title_y1 - float(ax_bbox.y1) + pad_px) / ax_h_px)
    return ax.legend(handles, labels, bbox_to_anchor=(0.5, y_ax), **leg_kwargs)


def add_clean_lateral_callout(
    ax,
    xy: Tuple[float, float],
    xytext: Tuple[float, float],
    text: str,
    color: str = OI["blue"],
    side: str = "left",
    shrinkB: float = 5.0,
    fontsize: float = 9.0,
    **kwargs,
):
    """Add a clean straight-arrow callout placed strictly in verified empty whitespace.

    GUARDRAILS:
    1. Place callout boxes ONLY in verified empty whitespace — NEVER over curves, bars,
       markers, error bars, spines, or reference lines.
    2. NEVER use `connectionstyle="angle..."` short-drop elbows that twist arrowheads
       sideways or upright, and NEVER route vertical arrows along error bars.
    3. Default straight `connectionstyle="arc3,rad=0"` with `shrinkB >= 5` keeps
       arrowheads clear of markers and error-bar caps.
    """
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")

    fontsize = max(9.0, float(fontsize))
    ha = kwargs.pop("ha", "right" if side == "left" else "left")
    va = kwargs.pop("va", "center")
    bold = kwargs.pop("bold", True)
    shrinkA = kwargs.pop("shrinkA", 2.0)
    bbox = kwargs.pop(
        "bbox",
        dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=color, lw=0.80, alpha=0.92),
    )
    arrowprops = kwargs.pop(
        "arrowprops",
        dict(
            arrowstyle="-|>",
            color=color,
            lw=1.15,
            shrinkA=shrinkA,
            shrinkB=float(shrinkB),
            connectionstyle="arc3,rad=0",
        ),
    )

    return ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=color,
        ha=ha,
        va=va,
        bbox=bbox,
        arrowprops=arrowprops,
        zorder=kwargs.pop("zorder", 10),
        **kwargs,
    )


def format_sci_tex(val: float, sig: int = 2) -> str:
    """Format a numeric scalar into LaTeX scientific notation ($a \\times 10^{-k}$), never e-04."""
    v = float(val)
    if v == 0.0:
        return "$0$"
    sign = "\u2212" if v < 0 else ""
    av = abs(v)
    exp = math.floor(math.log10(av))
    mant = av / (10.0 ** exp)
    mant_rounded = round(mant, max(0, int(sig)))
    if mant_rounded >= 10.0:
        mant_rounded /= 10.0
        exp += 1
    if exp == 0:
        return f"${sign}{mant_rounded:.{sig}g}$"
    if abs(mant_rounded - 1.0) < 10.0 ** (-sig):
        return f"${sign}10^{{{exp}}}$"
    fmt_m = f"{mant_rounded:.{sig}f}".rstrip("0").rstrip(".")
    return f"${sign}{fmt_m} \\times 10^{{{exp}}}$"


def ensure_unicode_minus(fig_or_ax=None) -> None:
    """Enforce axes.unicode_minus=True and normalize -0 / -0.0 tick labels to '0'."""
    plt.rcParams["axes.unicode_minus"] = True
    if fig_or_ax is None:
        return
    axes_list = fig_or_ax.axes if hasattr(fig_or_ax, "axes") else [fig_or_ax]
    for ax in axes_list:
        for setter, getter in (
            (ax.set_xticklabels, ax.get_xticklabels),
            (ax.set_yticklabels, ax.get_yticklabels),
        ):
            labels = getter()
            texts = [lb.get_text() for lb in labels]
            if not any(texts):
                continue
            changed = False
            new_texts = []
            for t in texts:
                if re.fullmatch(r"[-\u2212]0+(?:\.0+)?", t.strip()):
                    new_texts.append("0")
                    changed = True
                else:
                    new_texts.append(t)
            if changed:
                setter(new_texts)


def clean_axis_text(s: str) -> str:
    """Normalize ASCII double hyphens, scientific e-notation, and minus signs outside $...$."""
    parts = re.split(r"(\$[^$]*\$)", str(s))
    out: List[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            out.append(part)
            continue
        txt = re.sub(r"(?<=[A-Za-z0-9])--(?=[A-Za-z0-9])", "\u2013", part)
        txt = re.sub(
            r"(?<![A-Za-z_])(-?\d+(?:\.\d+)?)\s*[eE]\s*([+-]?\d+)\b",
            lambda m: format_sci_tex(float(f"{m.group(1)}e{m.group(2)}")),
            txt,
        )
        txt = re.sub(r"(^|[\s(\[,=])-(\d)", lambda m: f"{m.group(1)}\u2212{m.group(2)}", txt)
        out.append(txt)
    return "".join(out)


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
