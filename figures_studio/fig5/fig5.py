from pathlib import Path
import csv
import sys
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(SHARED))

from matplotlib.lines import Line2D
from q1_figure_kit import OI, apply_style, export_figure, place_top_legend, style_axes


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    apply_style(preset="ieee_journal")
    abs_rows = read_csv(ROOT / "experiments" / "results" / "absolute_seed_scores.csv")
    diff_rows = read_csv(ROOT / "experiments" / "results" / "paired_seed_metrics.csv")

    fig = plt.figure(figsize=(7.25, 4.65))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.15], hspace=0.52, wspace=0.25,
                           left=0.13, right=0.96, top=0.84, bottom=0.10)

    seeds = [r["seed"] for r in abs_rows]
    x = list(range(len(seeds)))

    # Panel (a): Absolute Macro-F1
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(x, [float(r["macro_f1_add"]) for r in abs_rows], marker="s", color=OI["vermilion"],
             linestyle=":", linewidth=1.1, markersize=5.8, label="Additive")
    ax1.plot(x, [float(r["macro_f1_bil"]) for r in abs_rows], marker="o", color=OI["blue"],
             linestyle=":", linewidth=1.1, markersize=5.8, label="Bilinear")
    ax1.set_xticks(x)
    ax1.set_xticklabels(seeds, fontsize=8.6)
    ax1.set_xlabel("Training seed", fontsize=8.8)
    ax1.set_ylabel("Held-out score", fontsize=9.0)
    ax1.set_title("(a) Absolute Macro-F1 (Target Slice)", fontsize=9.5, fontweight="bold", pad=6)
    style_axes(ax1, grid="major")

    # Panel (b): Absolute Transition-F1
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(x, [float(r["transition_f1_add"]) for r in abs_rows], marker="s", color=OI["vermilion"],
             linestyle=":", linewidth=1.1, markersize=5.8, label="Additive")
    ax2.plot(x, [float(r["transition_f1_bil"]) for r in abs_rows], marker="o", color=OI["blue"],
             linestyle=":", linewidth=1.1, markersize=5.8, label="Bilinear")
    ax2.set_xticks(x)
    ax2.set_xticklabels(seeds, fontsize=8.6)
    ax2.set_xlabel("Training seed", fontsize=8.8)
    ax2.set_ylabel("Held-out score", fontsize=9.0)
    ax2.set_title("(b) Absolute Transition-F1 (Target Slice)", fontsize=9.5, fontweight="bold", pad=6)
    style_axes(ax2, grid="major")

    handles = [
        Line2D([0], [0], color=OI["vermilion"], marker="s", linestyle=":", linewidth=1.1, markersize=5.8, label="Additive (8-seed archived)"),
        Line2D([0], [0], color=OI["blue"], marker="o", linestyle=":", linewidth=1.1, markersize=5.8, label="Bilinear (8-seed archived)"),
    ]
    place_top_legend(fig, handles=handles, labels=[h.get_label() for h in handles], ncol=2, y=1.01, fontsize=9.0)

    # Panel (c): 4x8 Heatmap
    ax3 = fig.add_subplot(gs[1, :])
    keys = ["macro_f1_diff", "transition_f1_diff", "weighted_f1_diff", "accuracy_diff"]
    labels = ["Macro-F1", "Transition-F1", "Weighted-F1", "Accuracy"]
    mat = np.array([[float(r[k]) for r in diff_rows] for k in keys])

    im = ax3.imshow(mat, cmap="RdBu", aspect="auto", vmin=-0.105, vmax=0.105)
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"Seed {s}" for s in seeds], fontsize=8.8)
    ax3.set_yticks(range(len(labels)))
    ax3.set_yticklabels(labels, fontsize=8.8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt_col = "white" if abs(v) > 0.052 else "#111111"
            lbl = f"+{v:.4f}" if v >= 0 else f"\u2212{abs(v):.4f}"
            ax3.text(j, i, lbl, ha="center", va="center", color=txt_col, fontsize=8.6)

    cbar = fig.colorbar(im, ax=ax3, fraction=0.025, pad=0.02)
    cbar.ax.tick_params(labelsize=8.6)
    cbar.set_label("Bil. \u2212 Add.", fontsize=8.8)
    ax3.set_title("(c) Per-Seed Paired Difference Matrix (Bilinear Minus Additive)", fontsize=9.5, fontweight="bold", pad=6)

    out_dir = Path(__file__).resolve().parent
    export_figure(
        fig,
        out_dir=out_dir,
        stem="fig5",
        overleaf_pdf=ROOT / "overleaf_package" / "fig5.pdf",
        source_csvs=[
            "experiments/results/absolute_seed_scores.csv",
            "experiments/results/paired_seed_metrics.csv",
        ],
        dpi=600,
    )


if __name__ == "__main__":
    main()
