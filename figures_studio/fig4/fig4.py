from pathlib import Path
import csv
import sys
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(SHARED))

from q1_figure_kit import OI, apply_style, export_figure, style_axes


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fmt_s(v):
    return f"+{v:.4f}" if v >= 0 else f"\u2212{abs(v):.4f}"


def main():
    apply_style(preset="ieee_journal")
    seed_rows = read_csv(ROOT / "experiments" / "results" / "paired_seed_metrics.csv")
    sum_rows = read_csv(ROOT / "experiments" / "results" / "paired_seed_summary.csv")

    fig = plt.figure(figsize=(7.35, 3.85))
    gs_left = gridspec.GridSpec(2, 2, wspace=0.45, hspace=0.56,
                                left=0.075, right=0.46, top=0.88, bottom=0.19)
    gs_right = gridspec.GridSpec(1, 1, left=0.59, right=0.985, top=0.88, bottom=0.19)

    seeds = [r["seed"] for r in seed_rows]
    x = list(range(len(seeds)))
    panels = [
        (0, 0, "macro_f1_diff", "(a) Macro-F1 Margin"),
        (0, 1, "transition_f1_diff", "(b) Transition-F1 Margin"),
        (1, 0, "weighted_f1_diff", "(c) Weighted-F1 Margin"),
        (1, 1, "accuracy_diff", "(d) Accuracy Margin"),
    ]
    for r_idx, c_idx, key, title in panels:
        ax = fig.add_subplot(gs_left[r_idx, c_idx])
        vals = [float(r[key]) for r in seed_rows]
        cols = [OI["blue"] if v >= 0 else OI["vermilion"] for v in vals]
        ax.axhline(0.0, color=OI["slate"], linestyle="--", linewidth=0.95, zorder=2)
        ax.bar(x, vals, width=0.62, color=cols, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(seeds, fontsize=8.6, rotation=45)
        ax.tick_params(axis="y", labelsize=8.6)
        ax.set_title(title, fontsize=9.1, fontweight="bold", pad=5)
        if c_idx == 0:
            ax.set_ylabel("Bil. \u2212 Add.", fontsize=8.8)
        style_axes(ax, grid="major")

    fig.text(0.268, 0.025, "Training seed", ha="center", va="bottom", fontsize=9.2)

    # Right full-height panel (e): Descriptive 95% Student-t intervals
    ax_e = fig.add_subplot(gs_right[0, 0])
    sum_rev = list(reversed(sum_rows))
    ax_e.axvline(0.0, color=OI["slate"], linestyle="--", linewidth=1.1, zorder=2)
    for i, r in enumerate(sum_rev):
        d = float(r["mean_diff"])
        lo = float(r["ci_low"])
        hi = float(r["ci_high"])
        col = OI["blue"] if lo > 0 else OI["vermilion"]
        ax_e.errorbar(
            d, i,
            xerr=[[d - lo], [hi - d]],
            fmt="o" if lo > 0 else "D", color=col, ecolor=col,
            elinewidth=1.5, capsize=3.5, markersize=5.8, zorder=4
        )
        ax_e.text(
            max(hi, 0.0) + 0.005, i, f"{fmt_s(d)} [{fmt_s(lo)}, {fmt_s(hi)}] ({r['positive_seeds']})",
            ha="left", va="center", fontsize=8.5, color=col, fontweight="bold"
        )

    ax_e.set_yticks(range(len(sum_rev)))
    ax_e.set_yticklabels([r["metric"] for r in sum_rev], fontsize=8.8)
    ax_e.set_xlim(-0.045, 0.258)
    ax_e.set_ylim(-0.55, 3.55)
    ax_e.set_xlabel("Mean paired margin & 95% Student-$t$ CI", fontsize=9.0)
    ax_e.set_title("(e) Summary 95% Seed Intervals", fontsize=9.4, fontweight="bold", pad=7)
    style_axes(ax_e, grid="major")

    out_dir = Path(__file__).resolve().parent
    export_figure(
        fig,
        out_dir=out_dir,
        stem="fig4",
        overleaf_pdf=ROOT / "overleaf_package" / "fig4.pdf",
        source_csvs=[
            "experiments/results/paired_seed_metrics.csv",
            "experiments/results/paired_seed_summary.csv",
        ],
        dpi=600,
    )


if __name__ == "__main__":
    main()
