from pathlib import Path
import csv
import sys
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(SHARED))

from q1_figure_kit import OI, apply_style, export_figure, ortho_callout, style_axes


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    apply_style(preset="ieee_journal")
    hist_rows = read_csv(ROOT / "experiments" / "results" / "historical_branches.csv")
    head_rows = read_csv(ROOT / "experiments" / "results" / "headonly_screen.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.15, 2.85), gridspec_kw={"width_ratios": [1.0, 1.0, 1.38]})
    fig.subplots_adjust(left=0.08, right=0.985, top=0.84, bottom=0.22, wspace=0.36)

    sx = list(range(len(hist_rows)))
    slabels = ["Source\nonly", "Mixed\nlabels", "+SCL/\nGRL", "+Norm.\ncore"]

    # Panel (a): Historical Macro-F1
    ax1.axhline(0.0, color=OI["slate"], linestyle="--", linewidth=1.0, zorder=2)
    ax1.plot(sx, [float(r["macro_diff_s17"]) for r in hist_rows], marker="o", color=OI["blue"], linewidth=1.6, markersize=5.2, label="Seed 17")
    ax1.plot(sx, [float(r["macro_diff_s71"]) for r in hist_rows], marker="s", color=OI["vermilion"], linewidth=1.6, markersize=5.2, label="Seed 71")
    ax1.set_xticks(sx)
    ax1.set_xticklabels(slabels, fontsize=8.6)
    ax1.set_ylim(-0.072, 0.048)
    ax1.set_ylabel("Bilinear - additive", fontsize=8.8)
    ax1.set_title("(a) Macro-F1 Trajectory", fontsize=9.3, fontweight="bold", pad=6)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.6)
    style_axes(ax1, grid="major")

    # Panel (b): Historical Weighted-F1
    ax2.axhline(0.0, color=OI["slate"], linestyle="--", linewidth=1.0, zorder=2)
    ax2.plot(sx, [float(r["weighted_diff_s17"]) for r in hist_rows], marker="o", color=OI["blue"], linewidth=1.6, markersize=5.2, label="Seed 17")
    ax2.plot(sx, [float(r["weighted_diff_s71"]) for r in hist_rows], marker="s", color=OI["vermilion"], linewidth=1.6, markersize=5.2, label="Seed 71")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(slabels, fontsize=8.6)
    ax2.set_ylim(-0.042, 0.030)
    ax2.set_title("(b) Weighted-F1 Trajectory", fontsize=9.3, fontweight="bold", pad=6)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.6)
    style_axes(ax2, grid="major")

    # Panel (c): 10-seed negative/mixed head-only screen
    hx = list(range(len(head_rows)))
    hseeds = [r["seed"] for r in head_rows]
    ax3.axhline(0.0, color=OI["slate"], linestyle="--", linewidth=1.0, zorder=2)
    ax3.plot(hx, [float(r["macro_f1_diff"]) for r in head_rows], marker="o", color=OI["blue"], linewidth=1.5, markersize=4.8, label="Macro-F1")
    ax3.plot(hx, [float(r["shift_f1_diff"]) for r in head_rows], marker="s", color=OI["vermilion"], linewidth=1.5, markersize=4.8, label="Shift-F1")

    ortho_callout(
        ax3,
        text="Null/mixed screen:\nMacro +0.0009, Shift -0.0043",
        xy=(8, -0.0279),
        xytext=(3.2, -0.0395),
        color=OI["vermilion"],
        mode="hv",
        fontsize=8.6,
    )

    ax3.set_xticks(hx)
    ax3.set_xticklabels(hseeds, fontsize=8.6, rotation=45)
    ax3.set_ylim(-0.049, 0.031)
    ax3.set_xlabel("Screen seed", fontsize=8.8)
    ax3.set_title("(c) 10-Seed Head-Only Screen", fontsize=9.3, fontweight="bold", pad=6)
    ax3.legend(loc="upper left", frameon=True, fontsize=8.6)
    style_axes(ax3, grid="major")

    out_dir = Path(__file__).resolve().parent
    export_figure(
        fig,
        out_dir=out_dir,
        stem="fig6",
        overleaf_pdf=ROOT / "overleaf_package" / "fig6.pdf",
        source_csvs=[
            "experiments/results/historical_branches.csv",
            "experiments/results/headonly_screen.csv",
        ],
        dpi=600,
    )


if __name__ == "__main__":
    main()
