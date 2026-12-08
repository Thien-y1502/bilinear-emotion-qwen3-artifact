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
    rows = read_csv(ROOT / "experiments" / "results" / "paired_seed_summary.csv")
    by_m = {r["metric"]: r for r in rows}

    macro_add = float(by_m["Macro-F1"]["additive_mean"])
    macro_bil = float(by_m["Macro-F1"]["bilinear_mean"])
    w_add = float(by_m["Weighted-F1"]["additive_mean"])
    w_bil = float(by_m["Weighted-F1"]["bilinear_mean"])

    fig, ax = plt.subplots(figsize=(3.55, 2.75))
    fig.subplots_adjust(left=0.21, right=0.96, top=0.86, bottom=0.20)

    ax.plot([macro_add, macro_bil], [w_add, w_add], linestyle="--", color=OI["slate"], linewidth=1.1, zorder=2)
    ax.plot([macro_bil, macro_bil], [w_add, w_bil], linestyle="--", color=OI["slate"], linewidth=1.1, zorder=2)

    ax.scatter([macro_add], [w_add], color=OI["vermilion"], marker="s", s=72, zorder=5, edgecolors="white", linewidths=0.8, label="Additive")
    ax.scatter([macro_bil], [w_bil], color=OI["blue"], marker="o", s=76, zorder=5, edgecolors="white", linewidths=0.8, label="Bilinear")

    ax.text(macro_add - 0.001, w_add + 0.003, f"Additive\n({macro_add:.4f}, {w_add:.4f})",
            ha="right", va="bottom", fontsize=8.6, color=OI["vermilion"], fontweight="bold")
    ax.text(macro_bil + 0.001, w_bil - 0.003, f"Bilinear\n({macro_bil:.4f}, {w_bil:.4f})",
            ha="left", va="top", fontsize=8.6, color=OI["blue"], fontweight="bold")

    ortho_callout(
        ax,
        text="Trade-off shift:\n+0.0263 Macro-F1,\n-0.0042 Weighted-F1",
        xy=(macro_bil, w_bil),
        xytext=(0.326, 0.8165),
        color=OI["blue"],
        mode="hv",
        fontsize=8.6,
    )

    ax.set_xlim(0.300, 0.382)
    ax.set_ylim(0.808, 0.848)
    ax.set_xlabel("Mean macro-F1 (8 paired seeds)", fontsize=9.0)
    ax.set_ylabel("Mean weighted-F1 (8 paired seeds)", fontsize=9.0)
    ax.set_title("Operating-Point Metric Trade-Off", fontsize=9.6, fontweight="bold", pad=8)
    ax.legend(loc="upper right", frameon=True, fontsize=8.6)
    style_axes(ax, grid="major")

    out_dir = Path(__file__).resolve().parent
    export_figure(
        fig,
        out_dir=out_dir,
        stem="fig7",
        overleaf_pdf=ROOT / "overleaf_package" / "fig7.pdf",
        source_csvs=["experiments/results/paired_seed_summary.csv"],
        dpi=600,
    )


if __name__ == "__main__":
    main()
