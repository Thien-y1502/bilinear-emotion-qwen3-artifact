from pathlib import Path
import csv
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(SHARED))

from q1_figure_kit import (
    OI,
    add_clean_lateral_callout,
    apply_style,
    export_figure,
    place_panel_top_legend,
    style_axes,
)


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    apply_style(preset="ieee_journal")
    abs_rows = read_csv(ROOT / "experiments" / "results" / "absolute_seed_scores.csv")
    gpu_sum = read_csv(ROOT / "experiments" / "results" / "j50_gpu_factorial_summary.csv")
    gpu_runs = read_csv(ROOT / "experiments" / "results" / "j50_gpu_factorial_runs.csv")

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.55, 3.45), gridspec_kw={"wspace": 0.28})
    fig.subplots_adjust(left=0.085, right=0.985, top=0.77, bottom=0.17)

    # Panel (a): 8-seed paired Macro-F1 vs Transition-F1 with all 8 seed connectors + mean SD crossbars
    ma_vals, ta_vals, mb_vals, tb_vals = [], [], [], []
    for r in abs_rows:
        ma, ta = float(r["macro_f1_add"]), float(r["transition_f1_add"])
        mb, tb = float(r["macro_f1_bil"]), float(r["transition_f1_bil"])
        ma_vals.append(ma)
        ta_vals.append(ta)
        mb_vals.append(mb)
        tb_vals.append(tb)
        ax_a.plot([ma, mb], [ta, tb], color="#CBD5E1", linewidth=1.0, zorder=1)
        ax_a.scatter([ma], [ta], color=OI["vermilion"], marker="s", s=26, alpha=0.55, zorder=3)
        ax_a.scatter([mb], [tb], color=OI["blue"], marker="o", s=26, alpha=0.55, zorder=3)

    macro_add = float(np.mean(ma_vals))
    tr_add = float(np.mean(ta_vals))
    macro_bil = float(np.mean(mb_vals))
    tr_bil = float(np.mean(tb_vals))

    ax_a.errorbar(
        [macro_add], [tr_add],
        xerr=[np.std(ma_vals, ddof=1)], yerr=[np.std(ta_vals, ddof=1)],
        fmt="s", color=OI["vermilion"], ecolor=OI["vermilion"],
        elinewidth=1.5, capsize=3.5, markersize=7.2,
        markeredgecolor="white", markeredgewidth=0.9, zorder=5,
    )
    ax_a.errorbar(
        [macro_bil], [tr_bil],
        xerr=[np.std(mb_vals, ddof=1)], yerr=[np.std(tb_vals, ddof=1)],
        fmt="o", color=OI["blue"], ecolor=OI["blue"],
        elinewidth=1.5, capsize=3.5, markersize=7.6,
        markeredgecolor="white", markeredgewidth=0.9, zorder=6,
    )

    add_clean_lateral_callout(
        ax_a,
        text="8-seed mean gain:\n+0.0263 Macro-F1,\n+0.0407 Transition-F1",
        xy=(macro_bil, tr_bil),
        xytext=(0.283, 0.212),
        color=OI["blue"],
        side="right",
        shrinkB=5.5,
        fontsize=8.5,
    )

    ax_a.set_xlim(0.280, 0.395)
    ax_a.set_ylim(-0.005, 0.255)
    ax_a.set_xlabel("Macro-F1 (1,000-turn DD prefix)", fontsize=9.0)
    ax_a.set_ylabel("Transition-F1 (1,000-turn DD prefix)", fontsize=9.0)
    ax_a.set_title("(a) Archived 8-Seed Prefix Paired Shifts", fontsize=9.6, fontweight="bold", pad=6)
    style_axes(ax_a, grid="major")
    handles_a = [
        Line2D([0], [0], color=OI["vermilion"], marker="s", linewidth=1.4, markersize=6.5, label="Additive-128 (mean $\\pm$ SD)"),
        Line2D([0], [0], color=OI["blue"], marker="o", linewidth=1.4, markersize=6.5, label="Bilinear-Full (mean $\\pm$ SD)"),
    ]
    place_panel_top_legend(ax_a, handles=handles_a, labels=[h.get_label() for h in handles_a], ncol=1, title_above=True, fontsize=8.5)

    # Panel (b): 4-Arm GPU Factorial on Blind DailyDialog (6,740 turns, 876 dialogues)
    blind_sum = {r["kind"]: r for r in gpu_sum if r["split"] == "dd_blind_after_1000"}
    arm_cfg = [
        ("additive_128", "Additive-128", OI["slate"], "D"),
        ("concat_288_nomult", "Concat-288 (No-Mult)", OI["green"], "s"),
        ("bilinear_nogate", "Bilinear-NoGate", OI["blue"], "o"),
        ("bilinear_full", "Bilinear-Full (Gated)", OI["vermilion"], "^"),
    ]
    for kind, lbl, col, mkr in arm_cfg:
        pts = [r for r in gpu_runs if r["split"] == "dd_blind_after_1000" and r["kind"] == kind]
        for pr in pts:
            ax_b.scatter(
                [float(pr["macro_f1"])], [float(pr["shift_f1"])],
                color=col, marker=mkr, s=28, alpha=0.45, zorder=3,
            )
        sr = blind_sum[kind]
        mf, ms = float(sr["macro_f1_mean"]), float(sr["macro_f1_sd"])
        sf, ss = float(sr["shift_f1_mean"]), float(sr["shift_f1_sd"])
        ax_b.errorbar(
            [mf], [sf], xerr=[ms], yerr=[ss],
            fmt=mkr, color=col, ecolor=col, elinewidth=1.4, capsize=3.2,
            markersize=7.0, markeredgecolor="white", markeredgewidth=0.9,
            zorder=5, label=lbl,
        )

    s83_full = [r for r in gpu_runs if r["split"] == "dd_blind_after_1000" and r["kind"] == "bilinear_full" and r["seed"] == "83"][0]
    add_clean_lateral_callout(
        ax_b,
        text="Seed 83 gate collapse\n(Macro 0.2993,\nShift 0.0052)",
        xy=(float(s83_full["macro_f1"]), float(s83_full["shift_f1"])),
        xytext=(0.289, 0.205),
        color=OI["vermilion"],
        side="right",
        shrinkB=6.0,
        fontsize=8.5,
    )

    ax_b.set_xlim(0.285, 0.432)
    ax_b.set_ylim(-0.015, 0.255)
    ax_b.set_xlabel("Blind Macro-F1 (6,740 turns)", fontsize=9.0)
    ax_b.set_ylabel("Blind Shift-F1 (6,740 turns)", fontsize=9.0)
    ax_b.set_title("(b) 4-Arm Blind DailyDialog Factorial", fontsize=9.6, fontweight="bold", pad=6)
    style_axes(ax_b, grid="major")
    handles_b = [
        Line2D([0], [0], color=col, marker=mkr, linewidth=1.4, markersize=6.0, label=lbl)
        for _, lbl, col, mkr in arm_cfg
    ]
    place_panel_top_legend(ax_b, handles=handles_b, labels=[h.get_label() for h in handles_b], ncol=2, title_above=True, fontsize=8.5)

    out_dir = Path(__file__).resolve().parent
    export_figure(
        fig,
        out_dir=out_dir,
        stem="fig7",
        overleaf_pdf=ROOT / "overleaf_package" / "fig7.pdf",
        source_csvs=[
            "experiments/results/absolute_seed_scores.csv",
            "experiments/results/j50_gpu_factorial_summary.csv",
            "experiments/results/j50_gpu_factorial_runs.csv",
        ],
        dpi=600,
    )


if __name__ == "__main__":
    main()
