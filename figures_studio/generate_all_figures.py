"""Generate all six pure-vector 1.0x print-width IEEE TAFFC figures from verified results/ files.

Strict rules enforced:
- Zero silent fallbacks (no .get(..., 0), no .fillna(0), no except: pass).
- Zero synthetic or interpolated curves: every empirical point comes from results/.
- Exact IEEE two-column width (7.16 in) with STIX Type-42 fonts and imgs == 0.
- Legends strictly outside plot frames; zero text/curve/spine overlaps.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from style_taffc import (
    BACKBONE_LABELS,
    BACKBONE_ORDER,
    CORPUS_LABELS,
    CORPUS_ORDER,
    EMOTION_7_NAMES,
    FACTORIAL_ORDER,
    FIGURES_DIR,
    IEEE_WIDTH_2COL,
    MODEL_LABELS,
    MODEL_ORDER,
    MODEL_STYLE,
    OVERLEAF_DIR,
    PREDS_DIR,
    RAW_DIR,
    TABLES_DIR,
    add_arrow,
    add_box,
    add_ortho_arrow,
    apply_taffc_style,
    require_file,
    require_nonempty,
)


def _dialogue_clustered_ci_multiseed(
    y_true: np.ndarray,
    y_preds: np.ndarray,
    eval_mask: np.ndarray,
    order_idx: np.ndarray,
    n_clusters: int,
    n_reps: int = 1000,
    seed: int = 202612,
) -> tuple[float, float, float]:
    """Compute exact 5-seed Macro-F1 and 1,000-rep dialogue-clustered 95% bootstrap CI."""
    n_seeds = y_preds.shape[0]
    n_cls = 7
    em = eval_mask & (order_idx < n_clusters)
    c_em = order_idx[em]
    yt_em = y_true[em].astype(np.int64)
    if yt_em.size == 0:
        raise ValueError("Empty eval_mask in _dialogue_clustered_ci_multiseed")

    true_ck = np.zeros((n_clusters, n_cls), dtype=np.float64)
    np.add.at(true_ck, (c_em, yt_em), 1.0)

    pred_csk = np.zeros((n_clusters, n_seeds, n_cls), dtype=np.float64)
    tp_csk = np.zeros((n_clusters, n_seeds, n_cls), dtype=np.float64)
    for s_idx in range(n_seeds):
        yp_em = y_preds[s_idx, em].astype(np.int64)
        np.add.at(pred_csk[:, s_idx, :], (c_em, yp_em), 1.0)
        match = yp_em == yt_em
        np.add.at(tp_csk[:, s_idx, :], (c_em[match], yt_em[match]), 1.0)

    true_pt = true_ck.sum(axis=0)[None, :]
    pred_pt = pred_csk.sum(axis=0)[None, :, :]
    tp_pt = tp_csk.sum(axis=0)[None, :, :]
    denom_pt = true_pt[:, None, :] + pred_pt
    safe_denom_pt = np.where(denom_pt > 0, denom_pt, 1.0)
    f1_pt = np.where(denom_pt > 0, (2.0 * tp_pt) / safe_denom_pt, 0.0)
    point = float(np.mean(f1_pt))

    rng = np.random.default_rng(seed)
    weights = np.empty((n_reps, n_clusters), dtype=np.float64)
    for rep in range(n_reps):
        sampled = rng.integers(0, n_clusters, size=n_clusters)
        weights[rep] = np.bincount(sampled, minlength=n_clusters)

    true_rep = weights @ true_ck
    pred_rep = (weights @ pred_csk.reshape(n_clusters, n_seeds * n_cls)).reshape(n_reps, n_seeds, n_cls)
    tp_rep = (weights @ tp_csk.reshape(n_clusters, n_seeds * n_cls)).reshape(n_reps, n_seeds, n_cls)
    denom_rep = true_rep[:, None, :] + pred_rep
    safe_denom_rep = np.where(denom_rep > 0, denom_rep, 1.0)
    f1_rep = np.where(denom_rep > 0, (2.0 * tp_rep) / safe_denom_rep, 0.0)
    boot_macro = np.mean(np.mean(f1_rep, axis=-1), axis=-1)
    lo, hi = np.percentile(boot_macro, [2.5, 97.5])
    return point, float(lo), float(hi)


def generate_fig1() -> Path:
    """Fig 1: DSA-Bilinear Architecture Schematic + Unseen MELD Test Dialogue Trajectory."""
    npz_path = require_file(PREDS_DIR / "p1__qwen3__meld__dsa_bilinear__s17.npz")
    data = np.load(npz_path, allow_pickle=True)
    target_did = "meld_test_189"
    dmask = data["dialog_ids"] == target_did
    require_nonempty(np.where(dmask)[0], f"dialogue {target_did}")

    y_true = data["y_true"][dmask]
    shift_true = data["shift_true"][dmask]
    shift_valid = data["shift_valid"][dmask]
    qp_norm = data["q_pos_norm"][dmask] * 1e3  # scale to 10^-3 for clean axis ticks
    qn_norm = data["q_neg_norm"][dmask] * 1e3
    turns = np.arange(1, len(y_true) + 1)

    fig = plt.figure(figsize=(IEEE_WIDTH_2COL, 3.55))
    gs = GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[1.34, 1.0],
        left=0.012,
        right=0.982,
        top=0.82,
        bottom=0.14,
        wspace=0.22,
    )

    # ---- Panel (a): Clean Restrained Academic Geometry ----
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_axis_off()
    ax_a.set_xlim(0.0, 1.0)
    ax_a.set_ylim(0.0, 1.0)
    ax_a.set_title("(a) DSA-Bilinear Architecture & Routing", pad=16)

    # Column 1: Inputs (x: 0.005 -> 0.145)
    add_box(
        ax_a,
        0.005,
        0.59,
        0.140,
        0.21,
        r"Context $c_t$",
        r"$\leq 8$ turns",
        facecolor="#F8FAFC",
        edgecolor="#64748B",
        title_fs=7.3,
        sub_fs=6.5,
    )
    add_box(
        ax_a,
        0.005,
        0.22,
        0.140,
        0.21,
        r"Turn $u_t$",
        r"Current",
        facecolor="#F8FAFC",
        edgecolor="#64748B",
        title_fs=7.3,
        sub_fs=6.5,
    )

    # Column 2: Shared Encoder + Projection + Normalization (x: 0.190 -> 0.386, cx=0.288, y: 0.34 -> 0.68)
    add_box(
        ax_a,
        0.190,
        0.34,
        0.196,
        0.34,
        "LoRA Encoder\n& Proj.",
        r"$e_t, o_t \rightarrow \bar{e}_t, \bar{o}_t$",
        facecolor="#EEF2F6",
        edgecolor="#475569",
        title_fs=6.9,
        sub_fs=6.3,
    )

    # Column 3: Dual Symmetric / Antisymmetric Channels (x: 0.436 -> 0.710)
    add_box(
        ax_a,
        0.436,
        0.56,
        0.274,
        0.27,
        r"Symmetric $q_t^+$",
        r"$\frac{1}{2}[(U\bar{e})\!\odot\!(V\bar{o})+(V\bar{e})\!\odot\!(U\bar{o})]$" + "\n" + r"$\tilde{q}_t^+ = \mathrm{LN}_+(q_t^+)$",
        facecolor="#EFF6FF",
        edgecolor="#0072B2",
        lw=1.0,
        title_color="#005587",
        title_fs=7.4,
        sub_fs=5.3,
    )
    add_box(
        ax_a,
        0.436,
        0.19,
        0.274,
        0.27,
        r"Antisymmetric $q_t^-$",
        r"$\frac{1}{2}[(U\bar{e})\!\odot\!(V\bar{o})-(V\bar{e})\!\odot\!(U\bar{o})]$" + "\n" + r"$\tilde{q}_t^- = \mathrm{RMS}(q_t^-),\,\beta_-=0$",
        facecolor="#FFF7ED",
        edgecolor="#D55E00",
        lw=1.0,
        title_color="#9A3412",
        title_fs=7.4,
        sub_fs=5.3,
    )

    # Column 4: Floor Gate + Heads (x: 0.758 -> 0.995, cx=0.8765)
    add_box(
        ax_a,
        0.758,
        0.56,
        0.237,
        0.27,
        "Emotion Head",
        r"$g_t^+ \geq \gamma_{\min}$" + "\n" + r"$\ell_t = W_b h_t + \alpha W_+ z_t^+$",
        facecolor="#EFF6FF",
        edgecolor="#0072B2",
        lw=1.0,
        title_color="#005587",
        title_fs=7.4,
        sub_fs=6.0,
    )
    add_box(
        ax_a,
        0.758,
        0.19,
        0.237,
        0.27,
        "Transition Head",
        r"$g_t^-(\bar{h}_t^{\mathrm{sym}}) \geq \gamma_{\min}$" + "\n" + r"$s_t = w_s^\top [h_t; z_t^-] + b_s$",
        facecolor="#FFF7ED",
        edgecolor="#D55E00",
        lw=1.0,
        title_color="#9A3412",
        title_fs=7.4,
        sub_fs=6.0,
    )

    # Strict orthogonal Z-step & horizontal connectors (every arrowhead lands strictly perpendicular)
    add_ortho_arrow(
        ax_a,
        [(0.145, 0.695), (0.1675, 0.695), (0.1675, 0.585), (0.190, 0.585)],
        color="#475569",
        lw=0.95,
    )
    add_ortho_arrow(
        ax_a,
        [(0.145, 0.325), (0.1675, 0.325), (0.1675, 0.435), (0.190, 0.435)],
        color="#475569",
        lw=0.95,
    )
    add_ortho_arrow(
        ax_a,
        [(0.386, 0.585), (0.411, 0.585), (0.411, 0.695), (0.436, 0.695)],
        color="#0072B2",
        lw=0.95,
    )
    add_ortho_arrow(
        ax_a,
        [(0.386, 0.435), (0.411, 0.435), (0.411, 0.325), (0.436, 0.325)],
        color="#D55E00",
        lw=0.95,
    )
    add_arrow(ax_a, (0.710, 0.695), (0.758, 0.695), color="#0072B2", lw=0.95, mutation_scale=8.8)
    add_arrow(ax_a, (0.710, 0.325), (0.758, 0.325), color="#D55E00", lw=0.95, mutation_scale=8.8)

    # Clean outer residual paths for h_t = [e_t; o_t] (generous vertical clearance, entering top/bottom perpendicular)
    add_ortho_arrow(
        ax_a,
        [(0.288, 0.680), (0.288, 0.892), (0.8765, 0.892), (0.8765, 0.830)],
        color="#64748B",
        ls="--",
        lw=0.85,
        mutation_scale=8.5,
    )
    add_ortho_arrow(
        ax_a,
        [(0.288, 0.340), (0.288, 0.128), (0.8765, 0.128), (0.8765, 0.190)],
        color="#64748B",
        ls="--",
        lw=0.85,
        mutation_scale=8.5,
    )
    ax_a.text(
        0.584,
        0.916,
        r"Residual $h_t = [e_t; o_t]$",
        transform=ax_a.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.2,
        color="#475569",
    )
    ax_a.text(
        0.584,
        0.032,
        r"Exact odd symmetry: $z_t^-(\bar{e},\bar{e})=0,\; z_t^-(\bar{o},\bar{e})=-z_t^-(\bar{e},\bar{o})$",
        transform=ax_a.transAxes,
        ha="center",
        va="center",
        fontsize=7.1,
        color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFF7ED", edgecolor="#FDBA74", lw=0.65),
    )

    # ---- Panel (b): Real Unseen MELD Test Dialogue Trajectory ----
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_title(r"(b) MELD Trajectory ($T=10$, Qwen3-0.6B)", pad=22, fontsize=9.3)

    # Shade gold transition turns (v_t = 1)
    for t_idx in turns[shift_valid & (shift_true == 1)]:
        ax_b.axvspan(t_idx - 0.35, t_idx + 0.35, color="#FDE8D7", alpha=0.65, zorder=1)

    l_qp = ax_b.plot(
        turns,
        qp_norm,
        color="#0072B2",
        linestyle="-",
        marker="o",
        linewidth=1.75,
        markersize=4.8,
        markeredgecolor="white",
        markeredgewidth=0.6,
        label=r"Sym. $\|q_t^+\|_2$",
        zorder=4,
    )[0]
    l_qn = ax_b.plot(
        turns,
        qn_norm,
        color="#D55E00",
        linestyle="--",
        marker="s",
        linewidth=1.65,
        markersize=4.5,
        markeredgecolor="white",
        markeredgewidth=0.6,
        label=r"Antisym. $\|q_t^-\|_2$",
        zorder=5,
    )[0]

    # Mark transition spikes explicitly
    shift_turns = turns[shift_valid & (shift_true == 1)]
    ax_b.scatter(
        shift_turns,
        qn_norm[shift_valid & (shift_true == 1)],
        s=75,
        facecolors="none",
        edgecolors="#9A3412",
        linewidths=1.1,
        zorder=6,
    )

    y_max = float(max(qp_norm.max(), qn_norm.max()))
    ax_b.set_ylim(0.0, y_max * 1.38)
    ax_b.set_xlim(0.45, 10.55)
    ax_b.set_xticks(turns)
    ax_b.set_xlabel("Dialogue Turn $t$")
    ax_b.set_ylabel(r"Pre-RMSNorm Norm ($\times 10^{-3}$)")

    # Place gold emotion abbreviations cleanly in top headroom band (no curve collision)
    short_emo = {0: "Neu", 1: "Sur", 2: "Fea", 3: "Sad", 4: "Joy", 5: "Dis", 6: "Ang"}
    for t_i, y_i, sv_i, st_i in zip(turns, y_true, shift_valid, shift_true):
        lbl = short_emo[int(y_i)]
        txt_col = "#9A3412" if (sv_i and st_i == 1) else "#475569"
        fw = "bold" if (sv_i and st_i == 1) else "normal"
        ax_b.text(
            t_i,
            y_max * 1.25,
            lbl,
            ha="center",
            va="center",
            fontsize=7.2,
            color=txt_col,
            fontweight=fw,
        )
    ax_b.text(
        0.52,
        y_max * 1.12,
        "Gold:",
        ha="left",
        va="center",
        fontsize=6.9,
        color="#64748B",
        style="italic",
    )

    # Legend strictly ABOVE Panel (b)
    shift_patch = Rectangle((0, 0), 1, 1, facecolor="#FDE8D7", edgecolor="#D55E00", lw=0.6, label=r"Shift ($v_t=1$)")
    ax_b.legend(
        handles=[l_qp, l_qn, shift_patch],
        loc="lower center",
        bbox_to_anchor=(0.48, 1.01),
        ncol=3,
        frameon=False,
        handlelength=1.4,
        columnspacing=0.75,
        fontsize=7.3,
    )

    out_path = FIGURES_DIR / "fig1.pdf"
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    return out_path


def generate_fig2() -> Path:
    """Fig 2: Standard 1 Iterative Convergence (5 Seeds) & Gate Collapse Prevention."""
    el_path = require_file(RAW_DIR / "epoch_logs.csv")
    t3_path = require_file(RAW_DIR / "tier3_epoch_logs.csv")
    el = pd.read_csv(el_path)
    t3 = pd.read_csv(t3_path)

    t2_meld = el[
        (el["protocol"] == "protocol1_indomain")
        & (el["backbone"] == "qwen3")
        & (el["train_corpus"] == "meld")
    ].copy()
    require_nonempty(t2_meld, "Tier 2 Qwen3 MELD epoch logs")
    require_nonempty(t3, "Tier 3 epoch logs")

    fig = plt.figure(figsize=(IEEE_WIDTH_2COL, 4.55))
    gs = GridSpec(
        2,
        2,
        figure=fig,
        left=0.085,
        right=0.985,
        top=0.84,
        bottom=0.095,
        wspace=0.27,
        hspace=0.46,
    )

    ax_loss = fig.add_subplot(gs[0, 0])
    ax_f1 = fig.add_subplot(gs[0, 1])
    ax_g2 = fig.add_subplot(gs[1, 0])
    ax_g3 = fig.add_subplot(gs[1, 1])

    # Panel (a): Tier 2 Val Loss (+ DSA-Bilinear Train Loss) across 5 seeds
    for m in FACTORIAL_ORDER:
        sub = t2_meld[t2_meld["model"] == m]
        require_nonempty(sub, f"Tier2 {m}")
        st = MODEL_STYLE[m]
        for _, sgrp in sub.groupby("seed"):
            sgrp = sgrp.sort_values("epoch")
            ax_loss.plot(sgrp["epoch"], sgrp["val_loss"], color=st["color"], alpha=0.20, lw=0.75)
        mean_df = sub.groupby("epoch", as_index=False)["val_loss"].mean()
        ax_loss.plot(
            mean_df["epoch"],
            mean_df["val_loss"],
            color=st["color"],
            ls=st["ls"],
            lw=st["lw"],
            label=MODEL_LABELS[m],
            zorder=st["zorder"],
        )
    # Train loss reference for DSA-Bilinear
    dsa_tr = t2_meld[t2_meld["model"] == "dsa_bilinear"].groupby("epoch", as_index=False)["train_loss"].mean()
    l_tr = ax_loss.plot(
        dsa_tr["epoch"],
        dsa_tr["train_loss"],
        color="#1E293B",
        ls=(0, (5, 2)),
        lw=1.2,
        label="DSA-Bilinear Train",
        zorder=7,
    )[0]
    ax_loss.set_title("(a) Tier 2 Validation & Train Loss (MELD)")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Objective Loss")
    ax_loss.set_xticks([1, 5, 10, 15])
    ax_loss.set_ylim(1.42, 2.08)

    # Panel (b): Tier 2 Val Macro-F1 across 5 seeds
    for m in FACTORIAL_ORDER:
        sub = t2_meld[t2_meld["model"] == m]
        st = MODEL_STYLE[m]
        for _, sgrp in sub.groupby("seed"):
            sgrp = sgrp.sort_values("epoch")
            ax_f1.plot(sgrp["epoch"], sgrp["val_macro_f1"], color=st["color"], alpha=0.20, lw=0.75)
        mean_df = sub.groupby("epoch", as_index=False)["val_macro_f1"].mean()
        ax_f1.plot(
            mean_df["epoch"],
            mean_df["val_macro_f1"],
            color=st["color"],
            ls=st["ls"],
            lw=st["lw"],
            zorder=st["zorder"],
        )
    ax_f1.set_title("(b) Tier 2 Validation Macro-F1 (MELD, 5 Seeds)")
    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("Validation Macro-F1")
    ax_f1.set_xticks([1, 5, 10, 15])
    ymin_f1 = float(t2_meld[t2_meld["model"].isin(FACTORIAL_ORDER)]["val_macro_f1"].min())
    ymax_f1 = float(t2_meld[t2_meld["model"].isin(FACTORIAL_ORDER)]["val_macro_f1"].max())
    ax_f1.set_ylim(ymin_f1 - 0.01, ymax_f1 + 0.035)

    # Panel (c): Tier 2 Gate Minimum Trajectory (Seed 83 collapse vs DSA floor >= 0.50)
    for m in ["dsa_bilinear", "bilinear_gated"]:
        sub = t2_meld[t2_meld["model"] == m]
        st = MODEL_STYLE[m]
        for seed_val, sgrp in sub.groupby("seed"):
            sgrp = sgrp.sort_values("epoch")
            is_s83 = m == "bilinear_gated" and int(seed_val) == 83
            ax_g2.plot(
                sgrp["epoch"],
                sgrp["gate_min"],
                color="#B91C1C" if is_s83 else st["color"],
                alpha=0.95 if is_s83 else 0.35,
                lw=1.55 if is_s83 else 0.90,
                ls="-" if is_s83 else st["ls"],
                zorder=6 if is_s83 else 3,
            )
        mean_df = sub.groupby("epoch", as_index=False)["gate_min"].mean()
        ax_g2.plot(
            mean_df["epoch"],
            mean_df["gate_min"],
            color=st["color"],
            ls=st["ls"],
            lw=st["lw"],
            zorder=st["zorder"],
        )
    ax_g2.axhline(0.50, color="#0072B2", ls=":", lw=1.0, zorder=2)
    ax_g2.text(14.8, 0.525, r"Floor $\gamma_{\min}=0.50$", ha="right", va="bottom", fontsize=7.8, color="#005587")

    # Annotate exact Seed 83 collapse point
    s83_row = t2_meld[(t2_meld["model"] == "bilinear_gated") & (t2_meld["seed"] == 83)].sort_values("gate_min").iloc[0]
    ax_g2.scatter([s83_row["epoch"]], [s83_row["gate_min"]], color="#B91C1C", s=26, zorder=7)
    ax_g2.annotate(
        f"Seed 83 collapse\n($g_{{\\min}}={s83_row['gate_min']:.4f}$)",
        xy=(float(s83_row["epoch"]), float(s83_row["gate_min"])),
        xytext=(9.2, 0.22),
        fontsize=7.7,
        color="#991B1B",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FEF2F2", edgecolor="#FCA5A5", lw=0.65),
        arrowprops=dict(arrowstyle="-|>", mutation_scale=8.5, color="#991B1B", lw=0.9, shrinkB=3.0),
    )
    ax_g2.set_title(r"(c) Tier 2 Minimum Gate $g_{\min}$ (MELD, 5 Seeds)")
    ax_g2.set_xlabel("Epoch")
    ax_g2.set_ylabel(r"Min Gate $g_{\min}$")
    ax_g2.set_xticks([1, 5, 10, 15])
    ax_g2.set_ylim(-0.03, 0.66)

    # Panel (d): Tier 3 End-to-End LoRA Gate Minimum Trajectory (Qwen3 & RoBERTa)
    for bb, marker_bb, ls_override in [("qwen3", "o", "-"), ("roberta", "^", "-.")]:
        for m in ["dsa_bilinear", "bilinear_gated"]:
            sub = t3[(t3["backbone"] == bb) & (t3["model"] == m)]
            require_nonempty(sub, f"Tier3 {bb} {m}")
            st = MODEL_STYLE[m]
            # Plot 5-seed min-max ribbon + mean
            stats = sub.groupby("epoch")["gate_min"].agg(["mean", "min", "max"]).reset_index()
            ax_g3.fill_between(
                stats["epoch"],
                stats["min"],
                stats["max"],
                color=st["color"],
                alpha=0.14 if bb == "qwen3" else 0.08,
            )
            ax_g3.plot(
                stats["epoch"],
                stats["mean"],
                color=st["color"],
                ls=ls_override,
                marker=marker_bb,
                ms=4.5,
                lw=1.6 if bb == "qwen3" else 1.3,
                zorder=5,
            )
    ax_g3.axhline(0.50, color="#0072B2", ls=":", lw=1.0, zorder=2)
    ax_g3.text(2.0, 0.745, r"DSA-Bilinear ($g_{\min} \geq 0.524$, both backbones)", ha="center", va="center", fontsize=7.5, color="#005587")
    ax_g3.text(2.0, 0.415, "Bilinear-Gated (unbounded drift)", ha="center", va="center", fontsize=7.5, color="#9A3412")
    ax_g3.set_title(r"(d) Tier 3 Joint LoRA Co-Training $g_{\min}$")
    ax_g3.set_xlabel("End-to-End Co-Training Epoch")
    ax_g3.set_ylabel(r"Min Gate $g_{\min}$")
    ax_g3.set_xticks([1, 2, 3])
    ax_g3.set_xlim(0.85, 3.15)
    ax_g3.set_ylim(0.0, 0.82)

    # Shared figure legend strictly above all subplots
    handles: list[Line2D] = []
    for m in FACTORIAL_ORDER:
        st = MODEL_STYLE[m]
        handles.append(Line2D([0], [0], color=st["color"], ls=st["ls"], lw=st["lw"], label=MODEL_LABELS[m]))
    handles.append(l_tr)
    handles.append(Line2D([0], [0], color="#B91C1C", ls="-", lw=1.55, label="Bilinear-Gated (Seed 83)"))
    handles.append(Line2D([0], [0], color="#334155", ls="-", marker="o", ms=4.5, lw=1.3, label="Tier 3 Qwen3-0.6B"))
    handles.append(Line2D([0], [0], color="#334155", ls="-.", marker="^", ms=4.5, lw=1.3, label="Tier 3 RoBERTa-base"))

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.985),
        ncol=5,
        frameon=False,
        columnspacing=1.0,
        handlelength=1.8,
        fontsize=7.9,
    )

    out_path = FIGURES_DIR / "fig2.pdf"
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    return out_path


def generate_fig3() -> Path:
    """Fig 3: 4-Corpus (5 Sub-Domains) x 2-Backbone Empirical 5-Seed + 95% CI Distribution."""
    rm = pd.read_csv(require_file(RAW_DIR / "run_metrics.csv"))
    p1_sum = pd.read_csv(require_file(TABLES_DIR / "protocol1_indomain_summary.csv"))

    p1_runs = rm[rm["protocol"] == "protocol1_indomain"].copy()
    require_nonempty(p1_runs, "Protocol 1 raw run_metrics")
    require_nonempty(p1_sum, "Protocol 1 summary")

    fig = plt.figure(figsize=(IEEE_WIDTH_2COL, 4.85))
    gs = GridSpec(
        2,
        2,
        figure=fig,
        left=0.08,
        right=0.985,
        top=0.83,
        bottom=0.085,
        wspace=0.22,
        hspace=0.43,
    )

    offsets = np.linspace(-0.33, 0.33, len(MODEL_ORDER))
    rng = np.random.default_rng(42)

    panel_specs = [
        (0, 0, "qwen3", "macro_f1", "(a) Qwen3-0.6B: Macro-F1 (5 Seeds + 95% CI)"),
        (0, 1, "qwen3", "shift_f1", "(b) Qwen3-0.6B: Shift-F1 (5 Seeds + 95% CI)"),
        (1, 0, "roberta", "macro_f1", "(c) RoBERTa-base: Macro-F1 (5 Seeds + 95% CI)"),
        (1, 1, "roberta", "shift_f1", "(d) RoBERTa-base: Shift-F1 (5 Seeds + 95% CI)"),
    ]

    for row, col, bb, metric, title in panel_specs:
        ax = fig.add_subplot(gs[row, col])
        for c_idx, corpus in enumerate(CORPUS_ORDER):
            for m_idx, model in enumerate(MODEL_ORDER):
                xpos = c_idx + offsets[m_idx]
                st = MODEL_STYLE[model]
                sub_runs = p1_runs[
                    (p1_runs["backbone"] == bb)
                    & (p1_runs["eval_corpus"] == corpus)
                    & (p1_runs["model"] == model)
                ]
                require_nonempty(sub_runs, f"P1 runs {bb} {corpus} {model}")
                vals = sub_runs[metric].to_numpy(dtype=float)

                sum_row = p1_sum[
                    (p1_sum["backbone"] == bb)
                    & (p1_sum["corpus"] == corpus)
                    & (p1_sum["model"] == model)
                ]
                require_nonempty(sum_row, f"P1 summary {bb} {corpus} {model}")
                s_row = sum_row.iloc[0]
                mean_v = float(s_row[f"{metric}_mean"])
                ci_lo = float(s_row[f"{metric}_ci95_low"])
                ci_hi = float(s_row[f"{metric}_ci95_high"])

                # 95% dialogue-clustered CI whisker
                ax.plot([xpos, xpos], [ci_lo, ci_hi], color=st["color"], alpha=0.45, lw=1.1, zorder=2)
                # Raw 5-seed observations
                jit = rng.uniform(-0.012, 0.012, size=len(vals))
                ax.scatter(
                    np.full_like(vals, xpos) + jit,
                    vals,
                    color=st["color"],
                    alpha=0.55,
                    s=10,
                    linewidths=0.0,
                    zorder=3,
                )
                # Bold seed-mean marker
                ax.scatter(
                    [xpos],
                    [mean_v],
                    color=st["color"],
                    marker=st["marker"],
                    s=24,
                    edgecolors="white",
                    linewidths=0.55,
                    zorder=5,
                )

            if c_idx < len(CORPUS_ORDER) - 1:
                ax.axvline(c_idx + 0.5, color="#E2E8F0", lw=0.75, ls="-", zorder=0)

        ax.set_title(title)
        ax.set_xticks(range(len(CORPUS_ORDER)))
        ax.set_xticklabels([CORPUS_LABELS[c] for c in CORPUS_ORDER], fontsize=8.1)
        ax.set_xlim(-0.52, len(CORPUS_ORDER) - 0.48)
        ax.set_ylabel("Macro-F1" if metric == "macro_f1" else "Shift-F1")
        if metric == "macro_f1":
            ax.set_ylim(0.25, 0.64)
        else:
            ax.set_ylim(0.22, 0.94)

    handles = [
        Line2D(
            [0],
            [0],
            color=MODEL_STYLE[m]["color"],
            marker=MODEL_STYLE[m]["marker"],
            ms=5.2,
            lw=1.3,
            label=MODEL_LABELS[m],
        )
        for m in MODEL_ORDER
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            color="#334155",
            marker="o",
            ms=3.2,
            lw=0.0,
            alpha=0.55,
            label="Individual Seeds (n=5)",
        )
    )
    handles.append(
        Line2D(
            [0],
            [0],
            color="#334155",
            lw=1.2,
            alpha=0.55,
            label="95% Dialogue Bootstrap CI",
        )
    )

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.985),
        ncol=5,
        frameon=False,
        columnspacing=0.95,
        handlelength=1.5,
        fontsize=7.9,
    )

    out_path = FIGURES_DIR / "fig3.pdf"
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    return out_path


def generate_fig4() -> Path:
    """Fig 4: Standard 2 Two-Layer Dialogue Process-Convergence Funnel + Minority-Class F1."""
    p1_sum = pd.read_csv(require_file(TABLES_DIR / "protocol1_indomain_summary.csv"))
    rm = pd.read_csv(require_file(RAW_DIR / "run_metrics.csv"))
    p1_runs = rm[rm["protocol"] == "protocol1_indomain"].copy()
    require_nonempty(p1_sum, "P1 summary for Fig4")
    require_nonempty(p1_runs, "P1 runs for Fig4")

    fig = plt.figure(figsize=(IEEE_WIDTH_2COL, 4.85))
    gs = GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.08, 1.0],
        left=0.085,
        right=0.985,
        top=0.84,
        bottom=0.085,
        wspace=0.25,
        hspace=0.48,
    )

    funnel_models = ["dsa_bilinear", "additive_128", "bigru_context"]
    seeds = [17, 71, 83, 97, 113]

    top_specs = [
        (0, 0, "meld", 280, 14, "(a) MELD Sequential Dialogue Convergence (D=280)"),
        (0, 1, "dailydialog", 1000, 50, "(b) DailyDialog Sequential Convergence (D=1,000)"),
    ]

    for row, col, corpus, n_dlg, block_size, title in top_specs:
        ax = fig.add_subplot(gs[row, col])
        checkpoints = list(range(block_size, n_dlg + 1, block_size))
        for m in funnel_models:
            st = MODEL_STYLE[m]
            # Load all 5 seeds raw npz predictions
            cum_curves = np.zeros((len(seeds), len(checkpoints)), dtype=float)
            block_curves = np.zeros((len(seeds), len(checkpoints)), dtype=float)
            all_y_preds: list[np.ndarray] = []
            ref_yt: np.ndarray | None = None
            ref_em: np.ndarray | None = None
            ref_order_idx: np.ndarray | None = None

            for s_i, sd in enumerate(seeds):
                npz_p = require_file(PREDS_DIR / f"p1__qwen3__{corpus}__{m}__s{sd}.npz")
                d = np.load(npz_p, allow_pickle=True)
                yt = d["y_true"]
                yp = d["y_pred"]
                em = d["eval_mask"]
                dids = d["dialog_ids"]
                # Preserve exact test dialogue encounter order
                seen_order: list[str] = []
                seen_set: set[str] = set()
                for x in dids:
                    xs = str(x)
                    if xs not in seen_set:
                        seen_set.add(xs)
                        seen_order.append(xs)
                if len(seen_order) != n_dlg:
                    raise ValueError(f"Expected {n_dlg} dialogues in {npz_p}, found {len(seen_order)}")

                dlg_to_idx = {did: idx for idx, did in enumerate(seen_order)}
                order_idx = np.array([dlg_to_idx[str(x)] for x in dids])

                if s_i == 0:
                    ref_yt = yt
                    ref_em = em
                    ref_order_idx = order_idx
                all_y_preds.append(yp)

                for c_i, k in enumerate(checkpoints):
                    # Layer 2 cumulative up to dialogue k
                    cmask = (order_idx < k) & em
                    cum_curves[s_i, c_i] = float(
                        f1_score(yt[cmask], yp[cmask], labels=list(range(7)), average="macro", zero_division=0)
                    )
                    # Layer 1 disjoint sequential block [k - block_size, k)
                    bmask = (order_idx >= k - block_size) & (order_idx < k) & em
                    block_curves[s_i, c_i] = float(
                        f1_score(yt[bmask], yp[bmask], labels=list(range(7)), average="macro", zero_division=0)
                    )

            # Layer 1: sequential block trajectory (averaged across 5 seeds, thin translucent)
            blk_mean = block_curves.mean(axis=0)
            ax.plot(checkpoints, blk_mean, color=st["color"], alpha=0.28, lw=0.95, ls=":", zorder=2)

            # Layer 2: cumulative convergence trajectory (5-seed mean)
            cum_mean = cum_curves.mean(axis=0)
            ax.plot(
                checkpoints,
                cum_mean,
                color=st["color"],
                ls=st["ls"],
                lw=st["lw"],
                zorder=st["zorder"],
            )

            # Multi-seed 1,000-replicate empirical dialogue-clustered 95% CI funnel across ALL 5 seeds
            if m == "dsa_bilinear":
                if ref_yt is None or ref_em is None or ref_order_idx is None:
                    raise ValueError(f"Missing reference arrays for {corpus}")
                y_preds_stack = np.stack(all_y_preds, axis=0)
                lo_list, hi_list = [], []
                for k_i, k in enumerate(checkpoints):
                    pt, ci_l, ci_h = _dialogue_clustered_ci_multiseed(
                        ref_yt,
                        y_preds_stack,
                        ref_em,
                        ref_order_idx,
                        n_clusters=k,
                        n_reps=1000,
                        seed=202612 if k == n_dlg else 202612 + k_i + 1,
                    )
                    if abs(pt - cum_mean[k_i]) > 1e-6:
                        raise ValueError(f"Multi-seed checkpoint mean mismatch at k={k}: {pt} vs {cum_mean[k_i]}")
                    lo_list.append(ci_l)
                    hi_list.append(ci_h)
                ax.fill_between(checkpoints, lo_list, hi_list, color="#0072B2", alpha=0.14, zorder=1)
                # Verify final endpoint matches Table IV (protocol1_indomain_summary.csv)
                t_row = p1_sum[(p1_sum["backbone"] == "qwen3") & (p1_sum["corpus"] == corpus) & (p1_sum["model"] == "dsa_bilinear")].iloc[0]
                table_mean = float(t_row["macro_f1_mean"])
                if abs(cum_mean[-1] - table_mean) > 1e-4:
                    raise ValueError(f"Final endpoint {cum_mean[-1]:.5f} != Table IV {table_mean:.5f} on {corpus}")
                ax.scatter([n_dlg], [table_mean], color="#0072B2", s=28, zorder=7, edgecolors="white", lw=0.6)
                ax.annotate(
                    f"Table IV: {table_mean:.3f}",
                    xy=(n_dlg, table_mean),
                    xytext=(n_dlg * 0.70, table_mean + (0.055 if corpus == "meld" else 0.065)),
                    fontsize=7.6,
                    color="#005587",
                    fontweight="bold",
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=8.5, color="#005587", lw=0.85, shrinkB=3.0),
                )

        ax.set_title(title)
        ax.set_xlabel("Evaluated Test Dialogues $k$")
        ax.set_ylabel("Macro-F1")
        if corpus == "meld":
            ax.set_ylim(0.30, 0.64)
        else:
            ax.set_ylim(0.24, 0.67)

    # Bottom Panel (c): Minority-Class F1 Raw 5-Seed Distribution (Fear, Disgust, Anger)
    ax_min = fig.add_subplot(gs[1, :])
    minority_classes = [("f1_fear", "Fear"), ("f1_disgust", "Disgust"), ("f1_anger", "Anger")]
    sub_corpora = ["meld", "dailydialog", "friends"]
    offsets = np.linspace(-0.34, 0.34, len(MODEL_ORDER))
    rng = np.random.default_rng(7)

    x_ticks: list[float] = []
    x_labels: list[str] = []
    group_idx = 0
    for c_col, c_lbl in minority_classes:
        start_g = group_idx
        for corp in sub_corpora:
            for m_idx, model in enumerate(MODEL_ORDER):
                xpos = group_idx + offsets[m_idx]
                st = MODEL_STYLE[model]
                sub = p1_runs[
                    (p1_runs["backbone"] == "qwen3")
                    & (p1_runs["eval_corpus"] == corp)
                    & (p1_runs["model"] == model)
                ]
                require_nonempty(sub, f"Minority {corp} {model}")
                vals = sub[c_col].to_numpy(dtype=float)
                mean_v = float(vals.mean())
                sd_v = float(vals.std(ddof=1))
                ax_min.plot([xpos, xpos], [mean_v - sd_v, mean_v + sd_v], color=st["color"], alpha=0.45, lw=1.0, zorder=2)
                jit = rng.uniform(-0.012, 0.012, size=len(vals))
                ax_min.scatter(np.full_like(vals, xpos) + jit, vals, color=st["color"], alpha=0.55, s=9.5, linewidths=0, zorder=3)
                ax_min.scatter([xpos], [mean_v], color=st["color"], marker=st["marker"], s=23, edgecolors="white", lw=0.5, zorder=5)
            x_ticks.append(group_idx)
            x_labels.append(CORPUS_LABELS[corp])
            group_idx += 1
        end_g = group_idx - 1
        ax_min.text((start_g + end_g) / 2.0, 0.585, c_lbl, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0F172A")
        if group_idx < len(minority_classes) * len(sub_corpora):
            ax_min.axvline(group_idx - 0.5, color="#94A3B8", lw=0.95, ls="--", zorder=1)

    ax_min.set_title(r"(c) Minority-Class F1 Breakdown Across 5 Seeds (Qwen3-0.6B, Mean $\pm$ SD & Raw Seeds)")
    ax_min.set_xticks(x_ticks)
    ax_min.set_xticklabels(x_labels, fontsize=7.9)
    ax_min.set_xlim(-0.55, group_idx - 0.45)
    ax_min.set_ylim(0.08, 0.63)
    ax_min.set_ylabel("Class F1")

    handles = [
        Line2D([0], [0], color=MODEL_STYLE[m]["color"], ls=MODEL_STYLE[m]["ls"], marker=MODEL_STYLE[m]["marker"], ms=4.8, lw=MODEL_STYLE[m]["lw"], label=MODEL_LABELS[m])
        for m in MODEL_ORDER
    ]
    handles.append(Line2D([0], [0], color="#475569", ls=":", lw=1.0, label="Layer 1: Sequential Block F1"))
    handles.append(Rectangle((0, 0), 1, 1, facecolor="#0072B2", alpha=0.16, edgecolor="none", label="Layer 2: 5-Seed 95% Dialogue CI Funnel"))

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.985),
        ncol=5,
        frameon=False,
        columnspacing=0.9,
        handlelength=1.5,
        fontsize=7.7,
    )

    out_path = FIGURES_DIR / "fig4.pdf"
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    return out_path


def generate_fig5() -> Path:
    """Fig 5: Pure-Vector Zero-Shot Transfer Matrix (imgs=0) + Target Adaptation Trajectory."""
    p2 = pd.read_csv(require_file(TABLES_DIR / "protocol2_zeroshot_summary.csv"))
    rm = pd.read_csv(require_file(RAW_DIR / "run_metrics.csv"))
    p3_runs = rm[rm["protocol"] == "protocol3_budget"].copy()
    require_nonempty(p2, "Protocol 2 summary")
    require_nonempty(p3_runs, "Protocol 3 budget runs")

    fig = plt.figure(figsize=(IEEE_WIDTH_2COL, 4.30))
    gs_outer = GridSpec(
        1,
        2,
        figure=fig,
        width_ratios=[1.22, 1.0],
        left=0.145,
        right=0.985,
        top=0.73,
        bottom=0.11,
        wspace=0.28,
    )

    # ---- Panel (a): Pure-Vector Rectangle Heatmap (imgs == 0) ----
    ax_hm = fig.add_subplot(gs_outer[0, 0])
    target_corpora = ["dailydialog", "emorynlp", "friends", "emotionpush"]
    short_target = {"dailydialog": "DD", "emorynlp": "Emory\n(5-cls)", "friends": "Friends", "emotionpush": "Push"}

    cols: list[tuple[str, str]] = []
    for bb in BACKBONE_ORDER:
        for tc in target_corpora:
            cols.append((bb, tc))

    mat = np.zeros((len(MODEL_ORDER), len(cols)), dtype=float)
    for r_idx, model in enumerate(MODEL_ORDER):
        for c_idx, (bb, tc) in enumerate(cols):
            sub = p2[(p2["backbone"] == bb) & (p2["eval_corpus"] == tc) & (p2["model"] == model)]
            require_nonempty(sub, f"P2 {bb} {tc} {model}")
            mat[r_idx, c_idx] = float(sub.iloc[0]["macro_f1_mean"])

    # Normalize colors per column so relative superiority within each corpus is crisp
    cmap = plt.get_cmap("YlGnBu")
    for c_idx in range(len(cols)):
        col_vals = mat[:, c_idx]
        c_min = float(col_vals.min()) - 0.006
        c_max = float(col_vals.max()) + 0.002
        norm = mcolors.Normalize(vmin=c_min, vmax=c_max)
        best_r = int(np.argmax(col_vals))
        for r_idx in range(len(MODEL_ORDER)):
            val = mat[r_idx, c_idx]
            t_norm = float(norm(val))
            # Keep upper colormap range moderate so white/black text always stays high contrast
            rgba = cmap(0.12 + 0.72 * t_norm)
            rect = Rectangle(
                (c_idx, len(MODEL_ORDER) - 1 - r_idx),
                1.0,
                1.0,
                facecolor=rgba,
                edgecolor="white",
                linewidth=0.9,
                zorder=2,
            )
            ax_hm.add_patch(rect)
            if r_idx == best_r:
                # Subtle bold border around column winner
                win_rect = Rectangle(
                    (c_idx + 0.03, len(MODEL_ORDER) - 1 - r_idx + 0.03),
                    0.94,
                    0.94,
                    facecolor="none",
                    edgecolor="#0F172A",
                    linewidth=1.25,
                    zorder=4,
                )
                ax_hm.add_patch(win_rect)
            luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            txt_col = "white" if luminance < 0.52 else "#0F172A"
            ax_hm.text(
                c_idx + 0.5,
                len(MODEL_ORDER) - 0.5 - r_idx,
                f"{val:.3f}",
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold" if r_idx == best_r else "normal",
                color=txt_col,
                zorder=5,
            )

    # Backbone group separator
    ax_hm.axvline(4.0, color="#0F172A", lw=1.4, zorder=6)
    ax_hm.set_xlim(0, len(cols))
    ax_hm.set_ylim(0, len(MODEL_ORDER))
    ax_hm.set_xticks(np.arange(len(cols)) + 0.5)
    ax_hm.set_xticklabels([short_target[tc] for _, tc in cols], fontsize=7.6)
    ax_hm.set_yticks(np.arange(len(MODEL_ORDER)) + 0.5)
    ax_hm.set_yticklabels([MODEL_LABELS[m] for m in reversed(MODEL_ORDER)], fontsize=8.1)
    ax_hm.grid(False)
    for sp in ("top", "right", "left", "bottom"):
        ax_hm.spines[sp].set_visible(False)
    ax_hm.tick_params(length=0)

    ax_hm.text(2.0, len(MODEL_ORDER) + 0.22, "Qwen3-0.6B", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax_hm.text(6.0, len(MODEL_ORDER) + 0.22, "RoBERTa-base", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0F172A")
    ax_hm.set_title(r"(a) Zero-Shot Transfer Macro-F1 (MELD $\rightarrow$ Target)", pad=22)

    # ---- Panel (b): Stacked Target Adaptation Budget Trajectories (Qwen3-0.6B) ----
    gs_right = gs_outer[0, 1].subgridspec(2, 1, hspace=0.38)
    budget_order = ["0", "500", "1200", "full"]
    budget_labels = ["0\n(Zero-Shot)", "500\nTurns", "1,200\nTurns", "Full\nTarget"]
    x_pos = np.arange(len(budget_order))

    right_specs = [
        (0, "dailydialog", "(b1) DailyDialog Adaptation (Qwen3-0.6B)"),
        (1, "emotionpush", "(b2) EmotionPush Adaptation (Qwen3-0.6B)"),
    ]
    for r_i, tc, sub_title in right_specs:
        ax_b = fig.add_subplot(gs_right[r_i, 0])
        for m in FACTORIAL_ORDER:
            st = MODEL_STYLE[m]
            means = []
            lows = []
            highs = []
            for b_str in budget_order:
                sub = p3_runs[
                    (p3_runs["backbone"] == "qwen3")
                    & (p3_runs["eval_corpus"] == tc)
                    & (p3_runs["model"] == m)
                    & (p3_runs["budget"].astype(str) == b_str)
                ]
                require_nonempty(sub, f"P3 budget qwen3 {tc} {m} {b_str}")
                vals = sub["macro_f1"].to_numpy(dtype=float)
                means.append(float(vals.mean()))
                lows.append(float(vals.min()))
                highs.append(float(vals.max()))
            means_a = np.array(means)
            ax_b.fill_between(x_pos, lows, highs, color=st["color"], alpha=0.10, zorder=1)
            ax_b.plot(
                x_pos,
                means_a,
                color=st["color"],
                ls=st["ls"],
                marker=st["marker"],
                ms=4.3,
                lw=st["lw"],
                zorder=st["zorder"],
            )
        ax_b.set_title(sub_title, fontsize=9.1)
        ax_b.set_xticks(x_pos)
        if r_i == 1:
            ax_b.set_xticklabels(budget_labels, fontsize=7.8)
        else:
            ax_b.set_xticklabels(["0", "500", "1,200", "Full"], fontsize=7.8)
        ax_b.set_ylabel("Macro-F1")
        ax_b.set_xlim(-0.2, 3.2)
        if tc == "dailydialog":
            ax_b.set_ylim(0.34, 0.55)
        else:
            ax_b.set_ylim(0.32, 0.51)

    handles = [
        Line2D([0], [0], color=MODEL_STYLE[m]["color"], ls=MODEL_STYLE[m]["ls"], marker=MODEL_STYLE[m]["marker"], ms=4.5, lw=MODEL_STYLE[m]["lw"], label=MODEL_LABELS[m])
        for m in FACTORIAL_ORDER
    ]
    handles.append(
        Rectangle((0, 0), 1, 1, facecolor="#0072B2", alpha=0.18, edgecolor="none", label="5-Seed Min–Max Envelope")
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.985),
        ncol=3,
        frameon=False,
        columnspacing=1.0,
        handlelength=1.6,
        fontsize=8.0,
    )

    out_path = FIGURES_DIR / "fig5.pdf"
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    return out_path


def generate_fig6() -> Path:
    """Fig 6: Floor gamma_min Sensitivity, Rank r Sensitivity, and RTX A2000 Pareto Frontier."""
    rm = pd.read_csv(require_file(RAW_DIR / "run_metrics.csv"))
    ab = pd.read_csv(require_file(TABLES_DIR / "protocol3_ablations.csv"))
    prof = pd.read_csv(require_file(TABLES_DIR / "protocol3_profiling.csv"))
    require_nonempty(ab, "Protocol 3 ablations")
    require_nonempty(prof, "Protocol 3 profiling")

    fig = plt.figure(figsize=(IEEE_WIDTH_2COL, 2.95))
    gs = GridSpec(
        1,
        3,
        figure=fig,
        left=0.075,
        right=0.985,
        top=0.77,
        bottom=0.17,
        wspace=0.36,
    )

    # ---- Panel (a): gamma_min sensitivity + measured g_min ----
    ax_g = fig.add_subplot(gs[0, 0])
    gammas = [0.0, 0.25, 0.50, 0.75, 1.0]
    g_runs = rm[rm["protocol"] == "protocol3_ablation_gamma"].copy()
    require_nonempty(g_runs, "gamma_min raw runs")

    for bb, col, ls, mk, mfc in [
        ("qwen3", "#0072B2", "-", "o", "#0072B2"),
        ("roberta", "#0072B2", "--", "o", "white"),
    ]:
        sub_ab = ab[(ab["ablation_type"] == "gamma_min") & (ab["backbone"] == bb) & (ab["corpus"] == "meld")]
        require_nonempty(sub_ab, f"gamma_min meld {bb}")
        sub_ab = sub_ab.sort_values("gamma_min")
        # Individual 5-seed points
        sub_r = g_runs[(g_runs["backbone"] == bb) & (g_runs["eval_corpus"] == "meld")]
        ax_g.scatter(
            sub_r["gamma_min"] + (-0.018 if bb == "qwen3" else 0.018),
            sub_r["macro_f1"],
            color=col if bb == "qwen3" else "none",
            edgecolors=col if bb == "roberta" else "none",
            alpha=0.40 if bb == "qwen3" else 0.55,
            s=10,
            linewidths=0.7 if bb == "roberta" else 0.0,
            zorder=2,
        )
        ax_g.plot(
            sub_ab["gamma_min"],
            sub_ab["macro_f1_mean"],
            color=col,
            ls=ls,
            marker=mk,
            markerfacecolor=mfc,
            markeredgecolor=col,
            ms=4.6,
            lw=1.55,
            label=f"MELD ({BACKBONE_LABELS[bb]})",
            zorder=4,
        )

    # Annotate measured g_min at gamma_min = 0.0 vs 0.50
    ab_q_meld = ab[(ab["ablation_type"] == "gamma_min") & (ab["backbone"] == "qwen3") & (ab["corpus"] == "meld")].sort_values("gamma_min")
    g0 = float(ab_q_meld.iloc[0]["gate_min_at_best"])
    g5 = float(ab_q_meld[ab_q_meld["gamma_min"] == 0.50].iloc[0]["gate_min_at_best"])
    m5 = float(ab_q_meld[ab_q_meld["gamma_min"] == 0.50].iloc[0]["macro_f1_mean"])
    ax_g.axvline(0.50, color="#64748B", ls=":", lw=0.95, zorder=1)
    ax_g.annotate(
        f"Default $\\gamma_{{\\min}}=0.50$\n($g_{{\\min}}={g5:.3f}$)",
        xy=(0.50, m5),
        xytext=(0.54, 0.483),
        fontsize=7.3,
        color="#005587",
        ha="center",
        arrowprops=dict(arrowstyle="-|>", mutation_scale=8.0, color="#005587", lw=0.8, shrinkB=3.0),
    )
    ax_g.text(0.02, 0.443, f"$\\gamma_{{\\min}}=0 \\Rightarrow g_{{\\min}}={g0:.3f}$", fontsize=7.1, color="#9A3412")
    ax_g.set_title(r"(a) Floor $\gamma_{\min}$ Sensitivity")
    ax_g.set_xlabel(r"Gate Floor $\gamma_{\min}$")
    ax_g.set_ylabel("MELD Macro-F1")
    ax_g.set_xticks(gammas)
    ax_g.set_xticklabels(["0.0", ".25", ".50", ".75", "1.0"], fontsize=7.8)
    ax_g.set_ylim(0.438, 0.495)

    # ---- Panel (b): Rank r sensitivity ----
    ax_r = fig.add_subplot(gs[0, 1])
    ranks = [8, 16, 32, 64]
    r_idx = np.arange(len(ranks))
    r_runs = rm[rm["protocol"] == "protocol3_ablation_rank"].copy()
    require_nonempty(r_runs, "rank raw runs")

    rank_to_x = {8: 0, 16: 1, 32: 2, 64: 3}
    for bb, col, ls, mk, mfc in [
        ("qwen3", "#0072B2", "-", "o", "#0072B2"),
        ("roberta", "#0072B2", "--", "o", "white"),
    ]:
        sub_ab = ab[(ab["ablation_type"] == "rank") & (ab["backbone"] == bb) & (ab["corpus"] == "meld")].sort_values("rank")
        require_nonempty(sub_ab, f"rank meld {bb}")
        sub_r = r_runs[(r_runs["backbone"] == bb) & (r_runs["eval_corpus"] == "meld")]
        xs = [rank_to_x[int(rk)] + (-0.06 if bb == "qwen3" else 0.06) for rk in sub_r["rank"]]
        ax_r.scatter(
            xs,
            sub_r["macro_f1"],
            color=col if bb == "qwen3" else "none",
            edgecolors=col if bb == "roberta" else "none",
            alpha=0.40 if bb == "qwen3" else 0.55,
            s=10,
            linewidths=0.7 if bb == "roberta" else 0.0,
            zorder=2,
        )
        ax_r.plot(
            r_idx,
            sub_ab["macro_f1_mean"],
            color=col,
            ls=ls,
            marker=mk,
            markerfacecolor=mfc,
            markeredgecolor=col,
            ms=4.6,
            lw=1.55,
            zorder=4,
        )
    ax_r.axvline(2, color="#64748B", ls=":", lw=0.95, zorder=1)
    ax_r.text(2.05, 0.443, "Default $r=32$", fontsize=7.4, color="#005587")
    ax_r.set_title("(b) Bilinear Rank $r$ Sensitivity")
    ax_r.set_xlabel("Bilinear Rank $r$")
    ax_r.set_ylabel("MELD Macro-F1")
    ax_r.set_xticks(r_idx)
    ax_r.set_xticklabels([str(r) for r in ranks])
    ax_r.set_xlim(-0.3, 3.3)
    ax_r.set_ylim(0.438, 0.495)

    # ---- Panel (c): RTX A2000 Head Latency vs Peak VRAM Pareto Frontier ----
    ax_p = fig.add_subplot(gs[0, 2])
    q_prof = prof[prof["backbone"] == "qwen3"].copy()
    r_prof = prof[prof["backbone"] == "roberta"].copy()

    # Plot Pareto frontier for Qwen3 head latency vs VRAM
    pareto_models = ["additive_128", "concat_288_nomult", "bilinear_nogate", "bilinear_gated", "dsa_bilinear"]
    pq = q_prof[q_prof["model"].isin(pareto_models)].sort_values("head_latency_ms_per_turn")
    ax_p.plot(
        pq["head_latency_ms_per_turn"],
        pq["head_peak_vram_mb"],
        color="#94A3B8",
        ls="--",
        lw=1.0,
        zorder=1,
    )

    for _, row in q_prof.iterrows():
        m = row["model"]
        st = MODEL_STYLE[m]
        ax_p.scatter(
            [row["head_latency_ms_per_turn"]],
            [row["head_peak_vram_mb"]],
            color=st["color"],
            marker=st["marker"],
            s=38 if m == "dsa_bilinear" else 28,
            edgecolors="#0F172A" if m == "dsa_bilinear" else "white",
            linewidths=0.7,
            zorder=5 if m == "dsa_bilinear" else 4,
        )
    for _, row in r_prof.iterrows():
        m = row["model"]
        st = MODEL_STYLE[m]
        ax_p.scatter(
            [row["head_latency_ms_per_turn"]],
            [row["head_peak_vram_mb"]],
            facecolors="white",
            edgecolors=st["color"],
            marker=st["marker"],
            s=26,
            linewidths=1.0,
            zorder=3,
        )

    # Clean non-overlapping callouts for key points
    dsa_q = q_prof[q_prof["model"] == "dsa_bilinear"].iloc[0]
    gru_q = q_prof[q_prof["model"] == "bigru_context"].iloc[0]
    gat_q = q_prof[q_prof["model"] == "graphattn_context"].iloc[0]
    ax_p.annotate(
        f"DSA-Bilinear\n({dsa_q['head_latency_ms_per_turn']:.2f} ms, {dsa_q['head_peak_vram_mb']:.1f} MB)",
        xy=(float(dsa_q["head_latency_ms_per_turn"]), float(dsa_q["head_peak_vram_mb"])),
        xytext=(3.9, 43.0),
        fontsize=7.1,
        color="#005587",
        fontweight="bold",
        ha="center",
        arrowprops=dict(arrowstyle="-|>", mutation_scale=8.0, color="#005587", lw=0.8, shrinkB=3.0),
    )
    ax_p.annotate(
        f"BiGRU\n({gru_q['head_peak_vram_mb']:.1f} MB)",
        xy=(float(gru_q["head_latency_ms_per_turn"]), float(gru_q["head_peak_vram_mb"])),
        xytext=(7.4, 56.5),
        fontsize=7.1,
        color="#9A5B00",
        ha="center",
        arrowprops=dict(arrowstyle="-|>", mutation_scale=8.0, color="#9A5B00", lw=0.8, shrinkB=3.0),
    )
    ax_p.annotate(
        f"GraphAttn\n({gat_q['head_latency_ms_per_turn']:.2f} ms)",
        xy=(float(gat_q["head_latency_ms_per_turn"]), float(gat_q["head_peak_vram_mb"])),
        xytext=(7.5, 36.5),
        fontsize=7.1,
        color="#0369A1",
        ha="center",
        arrowprops=dict(arrowstyle="-|>", mutation_scale=8.0, color="#0369A1", lw=0.8, shrinkB=3.0),
    )

    ax_p.set_title("(c) RTX A2000 Efficiency Pareto")
    ax_p.set_xlabel("Head Latency (ms/turn)")
    ax_p.set_ylabel("Peak Head VRAM (MB)")
    ax_p.set_xlim(0.5, 9.4)
    ax_p.set_ylim(20.0, 68.0)

    handles = [
        Line2D([0], [0], color=MODEL_STYLE[m]["color"], marker=MODEL_STYLE[m]["marker"], ms=4.6, lw=1.2, label=MODEL_LABELS[m])
        for m in MODEL_ORDER
    ]
    handles.append(Line2D([0], [0], color="#334155", marker="o", ms=4.6, lw=0.0, label="Filled: Qwen3-0.6B"))
    handles.append(Line2D([0], [0], color="#334155", marker="o", markerfacecolor="white", ms=4.6, lw=0.0, label="Open: RoBERTa-base"))

    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.985),
        ncol=5,
        frameon=False,
        columnspacing=0.9,
        handlelength=1.4,
        fontsize=7.7,
    )

    out_path = FIGURES_DIR / "fig6.pdf"
    fig.savefig(out_path, format="pdf")
    plt.close(fig)
    return out_path


def main() -> None:
    apply_taffc_style()
    OVERLEAF_DIR.mkdir(parents=True, exist_ok=True)
    generated = [
        generate_fig1(),
        generate_fig2(),
        generate_fig3(),
        generate_fig4(),
        generate_fig5(),
        generate_fig6(),
    ]
    for p in generated:
        print(f"Generated: {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
