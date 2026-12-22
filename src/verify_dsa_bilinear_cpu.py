"""Pure CPU (NumPy/SciPy/scikit-learn) mathematical, Jacobian, bootstrap, and probe verifier.

STRICT RULE: Must run without importing PyTorch (`"torch" not in sys.modules`).
Verifies:
  1. Exact algebraic identities of DSA-Bilinear (symmetry, self-annihilation, sign-reversal) to < 1e-7
     plus negative controls proving bias-free RMSNorm and normalized-branch gating are required.
  2. Formal Proposition parts (a), (b) with ||W_+||_2 = sigma_max(W_+), and (c)(i)-(iii) via
     central finite-difference Jacobians against analytical bounds.
  3. 1,000-replicate dialogue-clustered bootstrap 95% CI verifier (plus saved .npz check if present).
  4. Deterministic CPU scikit-learn TF-IDF + RidgeClassifier / LogisticRegression / MLPClassifier
     sanity probe on real MELD & DailyDialog dev/test turns (via datasets_erc.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.neural_network import MLPClassifier

# Ensure project root is importable when invoked as `py -3.12 src\verify_dsa_bilinear_cpu.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets_erc import CANONICAL_7_NAMES, DATA_ROOT_DEFAULT, load_corpus_split
from src.losses_metrics import (
    compute_erc_metrics,
    dialogue_clustered_bootstrap_ci,
    dialogue_clustered_paired_ci,
)


def _assert_no_torch() -> None:
    if "torch" in sys.modules:
        raise AssertionError("verify_dsa_bilinear_cpu.py must NOT import torch")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def _layernorm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return gamma * (x - mean) / np.sqrt(var + eps) + beta


def _gelu(x: np.ndarray) -> np.ndarray:
    from scipy.special import erf

    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def _normalize_l2_safe(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    nrm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(nrm, eps)


class NumpyDSABilinear:
    """Exact float64 NumPy implementation of DSA-Bilinear for algebraic & Jacobian audits."""

    def __init__(self, d: int = 24, p: int = 12, r: int = 6, c: int = 7, gamma_min: float = 0.5, alpha: float = 0.1, seed: int = 2026):
        rng = np.random.default_rng(seed)
        self.d = d
        self.p = p
        self.r = r
        self.c = c
        self.gamma_min = float(gamma_min)
        self.alpha = float(alpha)
        self.eps = 1e-8

        self.ln_hctx_g = rng.uniform(0.8, 1.2, size=d)
        self.ln_hctx_b = rng.normal(0.0, 0.1, size=d)
        self.w_e = rng.normal(0.0, 0.2, size=(p, d))
        self.b_e = rng.normal(0.0, 0.05, size=p)

        self.ln_hcur_g = rng.uniform(0.8, 1.2, size=d)
        self.ln_hcur_b = rng.normal(0.0, 0.1, size=d)
        self.w_o = rng.normal(0.0, 0.2, size=(p, d))
        self.b_o = rng.normal(0.0, 0.05, size=p)

        # Deliberately distinct LN_e != LN_o to verify swap invariance of h_bar_sym
        self.ln_e_g = rng.uniform(0.7, 1.3, size=p)
        self.ln_e_b = rng.normal(0.0, 0.1, size=p)
        self.ln_o_g = rng.uniform(0.7, 1.3, size=p)
        self.ln_o_b = rng.normal(0.0, 0.1, size=p)

        self.u = rng.normal(0.0, 0.35, size=(r, p))
        self.v = rng.normal(0.0, 0.35, size=(r, p))

        self.gamma_pos = rng.uniform(0.8, 1.3, size=r)
        self.beta_pos = rng.normal(0.0, 0.1, size=r)
        self.gamma_neg = rng.uniform(0.8, 1.3, size=r)

        self.w_gp = rng.normal(0.0, 0.3, size=(r, 2 * p))
        self.b_gp = rng.normal(0.0, 0.2, size=r)
        self.w_gn = rng.normal(0.0, 0.3, size=(r, 2 * p))
        self.b_gn = rng.normal(0.0, 0.2, size=r)

        self.w_base = rng.normal(0.0, 0.2, size=(c, 2 * p))
        self.b_base = rng.normal(0.0, 0.05, size=c)
        self.w_plus = rng.normal(0.0, 0.25, size=(c, r))
        self.b_plus = rng.normal(0.0, 0.05, size=c)
        self.w_s = rng.normal(0.0, 0.2, size=(2 * p + r,))
        self.b_s = float(rng.normal(0.0, 0.05))

    def project_branches(self, h_ctx: np.ndarray, h_cur: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        e_t = _gelu(_layernorm(h_ctx, self.ln_hctx_g, self.ln_hctx_b) @ self.w_e.T + self.b_e)
        o_t = _gelu(_layernorm(h_cur, self.ln_hcur_g, self.ln_hcur_b) @ self.w_o.T + self.b_o)
        e_bar = _normalize_l2_safe(_layernorm(e_t, self.ln_e_g, self.ln_e_b), self.eps)
        o_bar = _normalize_l2_safe(_layernorm(o_t, self.ln_o_g, self.ln_o_b), self.eps)
        return e_t, o_t, e_bar, o_bar

    def forward_from_branches(
        self,
        e_t: np.ndarray,
        o_t: np.ndarray,
        e_bar: np.ndarray,
        o_bar: np.ndarray,
        u_mat: np.ndarray | None = None,
        v_mat: np.ndarray | None = None,
        beta_neg_override: np.ndarray | None = None,
    ) -> Dict[str, np.ndarray]:
        u_use = self.u if u_mat is None else u_mat
        v_use = self.v if v_mat is None else v_mat

        ue = e_bar @ u_use.T
        vo = o_bar @ v_use.T
        ve = e_bar @ v_use.T
        uo = o_bar @ u_use.T

        q_pos = 0.5 * (ue * vo + ve * uo)
        q_neg = 0.5 * (ue * vo - ve * uo)

        q_tilde_pos = _layernorm(q_pos, self.gamma_pos, self.beta_pos, eps=1e-5)
        rms_neg = np.sqrt(np.mean(q_neg ** 2, axis=-1, keepdims=True) + self.eps)
        q_tilde_neg = self.gamma_neg * (q_neg / rms_neg)
        if beta_neg_override is not None:
            q_tilde_neg = q_tilde_neg + beta_neg_override

        h_t = np.concatenate([e_t, o_t], axis=-1)
        h_bar_sym = np.concatenate([e_bar + o_bar, np.abs(e_bar - o_bar)], axis=-1)

        gm = self.gamma_min
        g_pos = gm + (1.0 - gm) * _sigmoid(h_t @ self.w_gp.T + self.b_gp)
        g_neg = gm + (1.0 - gm) * _sigmoid(h_bar_sym @ self.w_gn.T + self.b_gn)

        z_pos = g_pos * q_tilde_pos
        z_neg = g_neg * q_tilde_neg

        delta_l = self.alpha * (z_pos @ self.w_plus.T + self.b_plus)
        logits = h_t @ self.w_base.T + self.b_base + delta_l
        s_t = np.concatenate([h_t, z_neg], axis=-1) @ self.w_s + self.b_s

        return {
            "q_pos": q_pos,
            "q_neg": q_neg,
            "q_tilde_pos": q_tilde_pos,
            "q_tilde_neg": q_tilde_neg,
            "g_pos": g_pos,
            "g_neg": g_neg,
            "z_pos": z_pos,
            "z_neg": z_neg,
            "delta_l": delta_l,
            "logits": logits,
            "s_t": s_t,
        }


def verify_algebraic_identities(tol: float = 1e-7) -> Dict[str, float]:
    """Verify exact symmetry, self-annihilation, and sign-reversal identities."""
    model = NumpyDSABilinear(d=24, p=12, r=8, gamma_min=0.5, seed=2026)
    rng = np.random.default_rng(17)

    max_qpos_sym_err = 0.0
    max_qneg_self_err = 0.0
    max_qneg_anti_err = 0.0
    max_qtneg_self_err = 0.0
    max_qtneg_anti_err = 0.0
    max_zneg_self_err = 0.0
    max_zneg_anti_err = 0.0

    for _ in range(32):
        h_ctx = rng.normal(0.0, 1.0, size=(24,))
        h_cur = rng.normal(0.0, 1.0, size=(24,))
        e_t, o_t, e_bar, o_bar = model.project_branches(h_ctx, h_cur)

        fwd = model.forward_from_branches(e_t, o_t, e_bar, o_bar)
        swapped = model.forward_from_branches(e_t, o_t, o_bar, e_bar)
        diag = model.forward_from_branches(e_t, o_t, e_bar, e_bar)

        max_qpos_sym_err = max(max_qpos_sym_err, float(np.max(np.abs(fwd["q_pos"] - swapped["q_pos"]))))
        max_qneg_self_err = max(max_qneg_self_err, float(np.max(np.abs(diag["q_neg"]))))
        max_qneg_anti_err = max(max_qneg_anti_err, float(np.max(np.abs(swapped["q_neg"] + fwd["q_neg"]))))
        max_qtneg_self_err = max(max_qtneg_self_err, float(np.max(np.abs(diag["q_tilde_neg"]))))
        max_qtneg_anti_err = max(
            max_qtneg_anti_err, float(np.max(np.abs(swapped["q_tilde_neg"] + fwd["q_tilde_neg"])))
        )
        max_zneg_self_err = max(max_zneg_self_err, float(np.max(np.abs(diag["z_neg"]))))
        max_zneg_anti_err = max(max_zneg_anti_err, float(np.max(np.abs(swapped["z_neg"] + fwd["z_neg"]))))

    # Negative control: non-zero beta_- violates self-annihilation & sign-reversal
    bad_beta = np.full((model.r,), 0.25)
    e_t, o_t, e_bar, o_bar = model.project_branches(rng.normal(size=(24,)), rng.normal(size=(24,)))
    bad_diag = model.forward_from_branches(e_t, o_t, e_bar, e_bar, beta_neg_override=bad_beta)
    neg_ctrl_violation = float(np.max(np.abs(bad_diag["z_neg"])))
    if neg_ctrl_violation < 0.05:
        raise AssertionError("Negative control failed: non-zero beta_- should break self-annihilation")

    errs = {
        "q_pos_exchange_err": max_qpos_sym_err,
        "q_neg_self_err": max_qneg_self_err,
        "q_neg_antisym_err": max_qneg_anti_err,
        "q_tilde_neg_self_err": max_qtneg_self_err,
        "q_tilde_neg_antisym_err": max_qtneg_anti_err,
        "z_neg_self_err": max_zneg_self_err,
        "z_neg_antisym_err": max_zneg_anti_err,
        "negative_control_nonzero_beta_violation": neg_ctrl_violation,
    }
    for k, v in errs.items():
        if k == "negative_control_nonzero_beta_violation":
            continue
        if not np.isfinite(v) or v >= tol:
            raise AssertionError(f"Algebraic identity {k} failed: {v} >= {tol}")
    return errs


def _finite_diff_jacobian_uv(
    model: NumpyDSABilinear,
    e_t: np.ndarray,
    o_t: np.ndarray,
    e_bar: np.ndarray,
    o_bar: np.ndarray,
    key: str,
    eps: float = 1e-6,
) -> np.ndarray:
    """Central finite-difference Jacobian d(output[key]) / d(vec(U, V)), shape [r, 2*r*p]."""
    u0 = model.u.copy()
    v0 = model.v.copy()
    theta0 = np.concatenate([u0.ravel(), v0.ravel()])
    n_uv = len(theta0)
    r = model.r
    jac = np.empty((r, n_uv), dtype=np.float64)
    split_idx = u0.size

    for j in range(n_uv):
        tp = theta0.copy()
        tm = theta0.copy()
        tp[j] += eps
        tm[j] -= eps
        out_p = model.forward_from_branches(
            e_t, o_t, e_bar, o_bar,
            u_mat=tp[:split_idx].reshape(u0.shape),
            v_mat=tp[split_idx:].reshape(v0.shape),
        )[key]
        out_m = model.forward_from_branches(
            e_t, o_t, e_bar, o_bar,
            u_mat=tm[:split_idx].reshape(u0.shape),
            v_mat=tm[split_idx:].reshape(v0.shape),
        )[key]
        jac[:, j] = (out_p - out_m) / (2.0 * eps)
    return jac


def verify_proposition_bounds() -> Dict[str, float]:
    """Verify Proposition parts (a), (b), and (c)(i)-(iii) via SVD & central FD Jacobians."""
    rng = np.random.default_rng(71)
    max_diag_jac_err = 0.0
    min_part_a_margin = float("inf")
    min_part_b_margin = float("inf")
    min_part_b_contraction_margin = float("inf")
    min_c_i_margin = float("inf")
    min_c_ii_smin_margin = float("inf")
    min_c_ii_frob_margin = float("inf")
    min_c_iii_row_margin = float("inf")

    for gamma_min in (0.25, 0.5, 0.75):
        model = NumpyDSABilinear(d=16, p=8, r=5, c=7, gamma_min=gamma_min, alpha=0.1, seed=83)
        sigma_w_plus = float(np.linalg.svd(model.w_plus, compute_uv=False)[0])
        bound_b = model.alpha * sigma_w_plus * (
            np.sqrt(model.r) * float(np.max(np.abs(model.gamma_pos)))
            + float(np.linalg.norm(model.beta_pos))
        ) + model.alpha * float(np.linalg.norm(model.b_plus))

        for sample_i in range(4):
            h_ctx = rng.normal(0.0, 2.0, size=(model.d,))
            h_cur = rng.normal(0.0, 2.0, size=(model.d,))
            e_t, o_t, e_bar, o_bar = model.project_branches(h_ctx, h_cur)
            fwd = model.forward_from_branches(e_t, o_t, e_bar, o_bar)

            # Part (a): Strict gate floor gamma_min < g_{t,j} < 1
            for g_name in ("g_pos", "g_neg"):
                g = fwd[g_name]
                if not ((g > gamma_min).all() and (g < 1.0).all()):
                    raise AssertionError(f"Part (a) violated on {g_name}: {g}")
                min_part_a_margin = min(
                    min_part_a_margin,
                    float(np.min(g - gamma_min)),
                    float(np.min(1.0 - g)),
                )

            # Part (b): Bounded logit correction & gate-variation contraction
            dl_norm = float(np.linalg.norm(fwd["delta_l"]))
            margin_b = bound_b - dl_norm
            if margin_b < -1e-12:
                raise AssertionError(f"Part (b) logit bound violated: {dl_norm} > {bound_b}")
            min_part_b_margin = min(min_part_b_margin, margin_b)

            # Gate-variation contraction holding q_tilde_pos fixed
            h_ctx2 = rng.normal(0.0, 3.0, size=(model.d,))
            h_cur2 = rng.normal(0.0, 3.0, size=(model.d,))
            e_t2, o_t2, _, _ = model.project_branches(h_ctx2, h_cur2)
            h_t2 = np.concatenate([e_t2, o_t2], axis=-1)
            g_pos2 = gamma_min + (1.0 - gamma_min) * _sigmoid(h_t2 @ model.w_gp.T + model.b_gp)
            dl1 = model.alpha * ((fwd["g_pos"] * fwd["q_tilde_pos"]) @ model.w_plus.T + model.b_plus)
            dl2 = model.alpha * ((g_pos2 * fwd["q_tilde_pos"]) @ model.w_plus.T + model.b_plus)
            lhs_contr = float(np.linalg.norm(dl1 - dl2))
            rhs_contr = (1.0 - gamma_min) * model.alpha * sigma_w_plus * float(
                np.linalg.norm(fwd["q_tilde_pos"])
            )
            margin_contr = rhs_contr - lhs_contr
            if margin_contr < -1e-12:
                raise AssertionError(f"Part (b) contraction violated: {lhs_contr} > {rhs_contr}")
            min_part_b_contraction_margin = min(min_part_b_contraction_margin, margin_contr)

            # Part (c)(i)-(iii): Finite-difference Jacobians for BOTH z_pos and z_neg
            if sample_i < 2:
                for z_key, q_key, g_key in (
                    ("z_pos", "q_tilde_pos", "g_pos"),
                    ("z_neg", "q_tilde_neg", "g_neg"),
                ):
                    j_z = _finite_diff_jacobian_uv(model, e_t, o_t, e_bar, o_bar, z_key)
                    j_q = _finite_diff_jacobian_uv(model, e_t, o_t, e_bar, o_bar, q_key)
                    g_vec = fwd[g_key]

                    diag_err = float(np.max(np.abs(j_z - (g_vec[:, None] * j_q))))
                    max_diag_jac_err = max(max_diag_jac_err, diag_err)
                    if diag_err >= 1e-7:
                        raise AssertionError(f"J_UV(z) != diag(g)*J_UV(q_tilde): err={diag_err}")

                    smin_jq = float(np.linalg.svd(j_q, compute_uv=False)[-1])
                    smin_jz = float(np.linalg.svd(j_z, compute_uv=False)[-1])
                    frob_jq = float(np.linalg.norm(j_q, ord="fro"))
                    frob_jz = float(np.linalg.norm(j_z, ord="fro"))

                    # (c)(ii)
                    m_smin = smin_jz - gamma_min * smin_jq
                    m_frob = frob_jz - gamma_min * frob_jq
                    if m_smin < -1e-10 or m_frob < -1e-10:
                        raise AssertionError(f"Part (c)(ii) violated on {z_key}: {m_smin}, {m_frob}")
                    min_c_ii_smin_margin = min(min_c_ii_smin_margin, m_smin)
                    min_c_ii_frob_margin = min(min_c_ii_frob_margin, m_frob)

                    # (c)(i)
                    for _ in range(5):
                        v = rng.normal(0.0, 1.0, size=(model.r,))
                        lhs_i = float(np.linalg.norm(j_z.T @ v))
                        rhs_i = gamma_min * smin_jq * float(np.linalg.norm(v))
                        m_i = lhs_i - rhs_i
                        if m_i < -1e-10:
                            raise AssertionError(f"Part (c)(i) violated on {z_key}: {lhs_i} < {rhs_i}")
                        min_c_i_margin = min(min_c_i_margin, m_i)

                    # (c)(iii)
                    for j_idx in range(model.r):
                        row_jz = float(np.linalg.norm(j_z[j_idx]))
                        row_jq = float(np.linalg.norm(j_q[j_idx]))
                        if abs(row_jz - g_vec[j_idx] * row_jq) >= 1e-7:
                            raise AssertionError("Row-wise identity ||J(z_j)|| == g_j ||J(q_j)|| failed")
                        m_iii = row_jz - gamma_min * row_jq
                        if m_iii < -1e-10:
                            raise AssertionError(f"Part (c)(iii) violated at row {j_idx}: {m_iii}")
                        min_c_iii_row_margin = min(min_c_iii_row_margin, m_iii)

    return {
        "max_diag_jacobian_err": max_diag_jac_err,
        "min_part_a_floor_margin": min_part_a_margin,
        "min_part_b_logit_margin": min_part_b_margin,
        "min_part_b_contraction_margin": min_part_b_contraction_margin,
        "min_c_i_grad_margin": min_c_i_margin,
        "min_c_ii_smin_margin": min_c_ii_smin_margin,
        "min_c_ii_frob_margin": min_c_ii_frob_margin,
        "min_c_iii_row_margin": min_c_iii_row_margin,
    }


def verify_dialogue_clustered_bootstrap() -> Dict[str, object]:
    """Verify 1,000-replicate dialogue-clustered bootstrap CIs (synthetic + saved .npz if present)."""
    rng = np.random.default_rng(97)
    n_dlgs = 60
    dialog_ids: List[str] = []
    y_true: List[int] = []
    y_pred_a: List[int] = []
    y_pred_b: List[int] = []
    eval_mask: List[bool] = []
    shift_true: List[int] = []
    shift_pred_a: List[int] = []
    shift_pred_b: List[int] = []
    shift_valid: List[bool] = []

    for d in range(n_dlgs):
        length = int(rng.integers(5, 13))
        prev_y = -1
        for t in range(length):
            dialog_ids.append(f"dlg_{d}")
            yt = int(rng.integers(0, 7))
            y_true.append(yt)
            eval_mask.append(True)
            sv = t > 0
            shift_valid.append(sv)
            st = int(sv and (yt != prev_y))
            shift_true.append(st)
            prev_y = yt

            y_pred_a.append(yt if rng.random() < 0.72 else int(rng.integers(0, 7)))
            y_pred_b.append(yt if rng.random() < 0.58 else int(rng.integers(0, 7)))
            shift_pred_a.append(st if rng.random() < 0.75 else 1 - st)
            shift_pred_b.append(st if rng.random() < 0.60 else 1 - st)

    yt_arr = np.asarray(y_true, dtype=np.int64)
    em_arr = np.asarray(eval_mask, dtype=bool)
    st_arr = np.asarray(shift_true, dtype=np.int64)
    sv_arr = np.asarray(shift_valid, dtype=bool)
    pa_arr = np.asarray(y_pred_a, dtype=np.int64)
    spa_arr = np.asarray(shift_pred_a, dtype=np.int64)
    pb_arr = np.asarray(y_pred_b, dtype=np.int64)
    spb_arr = np.asarray(shift_pred_b, dtype=np.int64)

    def _macro_fn(b_idx: np.ndarray) -> float:
        m = compute_erc_metrics(
            yt_arr[b_idx],
            pa_arr[b_idx],
            em_arr[b_idx],
            st_arr[b_idx],
            spa_arr[b_idx],
            sv_arr[b_idx],
        )
        return float(m["macro_f1"])

    single_ci = dialogue_clustered_bootstrap_ci(dialog_ids, _macro_fn, n_reps=1000, seed=202612)
    paired_ci = dialogue_clustered_paired_ci(
        dialog_ids=dialog_ids,
        y_true=yt_arr,
        eval_mask=em_arr,
        shift_true=st_arr,
        shift_valid=sv_arr,
        preds_a_by_seed=[(pa_arr, spa_arr)],
        preds_b_by_seed=[(pb_arr, spb_arr)],
        metric="macro_f1",
        n_reps=1000,
        seed=202612,
    )
    if not (single_ci["ci95_low"] <= single_ci["point"] <= single_ci["ci95_high"]):
        raise AssertionError(f"Single bootstrap CI invalid: {single_ci}")
    if not (paired_ci["ci95_low"] <= paired_ci["point"] <= paired_ci["ci95_high"]):
        raise AssertionError(f"Paired bootstrap CI invalid: {paired_ci}")
    if single_ci["n_reps"] != 1000 or single_ci["n_dialogues"] != n_dlgs:
        raise AssertionError(f"Bootstrap metadata mismatch: {single_ci}")

    # Check saved raw .npz files if present (deterministic slice of up to 4 files across corpora/protocols)
    raw_dir = PROJECT_ROOT / "results" / "raw"
    checked_npz: List[Dict[str, object]] = []
    if raw_dir.is_dir():
        all_npz = sorted(raw_dir.rglob("*.npz"))
        if all_npz:
            pick_idx = np.unique(
                np.linspace(0, len(all_npz) - 1, num=min(4, len(all_npz)), dtype=int)
            )
            sample_paths = [all_npz[int(i)] for i in pick_idx]
            for npz_path in sample_paths:
                with np.load(npz_path, allow_pickle=False) as z:
                    req = (
                        "y_true",
                        "y_pred",
                        "eval_mask",
                        "shift_true",
                        "shift_pred",
                        "shift_valid",
                        "dialog_ids",
                    )
                    for k in req:
                        if k not in z:
                            raise KeyError(f"Missing key {k!r} in {npz_path}")
                    yt_n = np.asarray(z["y_true"], dtype=np.int64)
                    yp_n = np.asarray(z["y_pred"], dtype=np.int64)
                    em_n = np.asarray(z["eval_mask"], dtype=bool)
                    st_n = np.asarray(z["shift_true"], dtype=np.int64)
                    sp_n = np.asarray(z["shift_pred"], dtype=np.int64)
                    sv_n = np.asarray(z["shift_valid"], dtype=bool)
                    dids_n = np.asarray(z["dialog_ids"], dtype=str)

                    m_npz = compute_erc_metrics(yt_n, yp_n, em_n, st_n, sp_n, sv_n)

                    def _npz_macro_fn(
                        b_idx: np.ndarray,
                        _yt: np.ndarray = yt_n,
                        _yp: np.ndarray = yp_n,
                        _em: np.ndarray = em_n,
                        _st: np.ndarray = st_n,
                        _sp: np.ndarray = sp_n,
                        _sv: np.ndarray = sv_n,
                    ) -> float:
                        m_b = compute_erc_metrics(
                            _yt[b_idx],
                            _yp[b_idx],
                            _em[b_idx],
                            _st[b_idx],
                            _sp[b_idx],
                            _sv[b_idx],
                        )
                        return float(m_b["macro_f1"])

                    npz_ci = dialogue_clustered_bootstrap_ci(
                        dids_n, _npz_macro_fn, n_reps=200, seed=202612
                    )
                    if not (npz_ci["ci95_low"] <= npz_ci["point"] <= npz_ci["ci95_high"]):
                        raise AssertionError(f"Bootstrap CI invalid on {npz_path.name}: {npz_ci}")

                    checked_npz.append(
                        {
                            "file": npz_path.relative_to(raw_dir).as_posix(),
                            "macro_f1": round(float(m_npz["macro_f1"]), 4),
                            "shift_f1": round(float(m_npz["shift_f1"]), 4),
                            "ci95_low": round(float(npz_ci["ci95_low"]), 4),
                            "ci95_high": round(float(npz_ci["ci95_high"]), 4),
                            "n_dialogues": int(npz_ci["n_dialogues"]),
                            "n_reps": int(npz_ci["n_reps"]),
                        }
                    )

    return {
        "synthetic_single_ci": single_ci,
        "synthetic_paired_ci": paired_ci,
        "checked_raw_npz_files": checked_npz,
    }


def _run_corpus_tfidf_probe(corpus: str, max_train_turns: int = 15000) -> Dict[str, object]:
    """Deterministic CPU TF-IDF + Ridge / LogisticRegression / MLP probe on dev & test turns."""
    t0 = time.perf_counter()
    tr = load_corpus_split(corpus, "train", DATA_ROOT_DEFAULT)
    dv = load_corpus_split(corpus, "dev", DATA_ROOT_DEFAULT)
    te = load_corpus_split(corpus, "test", DATA_ROOT_DEFAULT)

    tr_valid = [r for r in tr if r.eval_mask]
    if len(tr_valid) > max_train_turns:
        tr_valid = tr_valid[:max_train_turns]

    vec_ctx = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), sublinear_tf=True)
    vec_cur = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), sublinear_tf=True)

    from scipy.sparse import hstack

    x_tr = hstack([
        vec_ctx.fit_transform([r.context_text for r in tr_valid]),
        vec_cur.fit_transform([r.current_text for r in tr_valid]),
    ])
    y_tr = np.asarray([r.label for r in tr_valid], dtype=np.int64)

    x_dv = hstack([
        vec_ctx.transform([r.context_text for r in dv]),
        vec_cur.transform([r.current_text for r in dv]),
    ])
    x_te = hstack([
        vec_ctx.transform([r.context_text for r in te]),
        vec_cur.transform([r.current_text for r in te]),
    ])

    y_dv = np.asarray([r.label for r in dv], dtype=np.int64)
    em_dv = np.asarray([r.eval_mask for r in dv], dtype=bool)
    st_dv = np.asarray([r.shift_label for r in dv], dtype=np.int64)
    sv_dv = np.asarray([r.shift_valid for r in dv], dtype=bool)

    y_te = np.asarray([r.label for r in te], dtype=np.int64)
    em_te = np.asarray([r.eval_mask for r in te], dtype=bool)
    st_te = np.asarray([r.shift_label for r in te], dtype=np.int64)
    sv_te = np.asarray([r.shift_valid for r in te], dtype=bool)

    # Shift binary probes on valid shift turns from train slice
    tr_shift_rows = [r for r in tr[:max_train_turns] if r.shift_valid]
    if not tr_shift_rows:
        raise ValueError(f"No valid shift training rows for {corpus}")
    x_tr_sh = hstack([
        vec_ctx.transform([r.context_text for r in tr_shift_rows]),
        vec_cur.transform([r.current_text for r in tr_shift_rows]),
    ])
    y_tr_sh = np.asarray([r.shift_label for r in tr_shift_rows], dtype=np.int64)

    results: Dict[str, object] = {
        "corpus": corpus,
        "train_turns_used": len(tr_valid),
        "dev_eval_turns": int(np.sum(em_dv)),
        "test_eval_turns": int(np.sum(em_te)),
    }

    # 1) RidgeClassifier
    ridge_emo = RidgeClassifier(alpha=1.0, class_weight="balanced", random_state=17)
    ridge_emo.fit(x_tr, y_tr)
    ridge_sh = RidgeClassifier(alpha=1.0, class_weight="balanced", random_state=17)
    ridge_sh.fit(x_tr_sh, y_tr_sh)
    results["ridge"] = {
        "dev": compute_erc_metrics(y_dv, ridge_emo.predict(x_dv), em_dv, st_dv, ridge_sh.predict(x_dv), sv_dv),
        "test": compute_erc_metrics(y_te, ridge_emo.predict(x_te), em_te, st_te, ridge_sh.predict(x_te), sv_te),
    }

    # 2) LogisticRegression
    logreg_emo = LogisticRegression(max_iter=300, C=1.0, class_weight="balanced", random_state=17)
    logreg_emo.fit(x_tr, y_tr)
    logreg_sh = LogisticRegression(max_iter=300, C=1.0, class_weight="balanced", random_state=17)
    logreg_sh.fit(x_tr_sh, y_tr_sh)
    results["logreg"] = {
        "dev": compute_erc_metrics(y_dv, logreg_emo.predict(x_dv), em_dv, st_dv, logreg_sh.predict(x_dv), sv_dv),
        "test": compute_erc_metrics(y_te, logreg_emo.predict(x_te), em_te, st_te, logreg_sh.predict(x_te), sv_te),
    }

    # 3) MLPClassifier on SVD-128 features
    svd = TruncatedSVD(n_components=128, random_state=17)
    z_tr = svd.fit_transform(x_tr)
    z_dv = svd.transform(x_dv)
    z_te = svd.transform(x_te)
    z_tr_sh = svd.transform(x_tr_sh)

    mlp_emo = MLPClassifier(hidden_layer_sizes=(128,), max_iter=80, n_iter_no_change=5, early_stopping=True, random_state=17)
    mlp_emo.fit(z_tr, y_tr)
    mlp_sh = MLPClassifier(hidden_layer_sizes=(64,), max_iter=80, n_iter_no_change=5, early_stopping=True, random_state=17)
    mlp_sh.fit(z_tr_sh, y_tr_sh)
    results["mlp_svd128"] = {
        "dev": compute_erc_metrics(y_dv, mlp_emo.predict(z_dv), em_dv, st_dv, mlp_sh.predict(z_dv), sv_dv),
        "test": compute_erc_metrics(y_te, mlp_emo.predict(z_te), em_te, st_te, mlp_sh.predict(z_te), sv_te),
    }

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pure CPU algebraic, Jacobian, bootstrap, and sklearn probe verifier."
    )
    parser.add_argument(
        "--skip-probes",
        action="store_true",
        help="Skip CPU TF-IDF sklearn probes on data/ (for standalone code.zip environments).",
    )
    args = parser.parse_args()

    _assert_no_torch()
    t0 = time.perf_counter()

    alg = verify_algebraic_identities(tol=1e-7)
    prop = verify_proposition_bounds()
    boot = verify_dialogue_clustered_bootstrap()

    if args.skip_probes:
        probes_summary: object = "SKIPPED (--skip-probes)"
    else:
        meld_probe = _run_corpus_tfidf_probe("meld", max_train_turns=9989)
        dd_probe = _run_corpus_tfidf_probe("dailydialog", max_train_turns=15000)
        probes_summary = {
            "meld": {
                k: {
                    sp: {
                        "macro_f1": round(meld_probe[k][sp]["macro_f1"], 4),
                        "weighted_f1": round(meld_probe[k][sp]["weighted_f1"], 4),
                        "shift_f1": round(meld_probe[k][sp]["shift_f1"], 4),
                    }
                    for sp in ("dev", "test")
                }
                for k in ("ridge", "logreg", "mlp_svd128")
            },
            "dailydialog": {
                k: {
                    sp: {
                        "macro_f1": round(dd_probe[k][sp]["macro_f1"], 4),
                        "weighted_f1": round(dd_probe[k][sp]["weighted_f1"], 4),
                        "shift_f1": round(dd_probe[k][sp]["shift_f1"], 4),
                    }
                    for sp in ("dev", "test")
                }
                for k in ("ridge", "logreg", "mlp_svd128")
            },
        }

    _assert_no_torch()
    report = {
        "torch_imported": "torch" in sys.modules,
        "skip_probes": bool(args.skip_probes),
        "algebraic_identities": alg,
        "proposition_verification": prop,
        "dialogue_clustered_bootstrap": boot,
        "cpu_sklearn_probes": probes_summary,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "status": "PASS",
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
