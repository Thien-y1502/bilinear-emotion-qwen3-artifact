"""Black-box acceptance tests for M2 models, algebraic identities, Proposition bounds,
causal invariance, masked losses/metrics, CachedSplit contracts, and src/ AST hygiene.
"""
from __future__ import annotations

import ast
import copy
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets_erc import (  # noqa: E402
    MELD_TO_5CLASS_INDICES,
    SHARED_5CLASS_NAMES,
    TurnRecord,
)
from src.losses_metrics import (  # noqa: E402
    dialogue_clustered_bootstrap_ci,
    evaluate_aligned_5class,
    masked_shift_bce_loss,
    masked_supcon_loss,
    masked_weighted_ce_loss,
)
from src.models_dsa import (  # noqa: E402
    ALL_MODEL_NAMES,
    DSABilinearHead,
    build_dsa_model,
    count_parameters,
    verify_d1024_parameter_counts,
)
from src.train_eval import (  # noqa: E402
    CachedSplit,
    forward_head_cached,
    gather_causal_windows,
    load_cached_split,
    records_to_metadata_arrays,
    save_cached_split,
)

EXPECTED_COUNTS_D1024: List[Tuple[str, int, int]] = [
    ("additive_128", 267_528, 128),
    ("concat_288_nomult", 277_103, 288),
    ("bilinear_nogate", 277_583, 288),
    ("bilinear_gated", 285_807, 288),
    ("dsa_bilinear", 294_063, 320),
    ("bigru_context", 293_103, 288),
    ("graphattn_context", 276_975, 288),
]


@pytest.mark.parametrize(
    "model_name,expected_params,expected_feat_dim",
    EXPECTED_COUNTS_D1024,
    ids=[m for m, _, _ in EXPECTED_COUNTS_D1024],
)
def test_exact_parameter_counts_d1024_and_d768_construction(
    model_name: str,
    expected_params: int,
    expected_feat_dim: int,
) -> None:
    """Verify exact parameter counts at d=1024 and clean forward construction at d=768."""
    m1024 = build_dsa_model(model_name, dim=1024, proj=128, rank=32, num_classes=7, gamma_min=0.5)
    assert count_parameters(m1024, trainable_only=True) == expected_params
    assert count_parameters(m1024, trainable_only=False) == expected_params
    assert m1024.feat_dim == expected_feat_dim

    m768 = build_dsa_model(model_name, dim=768, proj=128, rank=32, num_classes=7, gamma_min=0.5)
    assert count_parameters(m768, trainable_only=True) > 0
    assert m768.feat_dim == expected_feat_dim

    torch.manual_seed(17)
    bsz = 4
    if getattr(m768, "is_context_model", False):
        h_seq = torch.randn(bsz, 5, 768)
        seq_mask = torch.tensor(
            [
                [True, True, False, False, False],
                [True, True, True, False, False],
                [True, True, True, True, True],
                [True, False, False, False, False],
            ],
            dtype=torch.bool,
        )
        seq_spk = torch.tensor(
            [
                [0, 1, 0, 0, 0],
                [1, 1, 0, 0, 0],
                [0, 1, 0, 1, 0],
                [2, 0, 0, 0, 0],
            ],
            dtype=torch.long,
        )
        logits, shift_logits, feat = m768(h_seq, seq_mask, seq_speakers=seq_spk)
    else:
        h_ctx = torch.randn(bsz, 768)
        h_cur = torch.randn(bsz, 768)
        logits, shift_logits, feat = m768(h_ctx, h_cur)

    assert logits.shape == (bsz, 7)
    assert shift_logits.shape == (bsz,)
    assert feat.shape == (bsz, expected_feat_dim)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(shift_logits).all()
    assert torch.isfinite(feat).all()


def test_verify_d1024_and_invalid_model_errors() -> None:
    counts = verify_d1024_parameter_counts()
    assert counts == {m: p for m, p, _ in EXPECTED_COUNTS_D1024}
    assert set(counts.keys()) == set(ALL_MODEL_NAMES)

    with pytest.raises(ValueError):
        build_dsa_model("nonexistent_model", dim=1024)
    with pytest.raises(ValueError):
        DSABilinearHead(dim=1024, gamma_min=-0.01)
    with pytest.raises(ValueError):
        DSABilinearHead(dim=1024, gamma_min=1.01)


def _make_nontrivial_dsa_head(
    dim: int = 32,
    proj: int = 16,
    rank: int = 8,
    gamma_min: float = 0.5,
    seed: int = 2026,
) -> DSABilinearHead:
    torch.manual_seed(seed)
    head = DSABilinearHead(dim=dim, proj=proj, rank=rank, num_classes=7, gamma_min=gamma_min, alpha=0.1)
    with torch.no_grad():
        # Deliberately give distinct LN_e != LN_o, non-unit rms_neg_gamma, and non-zero biases
        head.e_norm.weight.uniform_(0.7, 1.3)
        head.e_norm.bias.normal_(0.0, 0.2)
        head.o_norm.weight.uniform_(0.7, 1.3)
        head.o_norm.bias.normal_(0.0, 0.2)
        head.ln_pos.weight.uniform_(0.8, 1.2)
        head.ln_pos.bias.normal_(0.0, 0.1)
        head.rms_neg_gamma.uniform_(0.7, 1.4)
        head.gate_pos.bias.normal_(0.0, 0.3)
        head.gate_neg.bias.normal_(0.0, 0.3)
        head.inter_cls.bias.normal_(0.0, 0.05)
    return head.double()


def _dsa_from_normalized_branches(
    head: DSABilinearHead,
    e_t: torch.Tensor,
    o_t: torch.Tensor,
    e_bar: torch.Tensor,
    o_bar: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    u_e = head.u(e_bar)
    v_o = head.v(o_bar)
    v_e = head.v(e_bar)
    u_o = head.u(o_bar)

    q_pos = 0.5 * (u_e * v_o + v_e * u_o)
    q_neg = 0.5 * (u_e * v_o - v_e * u_o)
    q_tilde_pos = head.ln_pos(q_pos)
    rms_neg = torch.sqrt((q_neg * q_neg).mean(dim=-1, keepdim=True) + head.eps)
    q_tilde_neg = head.rms_neg_gamma * (q_neg / rms_neg)

    h_t = torch.cat([e_t, o_t], dim=-1)
    h_bar_sym = torch.cat([e_bar + o_bar, torch.abs(e_bar - o_bar)], dim=-1)
    gm = head.gamma_min
    g_pos = gm + (1.0 - gm) * torch.sigmoid(head.gate_pos(h_t))
    g_neg = gm + (1.0 - gm) * torch.sigmoid(head.gate_neg(h_bar_sym))

    z_pos = g_pos * q_tilde_pos
    z_neg = g_neg * q_tilde_neg
    delta_l = head.alpha * head.inter_cls(z_pos)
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
    }


def test_dsa_bilinear_algebraic_identities_with_distinct_ln_and_branches() -> None:
    """Verify q_pos symmetry, q_neg & z_neg self-annihilation and antisymmetry to < 1e-6
    even when LN_e != LN_o and e_t != o_t (normalized (e_bar, o_bar) swap), plus public forward path.
    """
    head = _make_nontrivial_dsa_head(dim=32, proj=16, rank=8, gamma_min=0.5, seed=71)
    head.eval()

    # Confirm LN_e != LN_o
    assert not torch.allclose(head.e_norm.weight, head.o_norm.weight)
    assert not torch.allclose(head.e_norm.bias, head.o_norm.bias)

    torch.manual_seed(101)
    h_ctx = torch.randn(16, 32, dtype=torch.float64)
    h_cur = torch.randn(16, 32, dtype=torch.float64)

    with torch.no_grad():
        e_t = head.e_proj(h_ctx)
        o_t = head.o_proj(h_cur)
        assert not torch.allclose(e_t, o_t)

        e_ln = head.e_norm(e_t)
        o_ln = head.o_norm(o_t)
        e_bar = e_ln / e_ln.norm(dim=-1, keepdim=True).clamp_min(head.eps)
        o_bar = o_ln / o_ln.norm(dim=-1, keepdim=True).clamp_min(head.eps)

        fwd = _dsa_from_normalized_branches(head, e_t, o_t, e_bar, o_bar)
        swapped = _dsa_from_normalized_branches(head, e_t, o_t, o_bar, e_bar)
        diag = _dsa_from_normalized_branches(head, e_t, o_t, e_bar, e_bar)

    assert (fwd["q_pos"] - swapped["q_pos"]).abs().max().item() < 1e-6
    assert diag["q_neg"].abs().max().item() < 1e-6
    assert diag["z_neg"].abs().max().item() < 1e-6
    assert (swapped["q_neg"] + fwd["q_neg"]).abs().max().item() < 1e-6
    assert (swapped["z_neg"] + fwd["z_neg"]).abs().max().item() < 1e-6

    # Also check public forward() end-to-end when branches share projection & norm weights
    shared_head = copy.deepcopy(head)
    with torch.no_grad():
        shared_head.o_proj.load_state_dict(shared_head.e_proj.state_dict())
        shared_head.o_norm.load_state_dict(shared_head.e_norm.state_dict())
        _, _, _, aux_fwd = shared_head(h_ctx, h_cur, return_aux=True)
        _, _, _, aux_swp = shared_head(h_cur, h_ctx, return_aux=True)
        _, _, _, aux_diag = shared_head(h_ctx, h_ctx, return_aux=True)

    assert (aux_fwd["q_pos"] - aux_swp["q_pos"]).abs().max().item() < 1e-6
    assert aux_diag["q_neg"].abs().max().item() < 1e-6
    assert aux_diag["z_neg"].abs().max().item() < 1e-6
    assert (aux_swp["z_neg"] + aux_fwd["z_neg"]).abs().max().item() < 1e-6


@pytest.mark.parametrize("gamma_min", [0.25, 0.5, 0.75])
def test_proposition_numerical_verification_with_autograd_jacobians(gamma_min: float) -> None:
    """Verify Proposition (a), (b), and (c)(i)-(iii) using PyTorch autograd Jacobians wrt (U, V)."""
    head = _make_nontrivial_dsa_head(dim=12, proj=8, rank=4, gamma_min=gamma_min, seed=83)
    head.eval()

    torch.manual_seed(97)
    h_ctx = torch.randn(2, 12, dtype=torch.float64) * 2.0
    h_cur = torch.randn(2, 12, dtype=torch.float64) * 2.0

    _, _, _, aux = head(h_ctx, h_cur, return_aux=True)

    # (a) Strict gate floor: gamma_min < g_{t,j} < 1
    for g_key in ("g_pos", "g_neg"):
        g = aux[g_key]
        assert (g > gamma_min).all(), f"{g_key} violated lower floor {gamma_min}"
        assert (g < 1.0).all(), f"{g_key} violated upper bound 1.0"

    # (b) Bounded logit correction & (1 - gamma_min) gate-variation contraction
    w_plus = head.inter_cls.weight
    b_plus = head.inter_cls.bias
    gamma_plus = head.ln_pos.weight
    beta_plus = head.ln_pos.bias
    sigma_w_plus = float(torch.linalg.matrix_norm(w_plus, ord=2).item())
    bound_b = (
        head.alpha
        * sigma_w_plus
        * (np.sqrt(head.rank) * float(gamma_plus.abs().max().item()) + float(beta_plus.norm(2).item()))
        + head.alpha * float(b_plus.norm(2).item())
    )
    delta_l = head.alpha * head.inter_cls(aux["z_pos"])
    assert (delta_l.norm(dim=-1) <= bound_b + 1e-12).all()

    h_ctx2 = torch.randn(2, 12, dtype=torch.float64) * 3.0
    h_cur2 = torch.randn(2, 12, dtype=torch.float64) * 3.0
    _, _, _, aux2 = head(h_ctx2, h_cur2, return_aux=True)
    dl_g1 = head.alpha * head.inter_cls(aux["g_pos"] * aux["q_tilde_pos"])
    dl_g2 = head.alpha * head.inter_cls(aux2["g_pos"] * aux["q_tilde_pos"])
    lhs_contr = (dl_g1 - dl_g2).norm(dim=-1)
    rhs_contr = (1.0 - gamma_min) * head.alpha * sigma_w_plus * aux["q_tilde_pos"].norm(dim=-1)
    assert (lhs_contr <= rhs_contr + 1e-12).all()

    # (c)(i)-(iii) Autograd Jacobians wrt (U, V) for single sample turn
    x_ctx = h_ctx[0:1].detach()
    x_cur = h_cur[0:1].detach()
    with torch.no_grad():
        e_t = head.e_proj(x_ctx)
        o_t = head.o_proj(x_cur)
        e_ln = head.e_norm(e_t)
        o_ln = head.o_norm(o_t)
        e_bar = e_ln / e_ln.norm(dim=-1, keepdim=True).clamp_min(head.eps)
        o_bar = o_ln / o_ln.norm(dim=-1, keepdim=True).clamp_min(head.eps)
        h_t = torch.cat([e_t, o_t], dim=-1)
        h_bar_sym = torch.cat([e_bar + o_bar, torch.abs(e_bar - o_bar)], dim=-1)
        g_pos_fixed = (gamma_min + (1.0 - gamma_min) * torch.sigmoid(head.gate_pos(h_t))).squeeze(0)
        g_neg_fixed = (gamma_min + (1.0 - gamma_min) * torch.sigmoid(head.gate_neg(h_bar_sym))).squeeze(0)

    def _fn_pos_q(u_mat: torch.Tensor, v_mat: torch.Tensor) -> torch.Tensor:
        q_p = 0.5 * (F.linear(e_bar, u_mat) * F.linear(o_bar, v_mat) + F.linear(e_bar, v_mat) * F.linear(o_bar, u_mat))
        return F.layer_norm(q_p, (head.rank,), head.ln_pos.weight, head.ln_pos.bias, head.ln_pos.eps).squeeze(0)

    def _fn_pos_z(u_mat: torch.Tensor, v_mat: torch.Tensor) -> torch.Tensor:
        return g_pos_fixed * _fn_pos_q(u_mat, v_mat)

    def _fn_neg_q(u_mat: torch.Tensor, v_mat: torch.Tensor) -> torch.Tensor:
        q_n = 0.5 * (F.linear(e_bar, u_mat) * F.linear(o_bar, v_mat) - F.linear(e_bar, v_mat) * F.linear(o_bar, u_mat))
        rms = torch.sqrt((q_n * q_n).mean(dim=-1, keepdim=True) + head.eps)
        return (head.rms_neg_gamma * (q_n / rms)).squeeze(0)

    def _fn_neg_z(u_mat: torch.Tensor, v_mat: torch.Tensor) -> torch.Tensor:
        return g_neg_fixed * _fn_neg_q(u_mat, v_mat)

    u0 = head.u.weight.detach().clone().requires_grad_(True)
    v0 = head.v.weight.detach().clone().requires_grad_(True)

    for fn_z, fn_q, g_vec in (
        (_fn_pos_z, _fn_pos_q, g_pos_fixed),
        (_fn_neg_z, _fn_neg_q, g_neg_fixed),
    ):
        jz_u, jz_v = torch.autograd.functional.jacobian(fn_z, (u0, v0))
        jq_u, jq_v = torch.autograd.functional.jacobian(fn_q, (u0, v0))
        j_z = torch.cat([jz_u.reshape(head.rank, -1), jz_v.reshape(head.rank, -1)], dim=1)
        j_q = torch.cat([jq_u.reshape(head.rank, -1), jq_v.reshape(head.rank, -1)], dim=1)

        assert (j_z - torch.diag(g_vec) @ j_q).abs().max().item() < 1e-10

        smin_jq = float(torch.linalg.svdvals(j_q)[-1].item())
        smin_jz = float(torch.linalg.svdvals(j_z)[-1].item())
        frob_jq = float(torch.linalg.matrix_norm(j_q, ord="fro").item())
        frob_jz = float(torch.linalg.matrix_norm(j_z, ord="fro").item())

        # (c)(ii)
        assert smin_jz >= gamma_min * smin_jq - 1e-10
        assert frob_jz >= gamma_min * frob_jq - 1e-10

        # (c)(i)
        for seed_v in range(4):
            torch.manual_seed(seed_v + 300)
            v_up = torch.randn(head.rank, dtype=torch.float64)
            lhs_i = float((j_z.T @ v_up).norm(2).item())
            rhs_i = gamma_min * smin_jq * float(v_up.norm(2).item())
            assert lhs_i >= rhs_i - 1e-10

        # (c)(iii)
        for row_j in range(head.rank):
            nz = float(j_z[row_j].norm(2).item())
            nq = float(j_q[row_j].norm(2).item())
            assert abs(nz - float(g_vec[row_j].item()) * nq) < 1e-10
            assert nz >= gamma_min * nq - 1e-10


def _make_synthetic_cached_split(
    n_turns: int = 10,
    dim: int = 32,
    seed: int = 113,
) -> CachedSplit:
    rng = np.random.default_rng(seed)
    records: List[TurnRecord] = []
    # Single 10-turn dialogue so causal window reaches max length 9 at t=8, 9
    for t in range(n_turns):
        win_start = max(0, t - 8)
        records.append(
            TurnRecord(
                corpus="meld",
                split="test",
                dialog_id="syn_dlg_0",
                turn_idx=t,
                speaker=f"S{t % 3}",
                context_text="[NO_PREVIOUS_TURN]" if t == 0 else "prev",
                current_text=f"S{t % 3}: utt_{t}",
                label=t % 7,
                eval_mask=True,
                shift_label=int(t > 0),
                shift_valid=(t > 0),
                causal_ctx_indices=list(range(win_start, t + 1)),
                causal_ctx_speakers=[f"S{j % 3}" for j in range(win_start, t + 1)],
                label_5class=0,
                eval_mask_5class=True,
                shift_label_5class=0,
                shift_valid_5class=(t > 0),
            )
        )
    meta = records_to_metadata_arrays(records, max_window=9)
    h_ctx = torch.from_numpy(rng.normal(0.0, 1.0, size=(n_turns, dim)).astype(np.float16))
    h_cur = torch.from_numpy(rng.normal(0.0, 1.0, size=(n_turns, dim)).astype(np.float16))
    return CachedSplit(
        h_ctx=h_ctx,
        h_cur=h_cur,
        causal_ctx_idx=torch.from_numpy(meta["causal_ctx_idx"]),
        speaker_ids=torch.from_numpy(meta["speaker_ids"]),
        dialog_ids=meta["dialog_ids"],
        labels=torch.from_numpy(meta["labels"]),
        eval_mask=torch.from_numpy(meta["eval_mask"]),
        shift_labels=torch.from_numpy(meta["shift_labels"]),
        shift_valid=torch.from_numpy(meta["shift_valid"]),
        label_5class=torch.from_numpy(meta["label_5class"]),
        eval_mask_5class=torch.from_numpy(meta["eval_mask_5class"]),
        shift_label_5class=torch.from_numpy(meta["shift_label_5class"]),
        shift_valid_5class=torch.from_numpy(meta["shift_valid_5class"]),
    )


@pytest.mark.parametrize("model_name", ["bigru_context", "graphattn_context"])
def test_context_models_strict_causality_and_past_dependence(model_name: str) -> None:
    """Verify future turns have EXACT 0.0 effect on turn t, while past turn t-1 DOES affect turn t."""
    torch.manual_seed(17)
    dim = 32
    head = build_dsa_model(model_name, dim=dim, proj=16, rank=8, num_classes=7)
    head.eval()
    dev = torch.device("cpu")

    split_orig = _make_synthetic_cached_split(n_turns=10, dim=dim, seed=113)
    target_t = 5
    b_idx = torch.tensor([target_t], dtype=torch.long)

    with torch.no_grad():
        logits_0, shift_0, feat_0 = forward_head_cached(head, split_orig, b_idx, dev)

        # 1. Perturb future turns k > target_t (both hidden vectors and speaker IDs)
        h_cur_fut = split_orig.h_cur.clone()
        h_cur_fut[target_t + 1 :] = h_cur_fut[target_t + 1 :] + 50.0
        spk_fut = split_orig.speaker_ids.clone()
        spk_fut[target_t + 1 :] = spk_fut[target_t + 1 :] + 99
        split_fut = CachedSplit(
            h_ctx=split_orig.h_ctx,
            h_cur=h_cur_fut,
            causal_ctx_idx=split_orig.causal_ctx_idx,
            speaker_ids=spk_fut,
            dialog_ids=split_orig.dialog_ids,
            labels=split_orig.labels,
            eval_mask=split_orig.eval_mask,
            shift_labels=split_orig.shift_labels,
            shift_valid=split_orig.shift_valid,
            label_5class=split_orig.label_5class,
            eval_mask_5class=split_orig.eval_mask_5class,
            shift_label_5class=split_orig.shift_label_5class,
            shift_valid_5class=split_orig.shift_valid_5class,
        )
        h_seq_0, mask_0, spk_0 = gather_causal_windows(split_orig, b_idx, dev)
        h_seq_f, mask_f, spk_f = gather_causal_windows(split_fut, b_idx, dev)
        assert torch.equal(h_seq_0, h_seq_f)
        assert torch.equal(mask_0, mask_f)
        assert torch.equal(spk_0, spk_f)

        logits_fut, shift_fut, feat_fut = forward_head_cached(head, split_fut, b_idx, dev)
        assert (logits_fut - logits_0).abs().max().item() == 0.0
        assert (shift_fut - shift_0).abs().max().item() == 0.0
        assert (feat_fut - feat_0).abs().max().item() == 0.0

        # Also perturb padded slots directly in forward(h_seq, seq_mask, seq_speakers)
        h_seq_pad = torch.cat([h_seq_0, torch.randn(1, 3, dim) * 25.0], dim=1)
        mask_pad = torch.cat([mask_0, torch.zeros(1, 3, dtype=torch.bool)], dim=1)
        spk_pad = torch.cat([spk_0, torch.full((1, 3), 7, dtype=torch.long)], dim=1)
        logits_p, shift_p, feat_p = head(h_seq_pad, mask_pad, seq_speakers=spk_pad)
        assert (logits_p - logits_0).abs().max().item() == 0.0
        assert (shift_p - shift_0).abs().max().item() == 0.0
        assert (feat_p - feat_0).abs().max().item() == 0.0

        # 2. Perturb past turn (target_t - 1) with a non-constant vector (LayerNorm is shift-invariant)
        h_cur_past = split_orig.h_cur.clone()
        h_cur_past[target_t - 1] = -h_cur_past[target_t - 1] + torch.linspace(
            -3.0, 3.0, dim, dtype=h_cur_past.dtype
        )
        split_past = CachedSplit(
            h_ctx=split_orig.h_ctx,
            h_cur=h_cur_past,
            causal_ctx_idx=split_orig.causal_ctx_idx,
            speaker_ids=split_orig.speaker_ids,
            dialog_ids=split_orig.dialog_ids,
            labels=split_orig.labels,
            eval_mask=split_orig.eval_mask,
            shift_labels=split_orig.shift_labels,
            shift_valid=split_orig.shift_valid,
            label_5class=split_orig.label_5class,
            eval_mask_5class=split_orig.eval_mask_5class,
            shift_label_5class=split_orig.shift_label_5class,
            shift_valid_5class=split_orig.shift_valid_5class,
        )
        logits_past, shift_past, feat_past = forward_head_cached(head, split_past, b_idx, dev)
        assert (feat_past - feat_0).abs().max().item() > 1e-3
        assert (logits_past - logits_0).abs().max().item() > 1e-4

        # Verify BiGRU-Context specifically uses backward state at earliest window turn (no backward-only-last bug)
        if model_name == "bigru_context":
            h_seq_past, mask_past, _ = gather_causal_windows(split_past, b_idx, dev)
            o_0 = head.o_proj(h_seq_0)
            o_p = head.o_proj(h_seq_past)
            p_0 = torch.nn.utils.rnn.pack_padded_sequence(o_0, mask_0.sum(1), batch_first=True, enforce_sorted=False)
            p_p = torch.nn.utils.rnn.pack_padded_sequence(o_p, mask_past.sum(1), batch_first=True, enforce_sorted=False)
            _, hn_0 = head.gru(p_0)
            _, hn_p = head.gru(p_p)
            assert (hn_p[-1] - hn_0[-1]).abs().max().item() > 1e-3


def test_masked_losses_and_aligned_5class_evaluation() -> None:
    """Verify exact masking for CE, shift-BCE, SupCon, and 5-class aligned evaluation."""
    torch.manual_seed(17)
    logits = torch.randn(6, 7, requires_grad=True)
    labels = torch.tensor([0, -1, 4, 2, -1, 6], dtype=torch.long)
    eval_mask = torch.tensor([True, False, True, True, False, True], dtype=torch.bool)

    ce_orig = masked_weighted_ce_loss(logits, labels, eval_mask, label_smoothing=0.05)
    # Modifying masked positions must change CE loss by 0.0
    logits_mod = logits.detach().clone()
    logits_mod[~eval_mask] = 999.0
    labels_mod = labels.clone()
    labels_mod[~eval_mask] = -999
    ce_mod = masked_weighted_ce_loss(logits_mod, labels_mod, eval_mask, label_smoothing=0.05)
    assert abs(float(ce_orig.item()) - float(ce_mod.item())) == 0.0

    with pytest.raises(ValueError):
        masked_weighted_ce_loss(logits, labels, torch.zeros(6, dtype=torch.bool))
    bad_logits = logits.detach().clone()
    bad_logits[0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        masked_weighted_ce_loss(bad_logits, labels, eval_mask)

    # Shift BCE masking
    s_logits = torch.randn(6)
    s_labels = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
    s_valid = torch.tensor([False, False, True, True, False, True], dtype=torch.bool)
    sbce_orig = masked_shift_bce_loss(s_logits, s_labels, s_valid, require_valid=True)
    s_logits_mod = s_logits.clone()
    s_logits_mod[~s_valid] = -500.0
    s_labels_mod = s_labels.clone()
    s_labels_mod[~s_valid] = 99
    sbce_mod = masked_shift_bce_loss(s_logits_mod, s_labels_mod, s_valid, require_valid=True)
    assert abs(float(sbce_orig.item()) - float(sbce_mod.item())) == 0.0
    with pytest.raises(ValueError):
        masked_shift_bce_loss(s_logits, s_labels, torch.zeros(6, dtype=torch.bool), require_valid=True)
    assert float(masked_shift_bce_loss(s_logits, s_labels, torch.zeros(6, dtype=torch.bool)).item()) == 0.0

    # SupCon masking
    feat = torch.randn(6, 16)
    labels_sc = torch.tensor([0, -1, 0, 2, -1, 2], dtype=torch.long)
    sc_orig = masked_supcon_loss(feat, labels_sc, eval_mask, tau=0.1)
    feat_mod = feat.clone()
    feat_mod[~eval_mask] = -1000.0
    labels_sc_mod = labels_sc.clone()
    labels_sc_mod[~eval_mask] = -999
    sc_mod = masked_supcon_loss(feat_mod, labels_sc_mod, eval_mask, tau=0.1)
    assert abs(float(sc_orig.item()) - float(sc_mod.item())) == 0.0
    with pytest.raises(ValueError):
        masked_supcon_loss(feat, labels_sc, eval_mask, tau=0.0)

    # Aligned 5-class evaluation (MELD -> EmoryNLP intersection)
    assert MELD_TO_5CLASS_INDICES == [0, 4, 2, 3, 6]
    assert SHARED_5CLASS_NAMES == ["neutral", "joy", "fear", "sadness", "anger"]
    rng = np.random.default_rng(71)
    logits_7 = rng.normal(0.0, 2.0, size=(6, 7))
    # Only shared 5 classes valid; index 1 & 4 correspond to peaceful/powerful (masked)
    y_true_5 = np.array([0, -1, 1, 2, -1, 4], dtype=np.int64)
    eval_mask_5 = np.array([True, False, True, True, False, True], dtype=bool)
    shift_true_5 = np.array([0, 0, 0, 1, 0, 0], dtype=np.int64)
    shift_valid_5 = np.array([False, False, False, True, False, False], dtype=bool)
    shift_true_nat = np.array([0, 1, 1, 1, 1, 1], dtype=np.int64)
    shift_valid_nat = np.array([False, True, True, True, True, True], dtype=bool)
    shift_pred = np.array([0, 1, 0, 1, 1, 0], dtype=np.int64)

    res5 = evaluate_aligned_5class(
        logits_7=logits_7,
        y_true_5=y_true_5,
        eval_mask_5=eval_mask_5,
        shift_true_5=shift_true_5,
        shift_pred=shift_pred,
        shift_valid_5=shift_valid_5,
        shift_true_native=shift_true_nat,
        shift_valid_native=shift_valid_nat,
    )
    assert res5["n_eval"] == 4
    assert res5["n_shift_valid_5class"] == 1
    assert res5["n_shift_valid_native"] == 5
    assert res5["log_probs_5class_shape"] == [6, 5]
    assert set(res5["per_class_f1"].keys()) == set(SHARED_5CLASS_NAMES)

    # Perturbing non-shared MELD columns (1=surprise, 5=disgust) must change 5-class result by 0.0
    logits_7_pert = logits_7.copy()
    logits_7_pert[:, [1, 5]] = 100.0
    res5_pert = evaluate_aligned_5class(
        logits_7=logits_7_pert,
        y_true_5=y_true_5,
        eval_mask_5=eval_mask_5,
        shift_true_5=shift_true_5,
        shift_pred=shift_pred,
        shift_valid_5=shift_valid_5,
        shift_true_native=shift_true_nat,
        shift_valid_native=shift_valid_nat,
    )
    assert res5_pert["macro_f1"] == res5["macro_f1"]
    assert res5_pert["weighted_f1"] == res5["weighted_f1"]
    assert res5_pert["accuracy"] == res5["accuracy"]


def test_cached_split_validation_roundtrip_and_dialogue_bootstrap(tmp_path: Path) -> None:
    """Verify CachedSplit fail-closed invariants, npz roundtrip, and dialogue-clustered bootstrap."""
    split = _make_synthetic_cached_split(n_turns=8, dim=16, seed=71)
    out_npz = tmp_path / "cached_test.npz"
    save_cached_split(out_npz, split)
    reloaded = load_cached_split(out_npz)
    assert reloaded.num_turns == 8
    assert reloaded.hidden_dim == 16
    assert torch.equal(reloaded.causal_ctx_idx, split.causal_ctx_idx)

    # Fail-closed checks on malformed CachedSplit
    bad_nan = split.h_ctx.clone().float()
    bad_nan[0, 0] = float("nan")
    with pytest.raises(FloatingPointError):
        CachedSplit(
            h_ctx=bad_nan,
            h_cur=split.h_cur.float(),
            causal_ctx_idx=split.causal_ctx_idx,
            speaker_ids=split.speaker_ids,
            dialog_ids=split.dialog_ids,
            labels=split.labels,
            eval_mask=split.eval_mask,
            shift_labels=split.shift_labels,
            shift_valid=split.shift_valid,
            label_5class=split.label_5class,
            eval_mask_5class=split.eval_mask_5class,
            shift_label_5class=split.shift_label_5class,
            shift_valid_5class=split.shift_valid_5class,
        )

    bad_ctx = split.causal_ctx_idx.clone()
    bad_ctx[2, 2] = 99
    with pytest.raises(ValueError):
        CachedSplit(
            h_ctx=split.h_ctx,
            h_cur=split.h_cur,
            causal_ctx_idx=bad_ctx,
            speaker_ids=split.speaker_ids,
            dialog_ids=split.dialog_ids,
            labels=split.labels,
            eval_mask=split.eval_mask,
            shift_labels=split.shift_labels,
            shift_valid=split.shift_valid,
            label_5class=split.label_5class,
            eval_mask_5class=split.eval_mask_5class,
            shift_label_5class=split.shift_label_5class,
            shift_valid_5class=split.shift_valid_5class,
        )

    # Dialogue-clustered bootstrap sanity: n_dialogues == unique dialogues, deterministic
    dlg_ids = [f"d_{i // 4}" for i in range(40)]  # 10 dialogues of 4 turns
    scores = np.array([float(i // 4) / 10.0 for i in range(40)], dtype=np.float64)
    ci1 = dialogue_clustered_bootstrap_ci(dlg_ids, lambda idx: float(np.mean(scores[idx])), n_reps=200, seed=17)
    ci2 = dialogue_clustered_bootstrap_ci(dlg_ids, lambda idx: float(np.mean(scores[idx])), n_reps=200, seed=17)
    assert ci1 == ci2
    assert ci1["n_dialogues"] == 10
    assert ci1["ci95_low"] <= ci1["point"] <= ci1["ci95_high"]


def _is_zero_literal(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and node.value == 0
    )


def _is_pass_only_handler(handler: ast.ExceptHandler) -> bool:
    if not handler.body:
        return True
    meaningful = [
        stmt
        for stmt in handler.body
        if not (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
    ]
    return len(meaningful) == 1 and isinstance(meaningful[0], ast.Pass)


def test_all_src_modules_ast_zero_silent_fallbacks() -> None:
    """Confirm 0 silent fallbacks (.get(..., 0), .fillna(0), except: pass) across all src/ modules."""
    py_files = sorted(SRC_DIR.rglob("*.py"))
    expected_modules = {
        "__init__.py",
        "datasets_erc.py",
        "losses_metrics.py",
        "models_dsa.py",
        "train_eval.py",
        "verify_dsa_bilinear_cpu.py",
    }
    found_names = {p.name for p in py_files}
    assert expected_modules.issubset(found_names)

    violations: List[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr == "get":
                    default_arg = node.args[1] if len(node.args) >= 2 else None
                    if default_arg is None:
                        for kw in node.keywords:
                            if kw.arg == "default":
                                default_arg = kw.value
                                break
                    if default_arg is not None and _is_zero_literal(default_arg):
                        violations.append(f"{rel}:{node.lineno}: forbidden .get(..., 0)")
                elif attr == "fillna":
                    val_arg = node.args[0] if node.args else None
                    if val_arg is None:
                        for kw in node.keywords:
                            if kw.arg == "value":
                                val_arg = kw.value
                                break
                    if val_arg is None or _is_zero_literal(val_arg):
                        violations.append(f"{rel}:{node.lineno}: forbidden .fillna(0)")
            elif isinstance(node, ast.ExceptHandler) and _is_pass_only_handler(node):
                violations.append(f"{rel}:{node.lineno}: forbidden except-pass")

    assert not violations, "Silent fallback violations found:\n" + "\n".join(violations)
