"""DSA-Bilinear and matched baseline architectures plus LoRA backbone wrappers.

Implements all 7 parameter-matched conversational emotion & transition heads:
  1. additive_128       (267,528 params at d=1024, p=128, r=32, C=7; feat_dim=128)
  2. concat_288_nomult  (277,103 params; feat_dim=288)
  3. bilinear_nogate    (277,583 params; feat_dim=288)
  4. bilinear_gated     (285,807 params, unbounded sigmoid gamma_min=0; feat_dim=288)
  5. dsa_bilinear       (294,063 params, gamma_min=0.5, rank=32; feat_dim=320)
  6. bigru_context      (293,103 params; feat_dim=288)
  7. graphattn_context  (276,975 params; feat_dim=288)

And exact LoRA-adapted backbone loaders for:
  - Qwen/Qwen3-0.6B (d=1024, last non-pad pooling, q_proj/v_proj LoRA r=8, alpha=16, dropout=0.05)
  - roberta-base    (d=768, <s> CLS pooling, query/value LoRA r=8, alpha=16, dropout=0.05)

Fail-closed policy: zero silent fallbacks; explicit validation of shapes, masks, and parameter counts.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "additive_128": "Additive-128",
    "concat_288_nomult": "Concat-288",
    "bilinear_nogate": "Bilinear-NoGate",
    "bilinear_gated": "Bilinear-Gated",
    "dsa_bilinear": "DSA-Bilinear",
    "bigru_context": "BiGRU-Context",
    "graphattn_context": "GraphAttn-Context",
}

ALL_MODEL_NAMES: Tuple[str, ...] = tuple(MODEL_DISPLAY_NAMES.keys())
PAIRWISE_MODEL_NAMES: Tuple[str, ...] = (
    "additive_128",
    "concat_288_nomult",
    "bilinear_nogate",
    "bilinear_gated",
    "dsa_bilinear",
)
CONTEXT_MODEL_NAMES: Tuple[str, ...] = ("bigru_context", "graphattn_context")

EXPECTED_PARAMS_D1024_P128_R32_C7: Dict[str, int] = {
    "additive_128": 267_528,
    "concat_288_nomult": 277_103,
    "bilinear_nogate": 277_583,
    "bilinear_gated": 285_807,
    "dsa_bilinear": 294_063,
    "bigru_context": 293_103,
    "graphattn_context": 276_975,
}

BACKBONE_SPECS: Dict[str, Dict[str, object]] = {
    "qwen3": {
        "hf_id": "Qwen/Qwen3-0.6B",
        "hidden_size": 1024,
        "pooling": "last_nonpad",
        "target_modules": ("q_proj", "v_proj"),
        "add_pooling_layer": None,
    },
    "Qwen/Qwen3-0.6B": {
        "hf_id": "Qwen/Qwen3-0.6B",
        "hidden_size": 1024,
        "pooling": "last_nonpad",
        "target_modules": ("q_proj", "v_proj"),
        "add_pooling_layer": None,
    },
    "roberta": {
        "hf_id": "roberta-base",
        "hidden_size": 768,
        "pooling": "cls_first",
        "target_modules": ("query", "value"),
        "add_pooling_layer": False,
    },
    "roberta-base": {
        "hf_id": "roberta-base",
        "hidden_size": 768,
        "pooling": "cls_first",
        "target_modules": ("query", "value"),
        "add_pooling_layer": False,
    },
}


def canonical_backbone_key(backbone: str) -> str:
    key = backbone.strip()
    if key in ("qwen3", "Qwen/Qwen3-0.6B"):
        return "qwen3"
    if key in ("roberta", "roberta-base"):
        return "roberta"
    raise ValueError(f"Unsupported backbone: {backbone!r}")


def get_backbone_spec(backbone: str) -> Dict[str, object]:
    if backbone not in BACKBONE_SPECS:
        raise ValueError(f"Unsupported backbone: {backbone!r}")
    return BACKBONE_SPECS[backbone]


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())


def _init_inter_cls(layer: nn.Linear) -> None:
    nn.init.zeros_(layer.bias)
    nn.init.normal_(layer.weight, mean=0.0, std=0.02)


class Additive128Head(nn.Module):
    """Additive-128 baseline: h_t = e_t + o_t in R^p."""

    def __init__(self, dim: int, proj: int = 128, num_classes: int = 7):
        super().__init__()
        self.dim = int(dim)
        self.proj = int(proj)
        self.num_classes = int(num_classes)
        self.is_context_model = False
        self.e_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, proj), nn.GELU())
        self.o_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, proj), nn.GELU())
        self.cls = nn.Linear(proj, num_classes)
        self.shift = nn.Linear(proj, 1)
        self.feat_dim = proj

    def forward(
        self,
        h_ctx: torch.Tensor,
        h_cur: torch.Tensor,
        return_aux: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]],
    ]:
        h = self.e_proj(h_ctx) + self.o_proj(h_cur)
        logits = self.cls(h)
        shift_logits = self.shift(h).squeeze(-1)
        if return_aux:
            return logits, shift_logits, h, {}
        return logits, shift_logits, h


class Concat288NoMultHead(nn.Module):
    """Concat-288 (No-Mult): [e_t; o_t] + LN(GELU(W_z [e_t; o_t] + b_z))."""

    def __init__(
        self,
        dim: int,
        proj: int = 128,
        rank: int = 32,
        num_classes: int = 7,
        alpha: float = 0.1,
    ):
        super().__init__()
        self.dim = int(dim)
        self.proj = int(proj)
        self.rank = int(rank)
        self.num_classes = int(num_classes)
        self.alpha = float(alpha)
        self.is_context_model = False

        self.e_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, proj), nn.GELU())
        self.o_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, proj), nn.GELU())
        self.base = nn.Linear(proj * 2, num_classes)
        self.branch = nn.Sequential(
            nn.Linear(proj * 2, rank),
            nn.LayerNorm(rank),
            nn.GELU(),
        )
        self.inter_cls = nn.Linear(rank, num_classes)
        _init_inter_cls(self.inter_cls)
        self.shift = nn.Linear(proj * 2 + rank, 1)
        self.feat_dim = proj * 2 + rank

    def forward(
        self,
        h_ctx: torch.Tensor,
        h_cur: torch.Tensor,
        return_aux: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]],
    ]:
        e_t = self.e_proj(h_ctx)
        o_t = self.o_proj(h_cur)
        h = torch.cat([e_t, o_t], dim=-1)
        z = self.branch(h)
        feat = torch.cat([h, z], dim=-1)
        logits = self.base(h) + self.alpha * self.inter_cls(z)
        shift_logits = self.shift(feat).squeeze(-1)
        if return_aux:
            return logits, shift_logits, feat, {}
        return logits, shift_logits, feat


class BilinearHead(nn.Module):
    """Bilinear-NoGate (use_gate=False) or Bilinear-Gated (use_gate=True, gamma_min=0)."""

    def __init__(
        self,
        dim: int,
        proj: int = 128,
        rank: int = 32,
        num_classes: int = 7,
        use_gate: bool = True,
        alpha: float = 0.1,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.dim = int(dim)
        self.proj = int(proj)
        self.rank = int(rank)
        self.num_classes = int(num_classes)
        self.use_gate = bool(use_gate)
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.is_context_model = False

        self.e_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, proj), nn.GELU())
        self.o_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, proj), nn.GELU())
        self.base = nn.Linear(proj * 2, num_classes)
        self.e_norm = nn.LayerNorm(proj)
        self.o_norm = nn.LayerNorm(proj)
        self.u = nn.Linear(proj, rank, bias=False)
        self.v = nn.Linear(proj, rank, bias=False)
        self.z_norm = nn.LayerNorm(rank)
        if self.use_gate:
            self.gate = nn.Linear(proj * 2, rank)
        self.inter_cls = nn.Linear(rank, num_classes)
        _init_inter_cls(self.inter_cls)
        self.shift = nn.Linear(proj * 2 + rank, 1)
        self.feat_dim = proj * 2 + rank

    def forward(
        self,
        h_ctx: torch.Tensor,
        h_cur: torch.Tensor,
        return_aux: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]],
    ]:
        e_t = self.e_proj(h_ctx)
        o_t = self.o_proj(h_cur)

        e_ln = self.e_norm(e_t)
        o_ln = self.o_norm(o_t)
        e_bar = e_ln / e_ln.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        o_bar = o_ln / o_ln.norm(dim=-1, keepdim=True).clamp_min(self.eps)

        q = self.u(e_bar) * self.v(o_bar)
        q_tilde = self.z_norm(q)
        h = torch.cat([e_t, o_t], dim=-1)

        aux: Dict[str, torch.Tensor] = {"q_pos": q, "q_tilde_pos": q_tilde}
        if self.use_gate:
            g = torch.sigmoid(self.gate(h))
            z = g * q_tilde
            aux["g_pos"] = g
        else:
            z = q_tilde
        aux["z_pos"] = z

        feat = torch.cat([h, z], dim=-1)
        logits = self.base(h) + self.alpha * self.inter_cls(z)
        shift_logits = self.shift(feat).squeeze(-1)
        if return_aux:
            return logits, shift_logits, feat, aux
        return logits, shift_logits, feat


class DSABilinearHead(nn.Module):
    """Dual Symmetric-Antisymmetric Bilinear Decomposition with Residual-Bounded Floor Gate."""

    def __init__(
        self,
        dim: int,
        proj: int = 128,
        rank: int = 32,
        num_classes: int = 7,
        gamma_min: float = 0.5,
        alpha: float = 0.1,
        eps: float = 1e-8,
    ):
        super().__init__()
        if not (0.0 <= float(gamma_min) <= 1.0):
            raise ValueError(f"gamma_min must be in [0.0, 1.0], got {gamma_min!r}")
        self.dim = int(dim)
        self.proj = int(proj)
        self.rank = int(rank)
        self.num_classes = int(num_classes)
        self.gamma_min = float(gamma_min)
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.is_context_model = False

        self.e_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, proj), nn.GELU())
        self.o_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, proj), nn.GELU())
        self.e_norm = nn.LayerNorm(proj)
        self.o_norm = nn.LayerNorm(proj)

        self.u = nn.Linear(proj, rank, bias=False)
        self.v = nn.Linear(proj, rank, bias=False)

        self.ln_pos = nn.LayerNorm(rank)
        # Strictly bias-free RMSNorm on antisymmetric channel (beta_- === 0)
        self.rms_neg_gamma = nn.Parameter(torch.ones(rank))

        self.gate_pos = nn.Linear(proj * 2, rank)
        self.gate_neg = nn.Linear(proj * 2, rank)

        self.base = nn.Linear(proj * 2, num_classes)
        self.inter_cls = nn.Linear(rank, num_classes)
        _init_inter_cls(self.inter_cls)
        self.shift = nn.Linear(proj * 2 + rank, 1)
        self.feat_dim = proj * 2 + 2 * rank

    def forward(
        self,
        h_ctx: torch.Tensor,
        h_cur: torch.Tensor,
        return_aux: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]],
    ]:
        e_t = self.e_proj(h_ctx)
        o_t = self.o_proj(h_cur)

        e_ln = self.e_norm(e_t)
        o_ln = self.o_norm(o_t)
        e_bar = e_ln / e_ln.norm(dim=-1, keepdim=True).clamp_min(self.eps)
        o_bar = o_ln / o_ln.norm(dim=-1, keepdim=True).clamp_min(self.eps)

        u_e = self.u(e_bar)
        v_o = self.v(o_bar)
        v_e = self.v(e_bar)
        u_o = self.u(o_bar)

        q_pos = 0.5 * (u_e * v_o + v_e * u_o)
        q_neg = 0.5 * (u_e * v_o - v_e * u_o)

        q_tilde_pos = self.ln_pos(q_pos)
        rms_neg = torch.sqrt((q_neg * q_neg).mean(dim=-1, keepdim=True) + self.eps)
        q_tilde_neg = self.rms_neg_gamma * (q_neg / rms_neg)

        h_t = torch.cat([e_t, o_t], dim=-1)
        # Swap-invariant summary strictly from normalized branches (e_bar, o_bar)
        h_bar_sym = torch.cat([e_bar + o_bar, torch.abs(e_bar - o_bar)], dim=-1)

        gm = self.gamma_min
        g_pos = gm + (1.0 - gm) * torch.sigmoid(self.gate_pos(h_t))
        g_neg = gm + (1.0 - gm) * torch.sigmoid(self.gate_neg(h_bar_sym))

        z_pos = g_pos * q_tilde_pos
        z_neg = g_neg * q_tilde_neg

        logits = self.base(h_t) + self.alpha * self.inter_cls(z_pos)
        shift_logits = self.shift(torch.cat([h_t, z_neg], dim=-1)).squeeze(-1)
        feat = torch.cat([h_t, z_pos, z_neg], dim=-1)

        if return_aux:
            aux = {
                "g_pos": g_pos,
                "g_neg": g_neg,
                "q_pos": q_pos,
                "q_neg": q_neg,
                "q_tilde_pos": q_tilde_pos,
                "q_tilde_neg": q_tilde_neg,
                "z_pos": z_pos,
                "z_neg": z_neg,
            }
            return logits, shift_logits, feat, aux
        return logits, shift_logits, feat


def _validate_causal_window_inputs(
    h_seq: torch.Tensor,
    seq_mask: torch.Tensor,
) -> torch.Tensor:
    if h_seq.ndim != 3:
        raise ValueError(f"Expected h_seq [B, L, d], got shape {tuple(h_seq.shape)}")
    if seq_mask.shape != h_seq.shape[:2]:
        raise ValueError(
            f"seq_mask shape {tuple(seq_mask.shape)} != h_seq[:2] {tuple(h_seq.shape[:2])}"
        )
    mask_bool = seq_mask.bool()
    lengths = mask_bool.long().sum(dim=1)
    if (lengths < 1).any():
        raise ValueError("Every causal window must have at least 1 valid turn")
    if mask_bool.size(1) > 1:
        monotonic_ok = (mask_bool[:, 1:].long() <= mask_bool[:, :-1].long()).all()
        if not monotonic_ok:
            raise ValueError(
                "Causal window mask must be left-aligned (valid turns followed by padding)"
            )
    return lengths


class BiGRUContextHead(nn.Module):
    """BiGRU-Context: single o_proj over causal window [max(1,t-8)..t] + 2-layer BiGRU."""

    def __init__(
        self,
        dim: int,
        proj: int = 128,
        rank: int = 32,
        num_classes: int = 7,
        alpha: float = 0.1,
    ):
        super().__init__()
        if proj % 2 != 0:
            raise ValueError(f"proj must be even for bidirectional GRU, got {proj}")
        self.dim = int(dim)
        self.proj = int(proj)
        self.rank = int(rank)
        self.num_classes = int(num_classes)
        self.alpha = float(alpha)
        self.is_context_model = True

        self.o_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, proj), nn.GELU())
        self.gru = nn.GRU(
            input_size=proj,
            hidden_size=proj // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
        )
        self.c_norm = nn.LayerNorm(proj)
        self.base = nn.Linear(proj * 2, num_classes)
        self.branch = nn.Sequential(
            nn.Linear(proj * 2, rank),
            nn.LayerNorm(rank),
            nn.GELU(),
        )
        self.inter_cls = nn.Linear(rank, num_classes)
        _init_inter_cls(self.inter_cls)
        self.shift = nn.Linear(proj * 2 + rank, 1)
        self.feat_dim = proj * 2 + rank

    def forward(
        self,
        h_seq: torch.Tensor,
        seq_mask: torch.Tensor,
        seq_speakers: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]],
    ]:
        del seq_speakers
        lengths = _validate_causal_window_inputs(h_seq, seq_mask)
        bsz = h_seq.size(0)

        o_seq = self.o_proj(h_seq)
        batch_idx = torch.arange(bsz, device=h_seq.device)
        o_t = o_seq[batch_idx, lengths - 1]

        packed = nn.utils.rnn.pack_padded_sequence(
            o_seq,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hn = self.gru(packed)
        # Top layer forward state at t (hn[-2]) and backward state at max(1,t-8) (hn[-1])
        c_gru = self.c_norm(torch.cat([hn[-2], hn[-1]], dim=-1))

        h = torch.cat([o_t, c_gru], dim=-1)
        z = self.branch(h)
        feat = torch.cat([h, z], dim=-1)
        logits = self.base(h) + self.alpha * self.inter_cls(z)
        shift_logits = self.shift(feat).squeeze(-1)
        if return_aux:
            return logits, shift_logits, feat, {}
        return logits, shift_logits, feat


class _CausalSpeakerGATLayer(nn.Module):
    """Causal speaker-aware multi-head graph attention layer (128->128, 4 heads)."""

    def __init__(self, proj: int = 128, num_heads: int = 4):
        super().__init__()
        if proj % num_heads != 0:
            raise ValueError(f"proj ({proj}) must be divisible by num_heads ({num_heads})")
        self.proj = int(proj)
        self.num_heads = int(num_heads)
        self.head_dim = proj // num_heads

        self.w_q = nn.Linear(proj, proj)
        self.w_k = nn.Linear(proj, proj)
        self.w_v = nn.Linear(proj, proj)
        self.w_o = nn.Linear(proj, proj)
        self.rel_emb = nn.Embedding(2, proj)
        self.ln = nn.LayerNorm(proj)

    def forward(
        self,
        x: torch.Tensor,
        seq_mask: torch.Tensor,
        rel_ij: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h_cnt = self.num_heads
        d_h = self.head_dim

        q = self.w_q(x).view(bsz, seq_len, h_cnt, d_h).transpose(1, 2)  # [B, H, L, d_h]
        k = self.w_k(x).view(bsz, seq_len, h_cnt, d_h).transpose(1, 2)  # [B, H, L, d_h]
        v = self.w_v(x).view(bsz, seq_len, h_cnt, d_h).transpose(1, 2)  # [B, H, L, d_h]

        e_rel = self.rel_emb(rel_ij).view(bsz, seq_len, seq_len, h_cnt, d_h)
        e_rel = e_rel.permute(0, 3, 1, 2, 4)  # [B, H, L, L, d_h]

        scores_qk = torch.matmul(q, k.transpose(-2, -1))
        scores_rel = torch.einsum("bhid,bhijd->bhij", q, e_rel)
        scores = (scores_qk + scores_rel) / math.sqrt(float(d_h))

        causal = torch.tril(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device)
        )
        valid_attn = (
            causal.unsqueeze(0)
            & seq_mask.unsqueeze(1)
            & seq_mask.unsqueeze(2)
        )
        # Keep self-diagonal unmasked on padded query rows so softmax never yields NaN
        diag = torch.eye(seq_len, dtype=torch.bool, device=x.device).unsqueeze(0)
        safe_attn = valid_attn | diag

        scores = scores.masked_fill(~safe_attn.unsqueeze(1), -1e4)
        attn = F.softmax(scores, dim=-1)
        attn = attn * valid_attn.unsqueeze(1).to(attn.dtype)

        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.proj)
        out = self.w_o(ctx)
        y = self.ln(x + out)
        return y * seq_mask.unsqueeze(-1).to(y.dtype)


class GraphAttnContextHead(nn.Module):
    """GraphAttn-Context: single o_proj + 2 causal speaker-aware multi-head GAT layers."""

    def __init__(
        self,
        dim: int,
        proj: int = 128,
        rank: int = 32,
        num_classes: int = 7,
        num_heads: int = 4,
        alpha: float = 0.1,
    ):
        super().__init__()
        self.dim = int(dim)
        self.proj = int(proj)
        self.rank = int(rank)
        self.num_classes = int(num_classes)
        self.alpha = float(alpha)
        self.is_context_model = True

        self.o_proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, proj), nn.GELU())
        self.gat1 = _CausalSpeakerGATLayer(proj=proj, num_heads=num_heads)
        self.gat2 = _CausalSpeakerGATLayer(proj=proj, num_heads=num_heads)
        self.base = nn.Linear(proj * 2, num_classes)
        self.branch = nn.Sequential(
            nn.Linear(proj * 2, rank),
            nn.LayerNorm(rank),
            nn.GELU(),
        )
        self.inter_cls = nn.Linear(rank, num_classes)
        _init_inter_cls(self.inter_cls)
        self.shift = nn.Linear(proj * 2 + rank, 1)
        self.feat_dim = proj * 2 + rank

    def forward(
        self,
        h_seq: torch.Tensor,
        seq_mask: torch.Tensor,
        seq_speakers: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]],
    ]:
        lengths = _validate_causal_window_inputs(h_seq, seq_mask)
        if seq_speakers is None:
            raise ValueError("GraphAttnContextHead requires seq_speakers [B, L]")
        if seq_speakers.shape != seq_mask.shape:
            raise ValueError(
                f"seq_speakers shape {tuple(seq_speakers.shape)} != seq_mask {tuple(seq_mask.shape)}"
            )

        bsz = h_seq.size(0)
        o_seq = self.o_proj(h_seq)
        batch_idx = torch.arange(bsz, device=h_seq.device)
        o_t = o_seq[batch_idx, lengths - 1]

        rel_ij = (seq_speakers.unsqueeze(2) != seq_speakers.unsqueeze(1)).long()
        x = o_seq * seq_mask.unsqueeze(-1).to(o_seq.dtype)
        x = self.gat1(x, seq_mask.bool(), rel_ij)
        x = self.gat2(x, seq_mask.bool(), rel_ij)
        c_gat = x[batch_idx, lengths - 1]

        h = torch.cat([o_t, c_gat], dim=-1)
        z = self.branch(h)
        feat = torch.cat([h, z], dim=-1)
        logits = self.base(h) + self.alpha * self.inter_cls(z)
        shift_logits = self.shift(feat).squeeze(-1)
        if return_aux:
            return logits, shift_logits, feat, {}
        return logits, shift_logits, feat


def build_dsa_model(
    model_name: str,
    dim: int,
    proj: int = 128,
    rank: int = 32,
    num_classes: int = 7,
    gamma_min: float = 0.5,
    alpha: float = 0.1,
) -> nn.Module:
    key = model_name.strip().lower()
    if key == "additive_128":
        return Additive128Head(dim=dim, proj=proj, num_classes=num_classes)
    if key == "concat_288_nomult":
        return Concat288NoMultHead(
            dim=dim, proj=proj, rank=rank, num_classes=num_classes, alpha=alpha
        )
    if key == "bilinear_nogate":
        return BilinearHead(
            dim=dim, proj=proj, rank=rank, num_classes=num_classes, use_gate=False, alpha=alpha
        )
    if key == "bilinear_gated":
        return BilinearHead(
            dim=dim, proj=proj, rank=rank, num_classes=num_classes, use_gate=True, alpha=alpha
        )
    if key == "dsa_bilinear":
        return DSABilinearHead(
            dim=dim,
            proj=proj,
            rank=rank,
            num_classes=num_classes,
            gamma_min=gamma_min,
            alpha=alpha,
        )
    if key == "bigru_context":
        return BiGRUContextHead(
            dim=dim, proj=proj, rank=rank, num_classes=num_classes, alpha=alpha
        )
    if key == "graphattn_context":
        return GraphAttnContextHead(
            dim=dim, proj=proj, rank=rank, num_classes=num_classes, alpha=alpha
        )
    raise ValueError(f"Unknown model name: {model_name!r}")


def verify_d1024_parameter_counts() -> Dict[str, int]:
    """Instantiate all 7 models at d=1024, p=128, r=32, C=7 and assert exact param counts."""
    counts: Dict[str, int] = {}
    for name, expected in EXPECTED_PARAMS_D1024_P128_R32_C7.items():
        m = build_dsa_model(name, dim=1024, proj=128, rank=32, num_classes=7, gamma_min=0.5)
        actual = count_parameters(m)
        if actual != expected:
            raise AssertionError(
                f"Parameter count mismatch for {name}: got {actual}, expected {expected}"
            )
        counts[name] = actual
    return counts


class ExactLoRALinear(nn.Module):
    """Exact PyTorch LoRA fallback if PEFT is unavailable."""

    def __init__(self, base: nn.Linear, r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.05):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.scaling = float(lora_alpha) / float(r)
        self.drop = nn.Dropout(p=lora_dropout) if lora_dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(
            torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            d = self.drop(x.float())
            z = F.linear(F.linear(d, self.lora_A), self.lora_B) * self.scaling
        return y + z.to(y.dtype)


def inject_exact_lora(
    base_model: nn.Module,
    target_modules: Sequence[str],
    r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
) -> nn.Module:
    base_model.requires_grad_(False)
    targets = set(target_modules)
    replaced = 0
    for name, mod in list(base_model.named_modules()):
        if isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] in targets:
            parent_name, _, child_name = name.rpartition(".")
            parent = base_model.get_submodule(parent_name) if parent_name else base_model
            setattr(
                parent,
                child_name,
                ExactLoRALinear(mod, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout),
            )
            replaced += 1
    if replaced == 0:
        raise RuntimeError(f"No linear layers matched target_modules={target_modules!r}")
    return base_model


def pool_backbone_hidden(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    pooling: str,
) -> torch.Tensor:
    """Pool encoder sequence states: last_nonpad (Qwen3) or cls_first (RoBERTa)."""
    if pooling == "cls_first":
        return last_hidden_state[:, 0]
    if pooling == "last_nonpad":
        if attention_mask.ndim != 2:
            raise ValueError(f"Expected 2D attention_mask, got {tuple(attention_mask.shape)}")
        seq_len = attention_mask.size(1)
        pos = torch.arange(seq_len, device=attention_mask.device).unsqueeze(0)
        # Padding-side agnostic index of last non-pad token
        valid = (attention_mask > 0).long()
        if (valid.sum(dim=1) < 1).any():
            raise ValueError("Found sequence with zero non-pad tokens")
        idx = (valid * (pos + 1)).argmax(dim=1)
        return last_hidden_state[torch.arange(last_hidden_state.size(0), device=last_hidden_state.device), idx]
    raise ValueError(f"Unsupported pooling mode: {pooling!r}")


class BackboneLoRAWrapper(nn.Module):
    """Unified LoRA-adapted Transformer encoder for Qwen/Qwen3-0.6B and roberta-base."""

    def __init__(
        self,
        backbone: str,
        dtype: torch.dtype,
        local_files_only: bool = True,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        gradient_checkpointing: bool = False,
        allow_fallback_lora: bool = False,
    ):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        spec = get_backbone_spec(backbone)
        self.backbone_key = canonical_backbone_key(backbone)
        self.hf_id = str(spec["hf_id"])
        self.hidden_size = int(spec["hidden_size"])
        self.pooling = str(spec["pooling"])
        self.target_modules = tuple(spec["target_modules"])

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.hf_id,
            use_fast=True,
            local_files_only=local_files_only,
        )
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token is None:
                raise RuntimeError(f"Tokenizer {self.hf_id} has neither pad_token nor eos_token")
            self.tokenizer.pad_token = self.tokenizer.eos_token

        load_kwargs: Dict[str, object] = {
            "dtype": dtype,
            "low_cpu_mem_usage": True,
            "local_files_only": local_files_only,
        }
        if spec["add_pooling_layer"] is not None:
            load_kwargs["add_pooling_layer"] = spec["add_pooling_layer"]
        if self.backbone_key == "qwen3":
            load_kwargs["use_kernels"] = False

        base_model = AutoModel.from_pretrained(self.hf_id, **load_kwargs)
        if int(base_model.config.hidden_size) != self.hidden_size:
            raise AssertionError(
                f"Hidden size mismatch for {self.hf_id}: "
                f"{base_model.config.hidden_size} != {self.hidden_size}"
            )
        if hasattr(base_model.config, "use_cache"):
            base_model.config.use_cache = False

        try:
            from peft import LoraConfig, get_peft_model

            lcfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                bias="none",
                target_modules=list(self.target_modules),
                task_type="FEATURE_EXTRACTION",
            )
            self.encoder = get_peft_model(base_model, lcfg)
            self.lora_backend = "peft"
        except ImportError:
            if not allow_fallback_lora:
                raise
            self.encoder = inject_exact_lora(
                base_model,
                target_modules=self.target_modules,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
            )
            self.lora_backend = "exact_pytorch_lora"

        if gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if hasattr(self.encoder, "enable_input_require_grads"):
                self.encoder.enable_input_require_grads()

    def tokenize_texts(
        self,
        texts: Sequence[str],
        max_length: int,
        device: Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            list(texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        if device is not None:
            enc = {k: v.to(device, non_blocking=True) for k, v in enc.items()}
        return enc

    def encode_tokenized(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        autocast_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        use_autocast = autocast_dtype is not None and input_ids.device.type == "cuda"
        with torch.autocast(
            device_type=input_ids.device.type,
            dtype=autocast_dtype if use_autocast else torch.float32,
            enabled=use_autocast,
        ):
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            pooled = pool_backbone_hidden(
                out.last_hidden_state, attention_mask, self.pooling
            )
        return pooled.float()

    def encode_texts(
        self,
        texts: Sequence[str],
        max_length: int,
        device: torch.device,
        autocast_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        batch = self.tokenize_texts(texts, max_length=max_length, device=device)
        return self.encode_tokenized(
            batch["input_ids"],
            batch["attention_mask"],
            autocast_dtype=autocast_dtype,
        )

    def lora_state_dict(self) -> Dict[str, torch.Tensor]:
        return {
            k: v.detach().cpu().clone()
            for k, v in self.encoder.state_dict().items()
            if "lora_" in k
        }

    def load_lora_state_dict(self, state: Dict[str, torch.Tensor], device: torch.device) -> None:
        cur = self.encoder.state_dict()
        for k, v in state.items():
            if k not in cur:
                raise KeyError(f"Unexpected LoRA key {k!r}")
            cur[k] = v.to(device)
        self.encoder.load_state_dict(cur, strict=True)

    def trainable_lora_parameters(self) -> Iterable[nn.Parameter]:
        return [p for p in self.encoder.parameters() if p.requires_grad]
