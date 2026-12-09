"""
Bounded Post-J38 GPU Factorial Isolation & Blind DailyDialog Test for 34_J50_Bilinear_Emotion_Qwen3.
WARNING: Requires CUDA GPU (~15-20 min on RTX A2000 8GB for 3 seeds x 4 matched heads).
Do NOT execute while 31_J38 holds GPU Priority 1.

Resolves two empirical gaps flagged by 12-Lens Pass 1:
1) Capacity-matched Concat-288 (No-Mult) control vs Bilinear_Full vs Bilinear_NoGate vs Additive_128
   under identical Qwen3-0.6B + rank-8 LoRA + SupCon + DANN protocol.
2) Truly blind unseen DailyDialog test slice (turns >= 1,000, outside the 1,000-turn dev-examined prefix)
   plus dialogue-clustered 95% bootstrap CIs and per-class F1 breakdown.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import time
import zipfile
from pathlib import Path
from typing import Dict, List

import numpy as np

LABELS = {"neutral": 0, "surprise": 1, "fear": 2, "sadness": 3, "joy": 4, "disgust": 5, "anger": 6}
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "experiments" / "results"
DEFAULT_MELD_DIR = Path(r"<LOCAL_WORKSPACE_REDACTED>")
DEFAULT_DD_ZIP = Path(r"<LOCAL_WORKSPACE_REDACTED>")


def load_meld_examples(csv_path: Path, cap: int = 0) -> List[Dict[str, object]]:
    rows = []
    hist: Dict[int, List[tuple]] = {}
    prev: Dict[int, int] = {}
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    records.sort(key=lambda r: (int(r["Dialogue_ID"]), int(r["Utterance_ID"])))
    for r in records:
        emo = str(r["Emotion"]).strip().lower()
        if emo not in LABELS:
            continue
        did = int(r["Dialogue_ID"])
        y = LABELS[emo]
        turns = hist.setdefault(did, [])
        old = prev.get(did, y)
        rows.append(
            {
                "dialog_id": f"meld_{did}",
                "context": " ".join(f"{s}: {u}" for s, u in turns[-8:]) or "[NO_PREVIOUS_TURN]",
                "current": f"{r['Speaker']}: {r['Utterance']}",
                "label": y,
                "shift": int(bool(turns) and y != old),
                "domain": 0,
            }
        )
        turns.append((str(r["Speaker"]), str(r["Utterance"])))
        prev[did] = y
        if cap > 0 and len(rows) >= cap:
            break
    return rows


def load_dailydialog_split(dd_outer_zip: Path, split: str = "test") -> List[Dict[str, object]]:
    id_to_label = {0: 0, 1: 6, 2: 5, 3: 2, 4: 4, 5: 3, 6: 1}
    with zipfile.ZipFile(dd_outer_zip) as outer:
        inner_bytes = outer.read(f"ijcnlp_dailydialog/{split}.zip")
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
        text = inner.read(f"{split}/dialogues_{split}.txt").decode("utf-8").splitlines()
        emos = inner.read(f"{split}/dialogues_emotion_{split}.txt").decode("utf-8").splitlines()
    rows = []
    for d_idx, (d_line, e_line) in enumerate(zip(text, emos)):
        turns = [x.strip() for x in d_line.split("__eou__") if x.strip()]
        e_ids = [int(x) for x in e_line.split()]
        hist = []
        prev = None
        for i, (utt, emo) in enumerate(zip(turns, e_ids)):
            y = id_to_label[emo]
            rows.append(
                {
                    "dialog_id": f"dd_{split}_{d_idx}",
                    "context": " ".join(f"S{j % 2}: {x}" for j, x in enumerate(hist[-8:])) or "[NO_PREVIOUS_TURN]",
                    "current": f"S{i % 2}: {utt}",
                    "label": y,
                    "shift": int(prev is not None and y != prev),
                    "domain": 1,
                }
            )
            hist.append(utt)
            prev = y
    return rows


def build_matched_head(kind: str, dim: int, proj: int = 128, rank: int = 32):
    import torch
    import torch.nn.functional as F
    from torch import nn

    class Additive128(nn.Module):
        def __init__(self):
            super().__init__()
            self.e = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, proj), nn.GELU())
            self.o = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, proj), nn.GELU())
            self.cls = nn.Linear(proj, 7)
            self.shift = nn.Linear(proj, 1)
            self.feat_dim = proj

        def forward(self, e, o):
            h = self.e(e) + self.o(o)
            return self.cls(h), self.shift(h).squeeze(-1), h

    class Concat288NoMult(nn.Module):
        """Width-matched [ep; op; Linear(256->32)+GELU] control WITHOUT Hadamard multiplication."""
        def __init__(self):
            super().__init__()
            self.e = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, proj), nn.GELU())
            self.o = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, proj), nn.GELU())
            self.base = nn.Linear(proj * 2, 7)
            self.branch = nn.Sequential(nn.Linear(proj * 2, rank), nn.LayerNorm(rank), nn.GELU())
            self.inter_cls = nn.Linear(rank, 7)
            nn.init.zeros_(self.inter_cls.bias)
            nn.init.normal_(self.inter_cls.weight, mean=0.0, std=0.02)
            self.shift = nn.Linear(proj * 2 + rank, 1)
            self.feat_dim = proj * 2 + rank

        def forward(self, e, o):
            ep, op = self.e(e), self.o(o)
            h = torch.cat([ep, op], dim=-1)
            z = self.branch(h)
            feat = torch.cat([h, z], dim=-1)
            return self.base(h) + 0.1 * self.inter_cls(z), self.shift(feat).squeeze(-1), feat

    class BilinearHead(nn.Module):
        def __init__(self, use_gate: bool = True):
            super().__init__()
            self.use_gate = use_gate
            self.e = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, proj), nn.GELU())
            self.o = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, proj), nn.GELU())
            self.base = nn.Linear(proj * 2, 7)
            self.e_norm = nn.LayerNorm(proj)
            self.o_norm = nn.LayerNorm(proj)
            self.u = nn.Linear(proj, rank, bias=False)
            self.v = nn.Linear(proj, rank, bias=False)
            self.z_norm = nn.LayerNorm(rank)
            if use_gate:
                self.gate = nn.Sequential(nn.Linear(proj * 2, rank), nn.Sigmoid())
            self.inter_cls = nn.Linear(rank, 7)
            nn.init.zeros_(self.inter_cls.bias)
            nn.init.normal_(self.inter_cls.weight, mean=0.0, std=0.02)
            self.shift = nn.Linear(proj * 2 + rank, 1)
            self.feat_dim = proj * 2 + rank

        def forward(self, e, o):
            ep, op = self.e(e), self.o(o)
            en = F.normalize(self.e_norm(ep), dim=-1)
            on = F.normalize(self.o_norm(op), dim=-1)
            z = self.z_norm(self.u(en) * self.v(on))
            h = torch.cat([ep, op], dim=-1)
            if self.use_gate:
                z = z * self.gate(h)
            feat = torch.cat([h, z], dim=-1)
            return self.base(h) + 0.1 * self.inter_cls(z), self.shift(feat).squeeze(-1), feat

    if kind == "additive_128":
        return Additive128()
    if kind == "concat_288_nomult":
        return Concat288NoMult()
    if kind == "bilinear_nogate":
        return BilinearHead(use_gate=False)
    if kind == "bilinear_full":
        return BilinearHead(use_gate=True)
    raise ValueError(kind)


def _inject_exact_lora(base_model, r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.05, target_modules=("q_proj", "v_proj")):
    import math
    import torch
    import torch.nn.functional as F
    from torch import nn

    class _ExactLoRALinear(nn.Module):
        def __init__(self, base: nn.Linear):
            super().__init__()
            self.base = base
            self.base.requires_grad_(False)
            self.scaling = float(lora_alpha) / float(r)
            self.drop = nn.Dropout(p=lora_dropout) if lora_dropout > 0 else nn.Identity()
            self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = self.base(x)
            with torch.autocast(device_type=x.device.type, enabled=False):
                d = self.drop(x.float())
                z = F.linear(F.linear(d, self.lora_A), self.lora_B) * self.scaling
            return y + z.to(y.dtype)

    base_model.requires_grad_(False)
    for name, mod in list(base_model.named_modules()):
        if isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] in target_modules:
            parent_name, _, child_name = name.rpartition(".")
            parent = base_model.get_submodule(parent_name) if parent_name else base_model
            setattr(parent, child_name, _ExactLoRALinear(mod))
    return base_model


def run_gpu_factorial(args: argparse.Namespace) -> None:
    import hashlib
    import os
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from scipy import stats
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import AutoModel, AutoTokenizer

    try:
        from peft import LoraConfig, get_peft_model
        has_peft = True
    except ImportError:
        has_peft = False

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = RESULTS_DIR / "cache_factorial"
    cache_dir.mkdir(parents=True, exist_ok=True)

    meld_train = load_meld_examples(args.meld_dir / "train_sent_emo.csv", cap=1200)
    meld_dev = load_meld_examples(args.meld_dir / "dev_sent_emo.csv")
    dd_train = load_dailydialog_split(args.dd_zip, "train")[:1200]
    dd_test_all = load_dailydialog_split(args.dd_zip, "test")
    dd_prefix = dd_test_all[:1000]
    dd_blind = dd_test_all[1000:]
    train_data = meld_train + dd_train

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True, local_files_only=True)

    class _GR(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.view_as(x)
        @staticmethod
        def backward(ctx, g):
            return -g

    def pool_last(h, mask):
        idx = mask.sum(1).clamp_min(1) - 1
        return h[torch.arange(h.size(0), device=h.device), idx]

    def supcon(feat, labels, temp=0.1):
        z = F.normalize(feat.float(), dim=-1)
        sim = torch.matmul(z, z.T) / temp
        eye = torch.eye(sim.size(0), device=sim.device, dtype=torch.bool)
        sim = sim.masked_fill(eye, -1e4)
        pos = labels.view(-1, 1).eq(labels.view(1, -1)) & ~eye
        valid = pos.any(dim=1)
        if not valid.any():
            return sim.sum() * 0.0
        logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        return -(logp.masked_fill(~pos, 0.0).sum(dim=1)[valid] / pos.sum(dim=1)[valid]).mean()

    inv_labels = {v: k for k, v in LABELS.items()}

    def eval_split(enc, head, rows, with_preds: bool = False):
        enc.eval(); head.eval()
        logits_all, shift_all, y_all, sy_all = [], [], [], []
        with torch.no_grad():
            for s in range(0, len(rows), 32):
                sub = rows[s : s + 32]
                a = tok([r["context"] for r in sub], return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
                c = tok([r["current"] for r in sub], return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
                with torch.autocast(device_type="cuda", dtype=dtype, enabled=(device == "cuda")):
                    e = pool_last(enc(**a).last_hidden_state, a["attention_mask"]).float()
                    o = pool_last(enc(**c).last_hidden_state, c["attention_mask"]).float()
                dl, sl, _ = head(e, o)
                logits_all.append(dl.cpu()); shift_all.append(sl.cpu())
                y_all.extend(r["label"] for r in sub); sy_all.extend(r["shift"] for r in sub)
        preds = torch.cat(logits_all).argmax(-1).numpy()
        spreds = (torch.cat(shift_all).numpy() >= 0.0).astype(int)
        yy = np.array(y_all)
        ss = np.array(sy_all)
        pc_f1 = f1_score(yy, preds, labels=list(range(7)), average=None, zero_division=0)
        res = {
            "macro_f1": float(f1_score(yy, preds, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(yy, preds, average="weighted", zero_division=0)),
            "accuracy": float(accuracy_score(yy, preds)),
            "shift_f1": float(f1_score(ss, spreds, average="binary", zero_division=0)),
            "per_class_f1": {inv_labels[i]: float(pc_f1[i]) for i in range(7)},
            "n": int(len(yy)),
        }
        if with_preds:
            return res, preds, spreds
        return res

    records = []
    blind_preds = {}
    for seed in args.seeds:
        for kind in ("additive_128", "concat_288_nomult", "bilinear_nogate", "bilinear_full"):
            cpath = cache_dir / f"j50_{kind}_s{seed}.json"
            ppath = cache_dir / f"j50_{kind}_s{seed}_preds.npz"
            if cpath.exists() and ppath.exists():
                records.append(json.loads(cpath.read_text(encoding="utf-8")))
                z = np.load(ppath)
                blind_preds[(seed, kind)] = (z["preds"], z["spreds"])
                continue

            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            base = AutoModel.from_pretrained(args.model, dtype=dtype, low_cpu_mem_usage=True, local_files_only=True, use_kernels=False)
            base.config.use_cache = False
            if has_peft:
                lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none", target_modules=["q_proj", "v_proj"], task_type="FEATURE_EXTRACTION")
                enc = get_peft_model(base, lcfg)
            else:
                enc = _inject_exact_lora(base, r=8, lora_alpha=16, lora_dropout=0.05, target_modules=("q_proj", "v_proj"))
            if hasattr(enc, "gradient_checkpointing_enable"):
                enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            enc = enc.to(device)

            head = build_matched_head(kind, int(enc.config.hidden_size)).to(device)
            dom_head = torch.nn.Linear(head.feat_dim, 2).to(device)
            params = [p for p in enc.parameters() if p.requires_grad] + list(head.parameters()) + list(dom_head.parameters())
            opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=1e-3)
            counts = torch.bincount(torch.tensor([r["label"] for r in train_data]), minlength=7).float()
            w = (counts.sum() / counts.clamp_min(1)).pow(0.5); w = (w / w.mean()).to(device)
            ce = torch.nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
            bce = torch.nn.BCEWithLogitsLoss()

            best_wf1, best_h, best_e = -1.0, None, None
            t0 = time.time()
            for _ in range(3):
                enc.train(); head.train(); dom_head.train()
                perm = torch.randperm(len(train_data))
                for s in range(0, len(perm), 32):
                    sub = [train_data[int(i)] for i in perm[s : s + 32]]
                    a = tok([r["context"] for r in sub], return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
                    c = tok([r["current"] for r in sub], return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
                    with torch.autocast(device_type="cuda", dtype=dtype, enabled=(device == "cuda")):
                        e = pool_last(enc(**a).last_hidden_state, a["attention_mask"]).float()
                        o = pool_last(enc(**c).last_hidden_state, c["attention_mask"]).float()
                    y = torch.tensor([r["label"] for r in sub], device=device)
                    sy = torch.tensor([r["shift"] for r in sub], dtype=torch.float32, device=device)
                    d = torch.tensor([r["domain"] for r in sub], dtype=torch.long, device=device)
                    dl, sl, feat = head(e, o)
                    loss = ce(dl, y) + 0.25 * bce(sl, sy) + 0.05 * supcon(feat, y) + 0.05 * F.cross_entropy(dom_head(_GR.apply(feat)), d)
                    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                dev_m = eval_split(enc, head, meld_dev)
                if dev_m["weighted_f1"] > best_wf1:
                    best_wf1 = dev_m["weighted_f1"]
                    best_h = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                    best_e = {k: v.detach().cpu().clone() for k, v in enc.state_dict().items() if "lora_" in k}

            head.load_state_dict({k: v.to(device) for k, v in best_h.items()})
            cur_sd = enc.state_dict(); cur_sd.update({k: v.to(device) for k, v in best_e.items()}); enc.load_state_dict(cur_sd)
            m_dev_best = eval_split(enc, head, meld_dev)
            m_prefix = eval_split(enc, head, dd_prefix)
            m_blind, blind_p, blind_sp = eval_split(enc, head, dd_blind, with_preds=True)
            rec = {
                "seed": seed,
                "kind": kind,
                "lora_backend": "peft" if has_peft else "exact_pytorch_lora",
                "head_params": sum(p.numel() for p in head.parameters()),
                "lora_params": sum(p.numel() for n, p in enc.named_parameters() if p.requires_grad),
                "elapsed_s": round(time.time() - t0, 2),
                "meld_dev": m_dev_best,
                "meld_dev_wf1": best_wf1,
                "dd_prefix_1000": m_prefix,
                "dd_blind_after_1000": m_blind,
            }
            records.append(rec)
            blind_preds[(seed, kind)] = (blind_p, blind_sp)
            cpath.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            np.savez_compressed(ppath, preds=blind_p, spreds=blind_sp)
            print(json.dumps({"seed": seed, "kind": kind, "elapsed_s": rec["elapsed_s"], "meld_wf1": round(best_wf1, 4), "dd_blind_mf1": round(m_blind["macro_f1"], 4), "dd_blind_sf1": round(m_blind["shift_f1"], 4)}), flush=True)

            del base, enc, head, dom_head, opt, best_h, best_e
            if device == "cuda":
                torch.cuda.empty_cache()

    # Tabulate runs, summary, paired statistics, dialogue-clustered bootstrap, per-class F1, and manifest
    run_rows = []
    pc_rows = []
    for r in records:
        for split_name in ("meld_dev", "dd_prefix_1000", "dd_blind_after_1000"):
            m = r[split_name]
            run_rows.append({
                "seed": r["seed"], "kind": r["kind"], "split": split_name,
                "head_params": r["head_params"], "elapsed_s": r["elapsed_s"],
                "macro_f1": m["macro_f1"], "weighted_f1": m["weighted_f1"],
                "accuracy": m["accuracy"], "shift_f1": m["shift_f1"], "n": m["n"],
            })
            for emo, f1v in m["per_class_f1"].items():
                pc_rows.append({"seed": r["seed"], "kind": r["kind"], "split": split_name, "emotion": emo, "f1": f1v})

    df_runs = pd.DataFrame(run_rows)
    df_runs.to_csv(RESULTS_DIR / "j50_gpu_factorial_runs.csv", index=False)

    df_sum = df_runs.groupby(["split", "kind"], as_index=False).agg(
        head_params=("head_params", "first"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
        weighted_f1_mean=("weighted_f1", "mean"), weighted_f1_sd=("weighted_f1", "std"),
        accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        shift_f1_mean=("shift_f1", "mean"), shift_f1_sd=("shift_f1", "std"),
    )
    df_sum.to_csv(RESULTS_DIR / "j50_gpu_factorial_summary.csv", index=False)

    df_pc = pd.DataFrame(pc_rows)
    df_pc.groupby(["split", "kind", "emotion"], as_index=False).agg(f1_mean=("f1", "mean"), f1_sd=("f1", "std")).to_csv(
        RESULTS_DIR / "j50_gpu_factorial_per_class_f1.csv", index=False
    )

    # Seed-level paired tests & dialogue-clustered bootstrap 95% CIs on blind DailyDialog
    yy_blind = np.array([x["label"] for x in dd_blind])
    ss_blind = np.array([x["shift"] for x in dd_blind])
    dialog_ids = [str(x["dialog_id"]) for x in dd_blind]
    uniq_dids = sorted(set(dialog_ids))
    did_to_idx = {d: [] for d in uniq_dids}
    for idx_row, d in enumerate(dialog_ids):
        did_to_idx[d].append(idx_row)
    did_idx_lists = [np.array(did_to_idx[d], dtype=np.int64) for d in uniq_dids]

    paired_rows = []
    for split_name in ("meld_dev", "dd_prefix_1000", "dd_blind_after_1000"):
        sub = df_runs[df_runs["split"] == split_name]
        for a_kind, b_kind in [
            ("bilinear_full", "concat_288_nomult"),
            ("bilinear_full", "bilinear_nogate"),
            ("bilinear_full", "additive_128"),
            ("bilinear_nogate", "concat_288_nomult"),
        ]:
            for metric in ("macro_f1", "weighted_f1", "accuracy", "shift_f1"):
                va = np.array([float(sub[(sub["kind"] == a_kind) & (sub["seed"] == s)][metric].iloc[0]) for s in args.seeds])
                vb = np.array([float(sub[(sub["kind"] == b_kind) & (sub["seed"] == s)][metric].iloc[0]) for s in args.seeds])
                diff = va - vb
                sd = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
                t_stat, t_p = stats.ttest_rel(va, vb) if len(diff) > 1 and sd > 0 else (float("nan"), float("nan"))
                try:
                    w_stat, w_p = stats.wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
                except Exception:
                    w_stat, w_p = float("nan"), float("nan")
                row = {
                    "split": split_name, "contrast": f"{a_kind} - {b_kind}", "metric": metric,
                    "n_seeds": len(args.seeds), "mean_diff": float(diff.mean()), "sd_diff": sd,
                    "wins": int((diff > 0).sum()), "t_stat": float(t_stat), "t_pvalue": float(t_p),
                    "wilcoxon_stat": float(w_stat), "wilcoxon_pvalue": float(w_p),
                }
                if split_name == "dd_blind_after_1000":
                    rng = np.random.default_rng(202612)
                    boot_diffs = []
                    for _ in range(1000):
                        sampled_dids = rng.integers(0, len(did_idx_lists), size=len(did_idx_lists))
                        b_idx = np.concatenate([did_idx_lists[k] for k in sampled_dids])
                        yb, sb = yy_blind[b_idx], ss_blind[b_idx]
                        seed_d = []
                        for s in args.seeds:
                            pa, spa = blind_preds[(s, a_kind)]
                            pb, spb = blind_preds[(s, b_kind)]
                            if metric == "macro_f1":
                                ma = f1_score(yb, pa[b_idx], average="macro", zero_division=0)
                                mb = f1_score(yb, pb[b_idx], average="macro", zero_division=0)
                            elif metric == "weighted_f1":
                                ma = f1_score(yb, pa[b_idx], average="weighted", zero_division=0)
                                mb = f1_score(yb, pb[b_idx], average="weighted", zero_division=0)
                            elif metric == "accuracy":
                                ma = accuracy_score(yb, pa[b_idx])
                                mb = accuracy_score(yb, pb[b_idx])
                            else:
                                ma = f1_score(sb, spa[b_idx], average="binary", zero_division=0)
                                mb = f1_score(sb, spb[b_idx], average="binary", zero_division=0)
                            seed_d.append(ma - mb)
                        boot_diffs.append(float(np.mean(seed_d)))
                    row["dialog_cluster_ci95_low"] = float(np.quantile(boot_diffs, 0.025))
                    row["dialog_cluster_ci95_high"] = float(np.quantile(boot_diffs, 0.975))
                paired_rows.append(row)
    pd.DataFrame(paired_rows).to_csv(RESULTS_DIR / "j50_gpu_factorial_paired_stats.csv", index=False)

    with open(RESULTS_DIR / "j50_gpu_factorial_report.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "seeds": args.seeds,
                "dd_prefix_n": len(dd_prefix),
                "dd_blind_n": len(dd_blind),
                "dd_blind_dialogues": len(uniq_dids),
                "records": records,
                "paired_stats": paired_rows,
            },
            f,
            indent=2,
        )

    manifest = {}
    for p in sorted(RESULTS_DIR.glob("*")):
        if p.is_file() and p.name != "manifest_sha256.json":
            manifest[p.name] = {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    (RESULTS_DIR / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nJ50 GPU FACTORIAL COMPLETE: {len(records)} runs, {len(manifest)} files in manifest_sha256.json", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--seeds", nargs="+", type=int, default=[17, 71, 83])
    ap.add_argument("--meld-dir", type=Path, default=DEFAULT_MELD_DIR)
    ap.add_argument("--dd-zip", type=Path, default=DEFAULT_DD_ZIP)
    ap.add_argument("--dry-run", action="store_true", help="CPU dataset & syntax verification only")
    args = ap.parse_args()
    if args.dry_run:
        m_tr = load_meld_examples(args.meld_dir / "train_sent_emo.csv", cap=1200)
        m_dev = load_meld_examples(args.meld_dir / "dev_sent_emo.csv")
        dd_te = load_dailydialog_split(args.dd_zip, "test")
        print(json.dumps({"meld_train": len(m_tr), "meld_dev": len(m_dev), "dd_prefix": min(1000, len(dd_te)), "dd_blind_after_1000": max(0, len(dd_te) - 1000)}, indent=2))
        return
    run_gpu_factorial(args)


if __name__ == "__main__":
    main()
