"""Black-box acceptance tests for M3 experimental tables, manifests, AST hygiene, and colab_repo."""
from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Set

import nbformat
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
EXP_DIR = PROJECT_ROOT / "experiments"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
RESULTS_DIR = PROJECT_ROOT / "results"
COLAB_DIR = PROJECT_ROOT / "colab_repo"

EXPECTED_TABLE_COUNTS: Dict[str, int] = {
    "protocol1_indomain_summary.csv": 70,
    "protocol1_paired_bootstrap_cis.csv": 240,
    "protocol1_minority_class_f1.csv": 490,
    "protocol2_zeroshot_summary.csv": 56,
    "protocol2_zeroshot_paired_cis.csv": 108,
    "protocol3_adaptation_budget.csv": 160,
    "protocol3_ablations.csv": 90,
    "protocol3_profiling.csv": 14,
    "tier3_e2e_factorial_summary.csv": 30,
    "tier3_e2e_paired_cis.csv": 96,
}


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


def test_src_and_experiments_ast_zero_silent_fallbacks() -> None:
    """Confirm 0 silent fallbacks (.get(..., 0), .fillna(0), except: pass) in src/ and experiments/."""
    py_files = sorted(list(SRC_DIR.rglob("*.py")) + list(EXP_DIR.rglob("*.py")))
    expected_exp = {
        "smoke_test.py",
        "run_backbone_extract.py",
        "run_all_protocols.py",
        "run_e2e_lora_factorial.py",
        "build_tables_and_stats.py",
    }
    assert expected_exp.issubset({p.name for p in EXP_DIR.glob("*.py")})
    assert (SRC_DIR / "datasets_erc.py").is_file()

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


def test_all_10_tables_exist_with_exact_rows_and_valid_nan_inf_policy() -> None:
    """Verify all 10 tables exist, match exact row counts, have 0 infs, and only permitted NaNs."""
    assert TABLES_DIR.is_dir(), f"Missing tables directory: {TABLES_DIR}"
    actual_csvs = {p.name for p in TABLES_DIR.glob("*.csv")}
    assert actual_csvs == set(EXPECTED_TABLE_COUNTS.keys())

    allowed_nan_cols: Dict[str, Set[str]] = {
        "protocol2_zeroshot_summary.csv": {"shift_f1_5class_mean", "shift_f1_5class_sd"},
        "protocol3_adaptation_budget.csv": {
            "shift_f1_5class_mean",
            "shift_f1_5class_sd",
            "native7_macro_f1_mean",
            "native7_macro_f1_sd",
            "native7_weighted_f1_mean",
            "native7_accuracy_mean",
        },
        "tier3_e2e_factorial_summary.csv": {
            "gate_mean_avg",
            "gate_min_avg",
            "gate_min_worst_seed",
            "gate_std_avg",
        },
    }

    for fname, exp_rows in EXPECTED_TABLE_COUNTS.items():
        path = TABLES_DIR / fname
        df = pd.read_csv(path)
        assert len(df) == exp_rows, f"{fname}: got {len(df)} rows, expected {exp_rows}"
        assert len(df.columns) > 0

        # Zero +/-inf in any numeric column
        num_cols = df.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            vals = df[col].to_numpy(dtype=np.float64)
            assert not np.isinf(vals).any(), f"{fname}.{col} contains inf"

        # Check NaNs strictly against domain rules
        permitted = allowed_nan_cols.get(fname, set())
        for col in df.columns:
            has_na = bool(df[col].isna().any())
            if col not in permitted:
                assert not has_na, f"{fname}.{col} has unexpected NaN(s)"

        if fname == "protocol2_zeroshot_summary.csv":
            is_emory = df["eval_corpus"] == "emorynlp"
            for col in permitted:
                assert df.loc[is_emory, col].notna().all(), f"{fname}.{col} must be non-NaN on emorynlp"
                assert df.loc[~is_emory, col].isna().all(), f"{fname}.{col} must be NaN off emorynlp"

        elif fname == "protocol3_adaptation_budget.csv":
            assert set(df["budget"].astype(str).unique()) == {"0", "500", "1200", "full"}
            is_emory = df["target_corpus"] == "emorynlp"
            is_b_pos = df["budget"].astype(str) != "0"
            for col in ("shift_f1_5class_mean", "shift_f1_5class_sd"):
                assert df.loc[is_emory, col].notna().all()
                assert df.loc[~is_emory, col].isna().all()
            for col in (
                "native7_macro_f1_mean",
                "native7_macro_f1_sd",
                "native7_weighted_f1_mean",
                "native7_accuracy_mean",
            ):
                expect_valid = is_emory & is_b_pos
                assert df.loc[expect_valid, col].notna().all()
                assert df.loc[~expect_valid, col].isna().all()

        elif fname == "tier3_e2e_factorial_summary.csv":
            is_gated = df["model"].isin(["bilinear_gated", "dsa_bilinear"])
            for col in permitted:
                assert df.loc[is_gated, col].notna().all()
                assert df.loc[~is_gated, col].isna().all()


def test_gate_floor_empirical_invariant_tier3_and_ablations() -> None:
    """Verify DSA-Bilinear maintains gate_min >= 0.50 while unbounded gamma_min=0 drops < 0.25."""
    t3 = pd.read_csv(TABLES_DIR / "tier3_e2e_factorial_summary.csv")
    dsa_rows = t3[t3["model"] == "dsa_bilinear"]
    bg_rows = t3[t3["model"] == "bilinear_gated"]
    assert len(dsa_rows) == 6
    assert len(bg_rows) == 6
    assert (dsa_rows["gate_min_worst_seed"] >= 0.50).all()
    assert (bg_rows["gate_min_worst_seed"] < 0.25).all()

    abl = pd.read_csv(TABLES_DIR / "protocol3_ablations.csv")
    g0_rows = abl[abl["gamma_min"] == 0.0]
    g05_plus = abl[abl["gamma_min"] >= 0.5]
    assert len(g0_rows) == 10
    assert len(g05_plus) > 0
    assert (g0_rows["gate_min_at_best"] < 0.25).all()
    assert (g05_plus["gate_min_at_best"] >= 0.50).all()
    assert (g05_plus["gate_min_at_best"] >= g05_plus["gamma_min"] - 1e-6).all()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def test_manifest_sha256_spot_check_all_tables() -> None:
    """Verify results/manifest_sha256.json exists and matches all results/tables/*.csv hashes."""
    manifest_path = RESULTS_DIR / "manifest_sha256.json"
    assert manifest_path.is_file(), f"Missing manifest: {manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["schema_version"] == "1.0"
    assert manifest["bootstrap_reps"] == 1000
    files_map = manifest["files"]
    assert manifest["file_count"] == len(files_map)

    for fname in EXPECTED_TABLE_COUNTS:
        rel_key = f"tables/{fname}"
        assert rel_key in files_map, f"Missing {rel_key} in manifest_sha256.json"
        disk_path = TABLES_DIR / fname
        entry = files_map[rel_key]
        assert entry["size_bytes"] == disk_path.stat().st_size
        assert entry["sha256"] == _sha256_file(disk_path)

    epoch_log_path = RESULTS_DIR / "raw" / "epoch_logs.csv"
    if epoch_log_path.is_file():
        assert "raw/epoch_logs.csv" in files_map
        entry = files_map["raw/epoch_logs.csv"]
        assert entry["size_bytes"] == epoch_log_path.stat().st_size
        assert entry["sha256"] == _sha256_file(epoch_log_path)


def test_colab_repo_notebook_and_hygiene() -> None:
    """Verify reproduce_colab.ipynb nbformat + ast.parse and zero leaked paths/secrets in colab_repo."""
    nb_path = COLAB_DIR / "reproduce_colab.ipynb"
    assert nb_path.is_file(), f"Missing notebook: {nb_path}"

    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 3
    for idx, cell in enumerate(code_cells):
        ast.parse(cell.source, filename=f"reproduce_colab.ipynb#cell{idx}")

    forbidden_patterns = [
        re.compile(r"D:[\\/]+AI_WORK", re.IGNORECASE),
        re.compile(r"C:[\\/]+Users", re.IGNORECASE),
        re.compile(r"\bhf_[A-Za-z0-9]{12,}"),
        re.compile(r"\bghp_[A-Za-z0-9]{12,}"),
        re.compile(r"\bgithub_pat_[A-Za-z0-9_]{12,}"),
        re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    ]

    text_exts = {".py", ".ipynb", ".md", ".txt", ".cff", ".json", ""}
    checked_files = 0
    for path in sorted(COLAB_DIR.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in text_exts and path.name not in (".gitignore", "LICENSE"):
            continue
        checked_files += 1
        content = path.read_text(encoding="utf-8")
        rel = path.relative_to(PROJECT_ROOT).as_posix()
        for pat in forbidden_patterns:
            match = pat.search(content)
            assert match is None, f"Forbidden pattern {pat.pattern!r} found in {rel}: {match.group(0)!r}"

    assert checked_files >= 5
