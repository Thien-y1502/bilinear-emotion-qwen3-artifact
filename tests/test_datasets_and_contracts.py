"""Black-box acceptance tests for multi-corpus ERC data loading and fail-closed contracts.

Covers SPEC.md Sections 1.2 & 3:
1. Exact split counts across all 4 corpora (5 sub-domains x 3 splits).
2. Unified `shift_valid` invariant across all 15 splits.
3. Zero future-turn leakage in `context_text` and `causal_ctx_indices` (window <= 9).
4. EmotionLines `non-neutral` preservation in context while masked out of evaluation.
5. EmoryNLP 5-class intersection mapping (`eval_mask_5class`) masking `peaceful` and `powerful`.
6. Static AST check confirming zero silent fallbacks across `src/`.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets_erc import (  # noqa: E402
    CANONICAL_7_LABELS,
    CANONICAL_7_NAMES,
    CONTEXT_WINDOW,
    EMORY_5CLASS_MAP,
    EMORY_WILLCOX_LABELS,
    MELD_TO_5CLASS_INDICES,
    SHARED_5CLASS_NAMES,
    TurnRecord,
    load_corpus,
    load_corpus_split,
)

EXPECTED_COUNTS: List[Tuple[str, str, int, int, int]] = [
    ("meld", "train", 9989, 9989, 1038),
    ("meld", "dev", 1109, 1109, 114),
    ("meld", "test", 2610, 2610, 280),
    ("dailydialog", "train", 87170, 87170, 11118),
    ("dailydialog", "dev", 8069, 8069, 1000),
    ("dailydialog", "test", 7740, 7740, 1000),
    ("emorynlp", "train", 9934, 9934, 713),
    ("emorynlp", "dev", 1344, 1344, 99),
    ("emorynlp", "test", 1328, 1328, 85),
    ("friends", "train", 10561, 8544, 720),
    ("friends", "dev", 1178, 964, 80),
    ("friends", "test", 2764, 2223, 200),
    ("emotionpush", "train", 10733, 9669, 720),
    ("emotionpush", "dev", 1202, 1081, 80),
    ("emotionpush", "test", 2807, 2574, 200),
]

ALL_CORPORA = ("meld", "dailydialog", "emorynlp", "friends", "emotionpush")
ALL_SPLITS = ("train", "dev", "test")


@pytest.fixture(scope="module")
def loaded_all() -> Dict[Tuple[str, str], List[TurnRecord]]:
    """Load all 5 sub-domains x 3 splits once per test module."""
    cache: Dict[Tuple[str, str], List[TurnRecord]] = {}
    for corpus in ALL_CORPORA:
        splits = load_corpus(corpus, data_root=DATA_DIR)
        assert set(splits.keys()) == set(ALL_SPLITS)
        for split in ALL_SPLITS:
            cache[(corpus, split)] = splits[split]
    return cache


@pytest.mark.parametrize(
    "corpus,split,exp_total,exp_valid,exp_dlgs",
    EXPECTED_COUNTS,
    ids=[f"{c}-{s}" for c, s, _, _, _ in EXPECTED_COUNTS],
)
def test_exact_split_counts(
    loaded_all: Dict[Tuple[str, str], List[TurnRecord]],
    corpus: str,
    split: str,
    exp_total: int,
    exp_valid: int,
    exp_dlgs: int,
) -> None:
    """Verify exact utterance, valid-7-class, and dialogue counts for every split."""
    records = loaded_all[(corpus, split)]
    n_total = len(records)
    n_valid = sum(1 for r in records if r.eval_mask)
    n_dlgs = len({r.dialog_id for r in records})

    assert n_total == exp_total, f"{corpus}/{split}: total {n_total} != {exp_total}"
    assert n_valid == exp_valid, f"{corpus}/{split}: valid {n_valid} != {exp_valid}"
    assert n_dlgs == exp_dlgs, f"{corpus}/{split}: dialogues {n_dlgs} != {exp_dlgs}"


@pytest.mark.parametrize(
    "corpus,alias,canonical",
    [
        ("emorynlp", "trn", "train"),
        ("emorynlp", "tst", "test"),
        ("dailydialog", "val", "dev"),
        ("dailydialog", "validation", "dev"),
    ],
)
def test_split_aliases_and_fail_closed_errors(
    corpus: str, alias: str, canonical: str
) -> None:
    """Verify supported split aliases and fail-closed errors on bad inputs."""
    recs = load_corpus_split(corpus, alias, data_root=DATA_DIR)
    assert all(r.split == canonical for r in recs)

    with pytest.raises(ValueError):
        load_corpus_split("unknown_corpus", "test", data_root=DATA_DIR)
    with pytest.raises(ValueError):
        load_corpus_split("meld", "unknown_split", data_root=DATA_DIR)
    with pytest.raises(FileNotFoundError):
        load_corpus_split("meld", "test", data_root=DATA_DIR / "__missing_dir__")


@pytest.mark.parametrize(
    "corpus,split",
    [(c, s) for c in ALL_CORPORA for s in ALL_SPLITS],
    ids=[f"{c}-{s}" for c in ALL_CORPORA for s in ALL_SPLITS],
)
def test_unified_shift_valid_invariant(
    loaded_all: Dict[Tuple[str, str], List[TurnRecord]],
    corpus: str,
    split: str,
) -> None:
    """Verify t==0 => shift_valid==False and shift_valid == (t>0 and prev_eval and cur_eval)."""
    records = loaded_all[(corpus, split)]
    prev_record: TurnRecord | None = None
    seen_dialog_ids: set[str] = set()

    for r in records:
        if r.turn_idx == 0:
            assert r.dialog_id not in seen_dialog_ids, (
                f"Non-contiguous dialog_id {r.dialog_id} in {corpus}/{split}"
            )
            seen_dialog_ids.add(r.dialog_id)
            assert r.shift_valid is False
            assert r.shift_label == 0
            assert r.shift_valid_5class is False
            assert r.shift_label_5class == 0
        else:
            assert prev_record is not None
            assert r.dialog_id == prev_record.dialog_id
            assert r.turn_idx == prev_record.turn_idx + 1

            expected_shift_valid = bool(prev_record.eval_mask and r.eval_mask)
            expected_shift_label = int(
                expected_shift_valid and (r.label != prev_record.label)
            )
            assert r.shift_valid is expected_shift_valid
            assert r.shift_label == expected_shift_label

            expected_shift_valid_5 = bool(
                prev_record.eval_mask_5class and r.eval_mask_5class
            )
            expected_shift_label_5 = int(
                expected_shift_valid_5 and (r.label_5class != prev_record.label_5class)
            )
            assert r.shift_valid_5class is expected_shift_valid_5
            assert r.shift_label_5class == expected_shift_label_5

        prev_record = r


@pytest.mark.parametrize(
    "corpus,split",
    [(c, s) for c in ALL_CORPORA for s in ALL_SPLITS],
    ids=[f"{c}-{s}" for c in ALL_CORPORA for s in ALL_SPLITS],
)
def test_zero_future_leakage_and_causal_window(
    loaded_all: Dict[Tuple[str, str], List[TurnRecord]],
    corpus: str,
    split: str,
) -> None:
    """Verify zero future-turn leakage in context_text & causal_ctx_indices (window <= 9)."""
    records = loaded_all[(corpus, split)]
    max_window = CONTEXT_WINDOW + 1
    assert max_window == 9

    for idx, r in enumerate(records):
        win = r.causal_ctx_indices
        assert 1 <= len(win) <= max_window
        assert win[-1] == idx
        assert all(0 <= j <= idx for j in win)

        # Strictly contiguous chronological window within the same dialogue
        expected_len = min(r.turn_idx + 1, max_window)
        assert len(win) == expected_len
        assert win == list(range(idx - expected_len + 1, idx + 1))

        assert len(r.causal_ctx_speakers) == len(win)
        for pos, j in enumerate(win):
            src_turn = records[j]
            assert src_turn.dialog_id == r.dialog_id
            assert src_turn.turn_idx <= r.turn_idx
            assert src_turn.speaker == r.causal_ctx_speakers[pos]

        if r.turn_idx == 0:
            assert len(win) == 1
            assert r.context_text == "[NO_PREVIOUS_TURN]"
        else:
            expected_ctx = " ".join(records[j].current_text for j in win[:-1])
            assert r.context_text == expected_ctx


@pytest.mark.parametrize("corpus", ["friends", "emotionpush"])
@pytest.mark.parametrize("split", ALL_SPLITS)
def test_emotionlines_non_neutral_in_context_but_masked(
    loaded_all: Dict[Tuple[str, str], List[TurnRecord]],
    corpus: str,
    split: str,
) -> None:
    """Verify EmotionLines `non-neutral` turns stay in causal context while eval_mask==False."""
    json_path = DATA_DIR / "emotionlines" / f"{corpus}.{split}.json"
    raw_dialogues = json.loads(json_path.read_text(encoding="utf-8"))
    raw_non_neutral = sum(
        1
        for dlg in raw_dialogues
        for u in dlg
        if str(u["emotion"]).strip().lower() == "non-neutral"
    )
    assert raw_non_neutral > 0

    records = loaded_all[(corpus, split)]
    masked_indices = [i for i, r in enumerate(records) if not r.eval_mask]
    assert len(masked_indices) == raw_non_neutral

    observed_followed_by_next = 0
    for idx in masked_indices:
        r = records[idx]
        assert r.eval_mask is False
        assert r.label == -1
        assert r.eval_mask_5class is False
        assert r.label_5class == -1
        assert r.shift_valid is False
        assert r.shift_label == 0

        # Next turn in the same dialogue must include this non-neutral turn in its causal context
        # while keeping shift_valid == False across the masked boundary.
        if idx + 1 < len(records) and records[idx + 1].dialog_id == r.dialog_id:
            nxt = records[idx + 1]
            observed_followed_by_next += 1
            assert idx in nxt.causal_ctx_indices[:-1]
            assert r.current_text in nxt.context_text
            assert nxt.shift_valid is False
            assert nxt.shift_label == 0
            assert nxt.shift_valid_5class is False
            assert nxt.shift_label_5class == 0

    assert observed_followed_by_next > 0


@pytest.mark.parametrize("split", ALL_SPLITS)
def test_emorynlp_5class_intersection_mapping(
    loaded_all: Dict[Tuple[str, str], List[TurnRecord]],
    split: str,
) -> None:
    """Verify EmoryNLP maps ONLY {neutral, joyful, scared, sad, mad} and masks {peaceful, powerful}."""
    file_sp = {"train": "trn", "dev": "dev", "test": "tst"}[split]
    json_path = DATA_DIR / "emorynlp" / f"emotion-detection-{file_sp}.json"
    payload = json.loads(json_path.read_text(encoding="utf-8"))

    raw_emotions: List[str] = [
        str(u["emotion"]).strip().lower()
        for ep in payload["episodes"]
        for sc in ep["scenes"]
        for u in sc["utterances"]
    ]
    records = loaded_all[("emorynlp", split)]
    assert len(records) == len(raw_emotions)

    # Verify canonical MELD -> 5-class alignment matches SHARED_5CLASS_NAMES
    assert SHARED_5CLASS_NAMES == ["neutral", "joy", "fear", "sadness", "anger"]
    assert [CANONICAL_7_NAMES[i] for i in MELD_TO_5CLASS_INDICES] == SHARED_5CLASS_NAMES
    assert [CANONICAL_7_LABELS[name] for name in SHARED_5CLASS_NAMES] == MELD_TO_5CLASS_INDICES

    allowed_5class = {"neutral", "joyful", "scared", "sad", "mad"}
    masked_2class = {"peaceful", "powerful"}
    seen_emotions = set()

    for rec, raw_emo in zip(records, raw_emotions):
        seen_emotions.add(raw_emo)
        assert rec.eval_mask is True
        assert rec.label == EMORY_WILLCOX_LABELS[raw_emo]

        if raw_emo in allowed_5class:
            assert rec.eval_mask_5class is True
            assert rec.label_5class == EMORY_5CLASS_MAP[raw_emo]
            assert 0 <= rec.label_5class < 5
        elif raw_emo in masked_2class:
            assert rec.eval_mask_5class is False
            assert rec.label_5class == -1
        else:
            pytest.fail(f"Unexpected EmoryNLP raw emotion: {raw_emo!r}")

    assert seen_emotions == allowed_5class | masked_2class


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


def test_src_ast_zero_silent_fallbacks() -> None:
    """Static AST check across `src/`: zero `.get(..., 0)`, zero `.fillna(0)`, zero `except: pass`."""
    py_files = sorted(SRC_DIR.rglob("*.py"))
    assert py_files, f"No Python files found under {SRC_DIR}"
    assert (SRC_DIR / "datasets_erc.py") in py_files

    violations: List[str] = []
    for path in py_files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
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
