"""Official multi-corpus ERC readers, label mappings, causal windows, and shift masks.

Supports 4 corpora (5 sub-domains):
  - MELD (7 canonical Ekman+neutral classes)
  - DailyDialog (7 canonical Ekman+neutral classes)
  - EmoryNLP (7 native Willcox classes + 5-class Ekman-Willcox intersection)
  - EmotionLines: Friends & EmotionPush (7 canonical classes + context-preserving non-neutral mask)

Fail-closed policy: zero silent fallbacks, zero `.get(..., 0)`, zero `.fillna(0)`,
and strict assertions on official utterance, dialogue, and valid-label counts.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DATA_ROOT_DEFAULT = Path(__file__).resolve().parent.parent / "data"

CANONICAL_7_LABELS: Dict[str, int] = {
    "neutral": 0,
    "surprise": 1,
    "fear": 2,
    "sadness": 3,
    "joy": 4,
    "disgust": 5,
    "anger": 6,
}
CANONICAL_7_NAMES: List[str] = [
    "neutral",
    "surprise",
    "fear",
    "sadness",
    "joy",
    "disgust",
    "anger",
]

# DailyDialog integer IDs -> Canonical 7-class IDs
# Native DD: 0=no_emotion, 1=anger, 2=disgust, 3=fear, 4=happiness, 5=sadness, 6=surprise
DAILYDIALOG_ID_TO_CANONICAL: Dict[int, int] = {
    0: 0,  # neutral
    1: 6,  # anger
    2: 5,  # disgust
    3: 2,  # fear
    4: 4,  # joy / happiness
    5: 3,  # sadness
    6: 1,  # surprise
}

# EmoryNLP native Willcox 7-class taxonomy
EMORY_WILLCOX_LABELS: Dict[str, int] = {
    "neutral": 0,
    "joyful": 1,
    "peaceful": 2,
    "powerful": 3,
    "scared": 4,
    "mad": 5,
    "sad": 6,
}
EMORY_WILLCOX_NAMES: List[str] = [
    "neutral",
    "joyful",
    "peaceful",
    "powerful",
    "scared",
    "mad",
    "sad",
]

# Shared 5-class Ekman-Willcox intersection
SHARED_5CLASS_NAMES: List[str] = ["neutral", "joy", "fear", "sadness", "anger"]
# Indices into MELD/canonical 7-class logits matching SHARED_5CLASS_NAMES
MELD_TO_5CLASS_INDICES: List[int] = [0, 4, 2, 3, 6]

EMORY_5CLASS_MAP: Dict[str, int] = {
    "neutral": 0,
    "joyful": 1,
    "scared": 2,
    "sad": 3,
    "mad": 4,
}
CANONICAL_TO_5CLASS_MAP: Dict[int, int] = {
    0: 0,  # neutral
    4: 1,  # joy
    2: 2,  # fear
    3: 3,  # sadness
    6: 4,  # anger
}

CONTEXT_WINDOW = 8

# Exact expected split statistics: (total_utterances, valid_7class_utterances, dialogues)
EXPECTED_SPLIT_COUNTS: Dict[Tuple[str, str], Tuple[int, int, int]] = {
    ("meld", "train"): (9989, 9989, 1038),
    ("meld", "dev"): (1109, 1109, 114),
    ("meld", "test"): (2610, 2610, 280),
    ("dailydialog", "train"): (87170, 87170, 11118),
    ("dailydialog", "dev"): (8069, 8069, 1000),
    ("dailydialog", "test"): (7740, 7740, 1000),
    ("emorynlp", "train"): (9934, 9934, 713),
    ("emorynlp", "dev"): (1344, 1344, 99),
    ("emorynlp", "test"): (1328, 1328, 85),
    ("friends", "train"): (10561, 8544, 720),
    ("friends", "dev"): (1178, 964, 80),
    ("friends", "test"): (2764, 2223, 200),
    ("emotionpush", "train"): (10733, 9669, 720),
    ("emotionpush", "dev"): (1202, 1081, 80),
    ("emotionpush", "test"): (2807, 2574, 200),
}

SPLIT_ALIASES: Dict[str, str] = {
    "train": "train",
    "trn": "train",
    "dev": "dev",
    "val": "dev",
    "validation": "dev",
    "test": "test",
    "tst": "test",
}


@dataclass(frozen=True)
class TurnRecord:
    """Unified turn record across all 4 corpora (5 sub-domains)."""

    corpus: str
    split: str
    dialog_id: str
    turn_idx: int
    speaker: str
    context_text: str
    current_text: str
    label: int
    eval_mask: bool
    shift_label: int
    shift_valid: bool
    causal_ctx_indices: List[int]
    causal_ctx_speakers: List[str]
    label_5class: int
    eval_mask_5class: bool
    shift_label_5class: int
    shift_valid_5class: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def normalize_split_name(split: str) -> str:
    key = split.strip().lower()
    if key not in SPLIT_ALIASES:
        raise ValueError(f"Unsupported split name: {split!r}")
    return SPLIT_ALIASES[key]


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required dataset file missing: {path}")
    return path


def _build_dialogue_turns(
    corpus: str,
    split: str,
    dialogues: Sequence[Tuple[str, List[Tuple[str, str, int, bool, int, bool]]]],
) -> List[TurnRecord]:
    """Construct TurnRecord list with causal context, causal indices, and unified shift masks.

    Each dialogue entry is `(dialog_id, [(speaker, utterance, label, eval_mask, label_5class, eval_mask_5class), ...])`.
    """
    records: List[TurnRecord] = []
    for dialog_id, turns in dialogues:
        if not turns:
            raise ValueError(f"Empty dialogue {dialog_id!r} in {corpus}/{split}")
        base_global_idx = len(records)
        history: List[Tuple[str, str]] = []
        for turn_idx, (speaker, utt, label, eval_mask, label_5, eval_mask_5) in enumerate(turns):
            if not speaker or not utt:
                raise ValueError(
                    f"Empty speaker or utterance at {corpus}/{split}/{dialog_id} turn {turn_idx}: "
                    f"speaker={speaker!r}, utt={utt!r}"
                )
            ctx_slice = history[-CONTEXT_WINDOW:]
            context_text = (
                " ".join(f"{s}: {u}" for s, u in ctx_slice)
                if ctx_slice
                else "[NO_PREVIOUS_TURN]"
            )
            current_text = f"{speaker}: {utt}"

            if turn_idx > 0:
                _, _, prev_label, prev_eval, prev_label_5, prev_eval_5 = turns[turn_idx - 1]
                shift_valid = bool(prev_eval and eval_mask)
                shift_label = int(shift_valid and (label != prev_label))
                shift_valid_5 = bool(prev_eval_5 and eval_mask_5)
                shift_label_5 = int(shift_valid_5 and (label_5 != prev_label_5))
            else:
                shift_valid = False
                shift_label = 0
                shift_valid_5 = False
                shift_label_5 = 0

            win_start = max(0, turn_idx - CONTEXT_WINDOW)
            causal_ctx_indices = [
                base_global_idx + j for j in range(win_start, turn_idx + 1)
            ]
            causal_ctx_speakers = [turns[j][0] for j in range(win_start, turn_idx + 1)]

            records.append(
                TurnRecord(
                    corpus=corpus,
                    split=split,
                    dialog_id=dialog_id,
                    turn_idx=turn_idx,
                    speaker=speaker,
                    context_text=context_text,
                    current_text=current_text,
                    label=label,
                    eval_mask=eval_mask,
                    shift_label=shift_label,
                    shift_valid=shift_valid,
                    causal_ctx_indices=causal_ctx_indices,
                    causal_ctx_speakers=causal_ctx_speakers,
                    label_5class=label_5,
                    eval_mask_5class=eval_mask_5,
                    shift_label_5class=shift_label_5,
                    shift_valid_5class=shift_valid_5,
                )
            )
            history.append((speaker, utt))
    return records


def _assert_expected_counts(
    corpus: str,
    split: str,
    records: Sequence[TurnRecord],
    n_dialogues: int,
) -> None:
    expected = EXPECTED_SPLIT_COUNTS[(corpus, split)]
    n_total = len(records)
    n_valid = sum(1 for r in records if r.eval_mask)
    if (n_total, n_valid, n_dialogues) != expected:
        raise AssertionError(
            f"Count mismatch for {corpus}/{split}: got (total={n_total}, valid={n_valid}, dlgs={n_dialogues}), "
            f"expected {expected}"
        )


def load_meld(split: str, data_root: Path = DATA_ROOT_DEFAULT) -> List[TurnRecord]:
    sp = normalize_split_name(split)
    csv_path = _require_file(data_root / "meld" / f"{sp}_sent_emo.csv")
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty MELD CSV: {csv_path}")

    grouped: Dict[int, List[Tuple[int, str, str, int, int]]] = {}
    for row in rows:
        did = int(row["Dialogue_ID"])
        uid = int(row["Utterance_ID"])
        speaker = str(row["Speaker"]).strip()
        utt = str(row["Utterance"]).strip()
        emo = str(row["Emotion"]).strip().lower()
        if emo not in CANONICAL_7_LABELS:
            raise ValueError(f"Unexpected MELD emotion {emo!r} in {csv_path}")
        y = CANONICAL_7_LABELS[emo]
        y5 = CANONICAL_TO_5CLASS_MAP[y] if y in CANONICAL_TO_5CLASS_MAP else -1
        grouped.setdefault(did, []).append((uid, speaker, utt, y, y5))

    dialogues = []
    for did in sorted(grouped.keys()):
        items = sorted(grouped[did], key=lambda x: x[0])
        turns = [
            (speaker, utt, y, True, y5, y5 >= 0)
            for _, speaker, utt, y, y5 in items
        ]
        dialogues.append((f"meld_{sp}_{did}", turns))

    records = _build_dialogue_turns("meld", sp, dialogues)
    _assert_expected_counts("meld", sp, records, len(dialogues))
    return records


def load_dailydialog(split: str, data_root: Path = DATA_ROOT_DEFAULT) -> List[TurnRecord]:
    sp = normalize_split_name(split)
    zip_name = "validation" if sp == "dev" else sp
    outer_path = _require_file(data_root / "dailydialog" / "ijcnlp_dailydialog.zip")

    with zipfile.ZipFile(outer_path, "r") as outer:
        inner_bytes = outer.read(f"ijcnlp_dailydialog/{zip_name}.zip")
    with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as inner:
        txt_lines = inner.read(f"{zip_name}/dialogues_{zip_name}.txt").decode("utf-8").splitlines()
        emo_lines = inner.read(f"{zip_name}/dialogues_emotion_{zip_name}.txt").decode("utf-8").splitlines()

    if len(txt_lines) != len(emo_lines):
        raise ValueError(
            f"DailyDialog line mismatch in {zip_name}: {len(txt_lines)} vs {len(emo_lines)}"
        )

    dialogues = []
    for d_idx, (d_line, e_line) in enumerate(zip(txt_lines, emo_lines)):
        utts = [x.strip() for x in d_line.split("__eou__") if x.strip()]
        e_ids = [int(x) for x in e_line.split()]
        if len(utts) != len(e_ids):
            raise ValueError(
                f"DailyDialog dialogue {d_idx} turn/emotion mismatch in {zip_name}: "
                f"{len(utts)} vs {len(e_ids)}"
            )
        turns = []
        for t_idx, (utt, eid) in enumerate(zip(utts, e_ids)):
            if eid not in DAILYDIALOG_ID_TO_CANONICAL:
                raise ValueError(f"Unexpected DailyDialog emotion id {eid!r}")
            y = DAILYDIALOG_ID_TO_CANONICAL[eid]
            y5 = CANONICAL_TO_5CLASS_MAP[y] if y in CANONICAL_TO_5CLASS_MAP else -1
            turns.append((f"S{t_idx % 2}", utt, y, True, y5, y5 >= 0))
        dialogues.append((f"dd_{sp}_{d_idx}", turns))

    records = _build_dialogue_turns("dailydialog", sp, dialogues)
    _assert_expected_counts("dailydialog", sp, records, len(dialogues))
    return records


def load_emorynlp(split: str, data_root: Path = DATA_ROOT_DEFAULT) -> List[TurnRecord]:
    sp = normalize_split_name(split)
    file_sp = {"train": "trn", "dev": "dev", "test": "tst"}[sp]
    json_path = _require_file(data_root / "emorynlp" / f"emotion-detection-{file_sp}.json")
    with open(json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if "episodes" not in payload:
        raise KeyError(f"Missing 'episodes' key in EmoryNLP file: {json_path}")

    dialogues = []
    for ep in payload["episodes"]:
        for sc in ep["scenes"]:
            scene_id = str(sc["scene_id"]).strip()
            utts = sc["utterances"]
            turns = []
            for u in utts:
                speakers_raw = [str(s).strip() for s in u["speakers"] if str(s).strip()]
                if not speakers_raw:
                    raise ValueError(f"Empty speakers list in EmoryNLP scene {scene_id}")
                speaker = ", ".join(speakers_raw)
                transcript = str(u["transcript"]).strip()
                emo = str(u["emotion"]).strip().lower()
                if emo not in EMORY_WILLCOX_LABELS:
                    raise ValueError(f"Unexpected EmoryNLP emotion {emo!r} in {json_path}")
                y = EMORY_WILLCOX_LABELS[emo]
                y5 = EMORY_5CLASS_MAP[emo] if emo in EMORY_5CLASS_MAP else -1
                turns.append((speaker, transcript, y, True, y5, y5 >= 0))
            dialogues.append((f"emory_{sp}_{scene_id}", turns))

    records = _build_dialogue_turns("emorynlp", sp, dialogues)
    _assert_expected_counts("emorynlp", sp, records, len(dialogues))
    return records


def load_emotionlines(
    corpus: str,
    split: str,
    data_root: Path = DATA_ROOT_DEFAULT,
) -> List[TurnRecord]:
    corpus_key = corpus.strip().lower()
    if corpus_key not in ("friends", "emotionpush"):
        raise ValueError(f"Unsupported EmotionLines sub-corpus: {corpus!r}")
    sp = normalize_split_name(split)
    json_path = _require_file(data_root / "emotionlines" / f"{corpus_key}.{sp}.json")
    with open(json_path, "r", encoding="utf-8") as f:
        raw_dialogues = json.load(f)

    if not isinstance(raw_dialogues, list) or not raw_dialogues:
        raise ValueError(f"Invalid EmotionLines JSON structure in {json_path}")

    dialogues = []
    for d_idx, dlg in enumerate(raw_dialogues):
        turns = []
        for u in dlg:
            speaker = str(u["speaker"]).strip()
            utt = str(u["utterance"]).strip()
            if not utt and corpus_key == "emotionpush":
                utt = "[EMPTY_UTTERANCE]"
            emo = str(u["emotion"]).strip().lower()
            if emo == "non-neutral":
                y = -1
                eval_mask = False
                y5 = -1
                eval_mask_5 = False
            elif emo in CANONICAL_7_LABELS:
                y = CANONICAL_7_LABELS[emo]
                eval_mask = True
                y5 = CANONICAL_TO_5CLASS_MAP[y] if y in CANONICAL_TO_5CLASS_MAP else -1
                eval_mask_5 = y5 >= 0
            else:
                raise ValueError(f"Unexpected EmotionLines emotion {emo!r} in {json_path}")
            turns.append((speaker, utt, y, eval_mask, y5, eval_mask_5))
        dialogues.append((f"{corpus_key}_{sp}_{d_idx}", turns))

    records = _build_dialogue_turns(corpus_key, sp, dialogues)
    _assert_expected_counts(corpus_key, sp, records, len(dialogues))
    return records


def load_corpus_split(
    corpus: str,
    split: str,
    data_root: Path = DATA_ROOT_DEFAULT,
) -> List[TurnRecord]:
    c = corpus.strip().lower()
    if c == "meld":
        return load_meld(split, data_root=data_root)
    if c == "dailydialog":
        return load_dailydialog(split, data_root=data_root)
    if c == "emorynlp":
        return load_emorynlp(split, data_root=data_root)
    if c in ("friends", "emotionpush"):
        return load_emotionlines(c, split, data_root=data_root)
    raise ValueError(f"Unknown corpus: {corpus!r}")


def load_corpus(
    corpus: str,
    data_root: Path = DATA_ROOT_DEFAULT,
) -> Dict[str, List[TurnRecord]]:
    return {
        sp: load_corpus_split(corpus, sp, data_root=data_root)
        for sp in ("train", "dev", "test")
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all_datasets(
    data_root: Path = DATA_ROOT_DEFAULT,
    write_manifest: bool = False,
) -> Dict[str, object]:
    """Load all 4 corpora (5 sub-domains) x 3 splits, verify assertions, and optionally write data_manifest.json."""
    corpora = ("meld", "dailydialog", "emorynlp", "friends", "emotionpush")
    source_urls = {
        "meld/train_sent_emo.csv": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/train_sent_emo.csv",
        "meld/dev_sent_emo.csv": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/dev_sent_emo.csv",
        "meld/test_sent_emo.csv": "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/test_sent_emo.csv",
        "dailydialog/ijcnlp_dailydialog.zip": "https://huggingface.co/datasets/roskoN/dailydialog",
        "emorynlp/emotion-detection-trn.json": "https://raw.githubusercontent.com/emorynlp/emotion-detection/master/json/emotion-detection-trn.json",
        "emorynlp/emotion-detection-dev.json": "https://raw.githubusercontent.com/emorynlp/emotion-detection/master/json/emotion-detection-dev.json",
        "emorynlp/emotion-detection-tst.json": "https://raw.githubusercontent.com/emorynlp/emotion-detection/master/json/emotion-detection-tst.json",
        "emotionlines/2018_EmotionX.zip": "https://raw.githubusercontent.com/bshmueli/EmotionX-2019/master/2018_EmotionX.zip",
    }

    split_stats: Dict[str, Dict[str, Dict[str, int]]] = {}
    for corpus in corpora:
        split_stats[corpus] = {}
        for sp in ("train", "dev", "test"):
            recs = load_corpus_split(corpus, sp, data_root=data_root)
            n_dlgs = len({r.dialog_id for r in recs})
            n_valid = sum(1 for r in recs if r.eval_mask)
            n_shift_valid = sum(1 for r in recs if r.shift_valid)
            n_shift_pos = sum(1 for r in recs if r.shift_valid and r.shift_label == 1)
            n_valid_5 = sum(1 for r in recs if r.eval_mask_5class)
            n_shift_valid_5 = sum(1 for r in recs if r.shift_valid_5class)
            n_shift_pos_5 = sum(
                1 for r in recs if r.shift_valid_5class and r.shift_label_5class == 1
            )

            # Structural integrity invariants
            for idx, r in enumerate(recs):
                assert r.causal_ctx_indices[-1] == idx, (
                    f"Causal index tail mismatch in {corpus}/{sp} at {idx}"
                )
                assert all(0 <= j <= idx for j in r.causal_ctx_indices), (
                    f"Future leakage or negative index in {corpus}/{sp} at {idx}"
                )
                assert len(r.causal_ctx_indices) == len(r.causal_ctx_speakers)
                if r.turn_idx == 0:
                    assert not r.shift_valid, f"t=0 must have shift_valid=False ({corpus}/{sp})"
                    assert r.context_text == "[NO_PREVIOUS_TURN]"

            split_stats[corpus][sp] = {
                "utterances_total": len(recs),
                "utterances_valid": n_valid,
                "dialogues": n_dlgs,
                "shift_valid": n_shift_valid,
                "shift_positive": n_shift_pos,
                "utterances_valid_5class": n_valid_5,
                "shift_valid_5class": n_shift_valid_5,
                "shift_positive_5class": n_shift_pos_5,
            }

    files_info: Dict[str, Dict[str, object]] = {}
    for path in sorted(data_root.rglob("*")):
        if not path.is_file() or path.name == "data_manifest.json":
            continue
        rel = path.relative_to(data_root).as_posix()
        entry: Dict[str, object] = {
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
        if rel in source_urls:
            entry["source"] = source_urls[rel]
        elif rel.startswith("emotionlines/") and rel.endswith(".json"):
            entry["source"] = "extracted_from:emotionlines/2018_EmotionX.zip"
        else:
            raise KeyError(f"Unrecognized data file without provenance: {rel}")
        files_info[rel] = entry

    manifest: Dict[str, object] = {
        "schema_version": "1.0",
        "context_window": CONTEXT_WINDOW,
        "canonical_7_labels": CANONICAL_7_LABELS,
        "emory_willcox_labels": EMORY_WILLCOX_LABELS,
        "shared_5class_names": SHARED_5CLASS_NAMES,
        "meld_to_5class_indices": MELD_TO_5CLASS_INDICES,
        "files": files_info,
        "splits": split_stats,
    }
    if write_manifest:
        out_path = data_root / "data_manifest.json"
        out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    manifest = verify_all_datasets(DATA_ROOT_DEFAULT, write_manifest=True)
    print(json.dumps(manifest["splits"], indent=2))
    print(f"Verified {len(manifest['files'])} files -> data/data_manifest.json")
