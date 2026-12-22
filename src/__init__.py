"""DSA-Bilinear Conversational Emotion & Transition Recognition core package."""

from .datasets_erc import (
    CANONICAL_7_LABELS,
    CANONICAL_7_NAMES,
    DAILYDIALOG_ID_TO_CANONICAL,
    EMORY_5CLASS_MAP,
    EMORY_WILLCOX_LABELS,
    EMORY_WILLCOX_NAMES,
    MELD_TO_5CLASS_INDICES,
    SHARED_5CLASS_NAMES,
    TurnRecord,
    load_corpus,
    load_corpus_split,
    verify_all_datasets,
)

__all__ = [
    "CANONICAL_7_LABELS",
    "CANONICAL_7_NAMES",
    "DAILYDIALOG_ID_TO_CANONICAL",
    "EMORY_5CLASS_MAP",
    "EMORY_WILLCOX_LABELS",
    "EMORY_WILLCOX_NAMES",
    "MELD_TO_5CLASS_INDICES",
    "SHARED_5CLASS_NAMES",
    "TurnRecord",
    "load_corpus",
    "load_corpus_split",
    "verify_all_datasets",
]
