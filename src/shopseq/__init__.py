"""shopseq: next-event prediction for online-shop sessions.

Quick start::

    from shopseq import default_params, make_splits, sequences, SegmentMixtureModel

    splits = make_splits(default_params(), {"train": 20000, "valid": 5000}, seed=2026)
    model = SegmentMixtureModel().fit(sequences(splits["train"]), valid=sequences(splits["valid"]))
    model.predict_proba([1, 2])  # after "search", "view"
"""

__version__ = "0.1.0"

from .data import Session, read_dataset, sequences, write_dataset
from .events import EVENT_NAMES, Event, decode, encode
from .generator import GeneratorParams, SegmentProfile, default_params, generate_sessions, make_splits
from .models import (
    MarkovModel,
    MostFrequentModel,
    NextEventModel,
    NGramModel,
    OracleModel,
    SegmentMixtureModel,
    load_model,
    save_model,
)

__all__ = [
    "EVENT_NAMES",
    "Event",
    "GeneratorParams",
    "MarkovModel",
    "MostFrequentModel",
    "NGramModel",
    "NextEventModel",
    "OracleModel",
    "SegmentMixtureModel",
    "SegmentProfile",
    "Session",
    "__version__",
    "decode",
    "default_params",
    "encode",
    "generate_sessions",
    "load_model",
    "make_splits",
    "read_dataset",
    "save_model",
    "sequences",
    "write_dataset",
]
