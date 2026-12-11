"""Next-event models sharing one interface (:class:`NextEventModel`)."""

from .base import (
    NextEventModel,
    NotFittedError,
    Positions,
    load_model,
    model_from_dict,
    save_model,
)
from .baselines import MarkovModel, MostFrequentModel, NGramModel
from .mixture import MarkovMixturePredictor, SegmentMixtureModel
from .oracle import OracleModel

__all__ = [
    "MarkovMixturePredictor",
    "MarkovModel",
    "MostFrequentModel",
    "NGramModel",
    "NextEventModel",
    "NotFittedError",
    "OracleModel",
    "Positions",
    "SegmentMixtureModel",
    "load_model",
    "model_from_dict",
    "save_model",
]
