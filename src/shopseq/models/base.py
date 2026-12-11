"""The interface every next-event model implements, plus shared helpers.

Models never see hidden segment labels: ``fit`` takes event-code arrays only.
Prediction is vectorised over :class:`Positions`, a batch of prefixes laid out
back to back, so the benchmark can score ~140,000 predictions in well under a
second for the Markov-type models.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Iterable, Sequence

import numpy as np

from ..events import LEAVE, N_EVENTS

PAD = 3
"""Copies of ``leave`` appended after each sequence, so targets up to three steps ahead exist."""

MODEL_FORMAT_VERSION = 1
_REGISTRY: dict[str, type["NextEventModel"]] = {}


class NotFittedError(RuntimeError):
    """A model was asked to predict before it was fitted or loaded."""


def as_sequence(values: Iterable[int] | np.ndarray, *, complete: bool, what: str = "sequence") -> np.ndarray:
    """Validate event codes; ``complete`` sequences must end with exactly one ``leave``."""
    array = np.asarray(values, dtype=np.int64).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{what} is empty")
    if array.min() < 0 or array.max() >= N_EVENTS:
        raise ValueError(f"{what} contains event codes outside 0..{N_EVENTS - 1}")
    leaves = np.flatnonzero(array == LEAVE)
    if complete and (array[-1] != LEAVE or leaves.size != 1):
        raise ValueError(f"{what} must end with exactly one 'leave'")
    if not complete and leaves.size and (leaves.size > 1 or leaves[0] != array.size - 1):
        raise ValueError(f"{what}: 'leave' can only be the last event")
    return array


def one_hot(code: int, rows: int | None = None) -> np.ndarray:
    vector = np.zeros(N_EVENTS)
    vector[code] = 1.0
    return vector if rows is None else np.tile(vector, (rows, 1))


@dataclass(frozen=True)
class Positions:
    """A batch of prefixes for vectorised prediction.

    ``flat`` holds the sequences back to back, each followed by ``PAD`` copies
    of ``leave``. Prefix ``i`` is ``flat[start[session[i]] : index[i] + 1]``,
    so ``flat[index[i] + h]`` is the event ``h`` steps after it.
    """

    flat: np.ndarray
    start: np.ndarray
    session: np.ndarray
    index: np.ndarray

    @classmethod
    def from_sequences(cls, sequences: Sequence[np.ndarray], *, which: str = "all") -> "Positions":
        """``which="all"``: every prefix followed by another event of its sequence
        (prefix lengths 1..L-1, aligned with ``sequence[1:]``); ``which="full"``:
        the whole sequence as one prefix."""
        lengths = np.array([len(sequence) for sequence in sequences], dtype=np.int64)
        if lengths.size == 0:
            empty = np.zeros(0, dtype=np.int64)
            return cls(empty, empty, empty, empty)
        padding = np.full(PAD, LEAVE, dtype=np.int64)
        flat = np.concatenate([part for sequence in sequences for part in (np.asarray(sequence, dtype=np.int64), padding)])
        start = np.concatenate([[0], np.cumsum(lengths + PAD)[:-1]]).astype(np.int64)
        if which == "all":
            counts = np.maximum(lengths - 1, 0)
            session = np.repeat(np.arange(lengths.size), counts)
            offset = np.arange(session.size) - np.repeat(np.cumsum(counts) - counts, counts)
            index = start[session] + offset
        elif which == "full":
            session = np.arange(lengths.size)
            index = start + lengths - 1
        else:
            raise ValueError(f"unknown position selection {which!r}")
        return cls(flat, start, session.astype(np.int64), index.astype(np.int64))

    @property
    def size(self) -> int:
        return int(self.index.size)

    @property
    def n_sessions(self) -> int:
        return int(self.start.size)

    @property
    def last(self) -> np.ndarray:
        """Last event of every prefix."""
        return self.flat[self.index]

    @property
    def first(self) -> np.ndarray:
        """First event of every prefix."""
        return self.flat[self.start[self.session]]

    @property
    def length(self) -> np.ndarray:
        """Number of events in every prefix."""
        return self.index - self.start[self.session] + 1

    def target(self, h: int = 1) -> np.ndarray:
        """Event ``h`` steps after every prefix (``leave`` once the session has ended)."""
        if not 1 <= h <= PAD:
            raise ValueError(f"horizon must be between 1 and {PAD}, got {h}")
        return self.flat[self.index + h]

    def prefix(self, i: int) -> np.ndarray:
        return self.flat[self.start[self.session[i]] : self.index[i] + 1]


def transition_counts(sequences: Sequence[np.ndarray]) -> np.ndarray:
    """7x7 matrix of transitions between consecutive events of complete sequences."""
    flat = np.concatenate(sequences)
    previous, following = flat[:-1], flat[1:]
    within = previous != LEAVE  # leave is always last, so this drops session boundaries
    keys = previous[within] * N_EVENTS + following[within]
    return np.bincount(keys, minlength=N_EVENTS * N_EVENTS).reshape(N_EVENTS, N_EVENTS).astype(float)


def normalise_rows(counts: np.ndarray, alpha: float) -> np.ndarray:
    """Add ``alpha`` to every cell, normalise each row, and make ``leave`` absorbing."""
    rows = counts + alpha
    rows = rows / rows.sum(axis=-1, keepdims=True)
    rows[..., LEAVE, :] = 0.0
    rows[..., LEAVE, LEAVE] = 1.0
    return rows


# @cpt-dod:cpt-shopseq-dod-models-interface:p1
class NextEventModel(ABC):
    """Base class: one probability vector over the seven events per prefix."""

    kind: ClassVar[str] = ""
    display_name: ClassVar[str] = ""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.kind:
            _REGISTRY[cls.kind] = cls

    def __init__(self) -> None:
        self._fitted = False
        self.training_sessions = 0

    # ----------------------------------------------------------------- lifecycle
    @property
    def is_fitted(self) -> bool:
        return self._fitted

    # @cpt-state:cpt-shopseq-state-models-model-lifecycle:p1
    def fit(self, sequences: Sequence[Iterable[int]], valid: Sequence[Iterable[int]] | None = None) -> "NextEventModel":
        """Learn from complete event sequences; ``valid`` is used for model selection only."""
        train = [as_sequence(s, complete=True, what=f"training sequence {i}") for i, s in enumerate(sequences)]
        if not train:
            raise ValueError("at least one training sequence is required")
        checked_valid = None
        if valid is not None:
            checked_valid = [as_sequence(s, complete=True, what=f"validation sequence {i}") for i, s in enumerate(valid)]
        self._fit(train, checked_valid)
        # @cpt-begin:cpt-shopseq-state-models-model-lifecycle:p1:inst-to-fitted
        self.training_sessions = len(train)
        self._fitted = True
        # @cpt-end:cpt-shopseq-state-models-model-lifecycle:p1:inst-to-fitted
        return self

    def _require_fitted(self) -> None:
        # @cpt-begin:cpt-shopseq-state-models-model-lifecycle:p1:inst-reject-unfitted
        if not self._fitted:
            raise NotFittedError(f"{self.display_name} must be fitted or loaded before it can predict")
        # @cpt-end:cpt-shopseq-state-models-model-lifecycle:p1:inst-reject-unfitted

    # ------------------------------------------------------- subclass contract
    @abstractmethod
    def _fit(self, train: list[np.ndarray], valid: list[np.ndarray] | None) -> None:
        """Estimate parameters from validated complete sequences."""

    @abstractmethod
    def _predict_positions(self, positions: Positions) -> np.ndarray:
        """Next-event probabilities, shape ``(positions.size, 7)``."""

    def _forecast_positions(self, positions: Positions, h: int) -> np.ndarray:
        """Distribution ``h >= 2`` steps ahead; exact enumeration unless overridden."""
        return np.array([self._enumerate_forecast(positions.prefix(i), h) for i in range(positions.size)])

    @abstractmethod
    def _state(self) -> dict[str, Any]:
        """JSON-serialisable parameters."""

    @abstractmethod
    def _load_state(self, state: dict[str, Any]) -> None:
        """Restore parameters written by :meth:`_state`."""

    # ------------------------------------------------------------- prediction
    # @cpt-algo:cpt-shopseq-algo-models-posterior-predict:p1
    def _predict(self, positions: Positions) -> np.ndarray:
        probabilities = self._predict_positions(positions)
        # @cpt-begin:cpt-shopseq-algo-models-posterior-predict:p1:inst-ended-session
        ended = positions.last == LEAVE
        if ended.any():
            probabilities[ended] = one_hot(LEAVE)
        # @cpt-end:cpt-shopseq-algo-models-posterior-predict:p1:inst-ended-session
        return probabilities

    def _forecast(self, positions: Positions, h: int) -> np.ndarray:
        if int(h) != h or h < 1:
            raise ValueError(f"horizon must be a positive integer, got {h}")
        if h == 1:
            return self._predict(positions)
        probabilities = self._forecast_positions(positions, int(h))
        probabilities[positions.last == LEAVE] = one_hot(LEAVE)
        return probabilities

    def predict_proba(self, prefix: Iterable[int]) -> np.ndarray:
        """Next-event probabilities for a non-empty prefix of event codes."""
        self._require_fitted()
        checked = as_sequence(prefix, complete=False, what="prefix")
        return self._predict(Positions.from_sequences([checked], which="full"))[0]

    def predict_session(self, sequence: Iterable[int]) -> np.ndarray:
        """Predictions after every prefix; row ``t-1`` is the forecast of ``sequence[t]``."""
        self._require_fitted()
        checked = as_sequence(sequence, complete=False, what="sequence")
        return self._predict(Positions.from_sequences([checked]))

    def predict_batch(self, sequences: Sequence[Iterable[int]]) -> np.ndarray:
        """:meth:`predict_session` for many sequences, rows stacked in order."""
        self._require_fitted()
        checked = [as_sequence(s, complete=False, what=f"sequence {i}") for i, s in enumerate(sequences)]
        return self._predict(Positions.from_sequences(checked))

    def predict_positions(self, positions: Positions) -> np.ndarray:
        """Next-event probabilities for a prepared batch of prefixes."""
        self._require_fitted()
        return self._predict(positions)

    # @cpt-algo:cpt-shopseq-algo-models-forecast:p1
    def forecast(self, prefix: Iterable[int], h: int) -> np.ndarray:
        """Distribution of the event ``h`` steps after the prefix, ``leave`` absorbing."""
        self._require_fitted()
        checked = as_sequence(prefix, complete=False, what="prefix")
        return self._forecast(Positions.from_sequences([checked], which="full"), h)[0]

    def forecast_batch(self, sequences: Sequence[Iterable[int]], h: int) -> np.ndarray:
        self._require_fitted()
        checked = [as_sequence(s, complete=False, what=f"sequence {i}") for i, s in enumerate(sequences)]
        return self._forecast(Positions.from_sequences(checked), h)

    def forecast_positions(self, positions: Positions, h: int) -> np.ndarray:
        self._require_fitted()
        return self._forecast(positions, h)

    def _enumerate_forecast(self, prefix: np.ndarray, h: int) -> np.ndarray:
        # @cpt-begin:cpt-shopseq-algo-models-forecast:p1:inst-enumerate-forecast
        if prefix[-1] == LEAVE:
            return one_hot(LEAVE)
        step = self._predict(Positions.from_sequences([prefix], which="full"))[0]
        if h == 1:
            return step
        total = step[LEAVE] * one_hot(LEAVE)
        for event in range(N_EVENTS):
            if event != LEAVE and step[event] > 0:
                total += step[event] * self._enumerate_forecast(np.append(prefix, event), h - 1)
        return total
        # @cpt-end:cpt-shopseq-algo-models-forecast:p1:inst-enumerate-forecast

    def top_continuations(self, prefix: Iterable[int], length: int = 3, k: int = 3) -> list[tuple[tuple[int, ...], float]]:
        """The ``k`` most likely continuations of up to ``length`` events.

        A continuation stops early at ``leave``; probabilities are products of
        next-event probabilities, and all continuations together sum to one.
        """
        self._require_fitted()
        checked = as_sequence(prefix, complete=False, what="prefix")
        if length < 1 or k < 1:
            raise ValueError("length and k must be at least 1")
        # @cpt-begin:cpt-shopseq-algo-models-forecast:p1:inst-top-continuations
        if checked[-1] == LEAVE:
            return [((), 1.0)]
        found: list[tuple[tuple[int, ...], float]] = []

        def expand(sequence: np.ndarray, path: tuple[int, ...], probability: float) -> None:
            if path and (path[-1] == LEAVE or len(path) == length):
                found.append((path, probability))
                return
            step = self._predict(Positions.from_sequences([sequence], which="full"))[0]
            for event in range(N_EVENTS):
                if step[event] > 0:
                    expand(np.append(sequence, event), path + (event,), probability * float(step[event]))

        expand(checked, (), 1.0)
        found.sort(key=lambda item: (-item[1], item[0]))
        return found[:k]
        # @cpt-end:cpt-shopseq-algo-models-forecast:p1:inst-top-continuations

    # ---------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, Any]:
        self._require_fitted()
        return {
            "kind": self.kind,
            "format_version": MODEL_FORMAT_VERSION,
            "training_sessions": self.training_sessions,
            **self._state(),
        }

    def describe(self) -> str:
        return self.display_name


def model_from_dict(document: dict[str, Any]) -> NextEventModel:
    """Rebuild a fitted model from :meth:`NextEventModel.to_dict` output."""
    kind = document.get("kind")
    if kind not in _REGISTRY:
        raise ValueError(f"unknown model kind {kind!r}; known kinds: {', '.join(sorted(_REGISTRY))}")
    if document.get("format_version") != MODEL_FORMAT_VERSION:
        raise ValueError(f"unsupported model format_version {document.get('format_version')!r}")
    model = _REGISTRY[kind]()
    model._load_state(document)
    # @cpt-begin:cpt-shopseq-state-models-model-lifecycle:p1:inst-to-fitted
    model.training_sessions = int(document.get("training_sessions", 0))
    model._fitted = True
    # @cpt-end:cpt-shopseq-state-models-model-lifecycle:p1:inst-to-fitted
    return model


def save_model(model: NextEventModel, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model.to_dict(), separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    return path


def load_model(path: Path | str) -> NextEventModel:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"missing model file: {path}")
    return model_from_dict(json.loads(path.read_text(encoding="utf-8")))
