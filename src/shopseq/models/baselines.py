"""Reference models: the two required baselines and a stronger n-gram reference.

* :class:`MostFrequentModel` always predicts the training frequency of the next
  event, ignoring the prefix ("always guess the most common event").
* :class:`MarkovModel` is a first-order Markov chain: the next event depends
  only on the current one.
* :class:`NGramModel` looks back up to six events with interpolated back-off;
  it is not required by the brief but shows that the proposed model's gain is
  not just "more context".
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..events import LEAVE, N_EVENTS
from .base import NextEventModel, Positions, normalise_rows, transition_counts

BOS = N_EVENTS
"""Session-start symbol used inside n-gram contexts."""
_BASE = N_EVENTS + 1
_LOG_FLOOR = 1e-12


# @cpt-dod:cpt-shopseq-dod-models-baselines:p1
class MostFrequentModel(NextEventModel):
    """Predicts the same distribution for every prefix: next-event frequencies in training."""

    kind = "most_frequent"
    display_name = "Most frequent event"

    def __init__(self, max_horizon: int = 3) -> None:
        super().__init__()
        self.max_horizon = max_horizon
        self.frequencies = np.zeros((max_horizon, N_EVENTS))

    # @cpt-algo:cpt-shopseq-algo-models-fit-baselines:p1
    def _fit(self, train: list[np.ndarray], valid: list[np.ndarray] | None) -> None:
        positions = Positions.from_sequences(train)
        # @cpt-begin:cpt-shopseq-algo-models-fit-baselines:p1:inst-fit-most-frequent
        table = np.zeros((self.max_horizon, N_EVENTS))
        for h in range(1, self.max_horizon + 1):
            table[h - 1] = np.bincount(positions.target(h), minlength=N_EVENTS)
        self.frequencies = table / table.sum(axis=1, keepdims=True)
        # @cpt-end:cpt-shopseq-algo-models-fit-baselines:p1:inst-fit-most-frequent

    def _predict_positions(self, positions: Positions) -> np.ndarray:
        return np.tile(self.frequencies[0], (positions.size, 1))

    def _forecast_positions(self, positions: Positions, h: int) -> np.ndarray:
        if h > self.max_horizon:
            raise ValueError(f"the most-frequent baseline stores horizons 1 to {self.max_horizon}, got {h}")
        return np.tile(self.frequencies[h - 1], (positions.size, 1))

    def _state(self) -> dict[str, Any]:
        return {"max_horizon": self.max_horizon, "frequencies": self.frequencies.tolist()}

    def _load_state(self, state: dict[str, Any]) -> None:
        self.max_horizon = int(state["max_horizon"])
        self.frequencies = np.asarray(state["frequencies"], dtype=float)

    def describe(self) -> str:
        top = int(np.argmax(self.frequencies[0]))
        from ..events import EVENT_NAMES

        return f"{self.display_name} (always '{EVENT_NAMES[top]}')"


class MarkovModel(NextEventModel):
    """First-order Markov chain with additive smoothing."""

    kind = "markov"
    display_name = "First-order Markov"

    def __init__(self, alpha: float = 0.5) -> None:
        super().__init__()
        self.alpha = alpha
        self.transitions = normalise_rows(np.zeros((N_EVENTS, N_EVENTS)), 1.0)

    def _fit(self, train: list[np.ndarray], valid: list[np.ndarray] | None) -> None:
        # @cpt-begin:cpt-shopseq-algo-models-fit-baselines:p1:inst-fit-markov
        self.transitions = normalise_rows(transition_counts(train), self.alpha)
        # @cpt-end:cpt-shopseq-algo-models-fit-baselines:p1:inst-fit-markov

    def _predict_positions(self, positions: Positions) -> np.ndarray:
        return self.transitions[positions.last]

    def _forecast_positions(self, positions: Positions, h: int) -> np.ndarray:
        # @cpt-begin:cpt-shopseq-algo-models-forecast:p1:inst-power-forecast
        return np.linalg.matrix_power(self.transitions, h)[positions.last]
        # @cpt-end:cpt-shopseq-algo-models-forecast:p1:inst-power-forecast

    def _state(self) -> dict[str, Any]:
        return {"alpha": self.alpha, "transitions": self.transitions.tolist()}

    def _load_state(self, state: dict[str, Any]) -> None:
        self.alpha = float(state["alpha"])
        self.transitions = np.asarray(state["transitions"], dtype=float)


class NGramModel(NextEventModel):
    """Interpolated back-off n-gram over up to ``max_order`` previous events.

    The estimate starts from the uniform distribution and is refined by every
    longer context seen in training: ``p_c = (counts_c + beta * p_(c-1)) / (n_c + beta)``.
    Contexts include a session-start symbol, so the model knows how far into the
    session a prefix is when the prefix is short.
    """

    kind = "ngram"
    display_name = "Back-off n-gram"

    def __init__(self, order: int | None = None, max_order: int = 6, beta: float = 2.0) -> None:
        super().__init__()
        if order is not None and not 0 <= order <= 6:
            raise ValueError(f"n-gram order must be between 0 and 6, got {order}")
        self.requested_order = order
        self.max_order = max_order if order is None else order
        self.order = order if order is not None else max_order
        self.beta = beta
        self.tables: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.selection: list[dict[str, Any]] | None = None

    @staticmethod
    def _context_codes(positions: Positions, max_context: int) -> tuple[np.ndarray, np.ndarray]:
        """Integer code of the last ``c`` symbols (most recent first) for c = 0..max_context."""
        length = positions.length
        available = np.minimum(max_context, length + 1)  # +1 for the session-start symbol
        codes = np.zeros((positions.size, max_context + 1), dtype=np.int64)
        for c in range(1, max_context + 1):
            source = np.maximum(positions.index - (c - 1), 0)
            symbol = np.where(c <= length, positions.flat[source], BOS)
            codes[:, c] = codes[:, c - 1] + symbol * _BASE ** (c - 1)
        return codes, available

    def _fit(self, train: list[np.ndarray], valid: list[np.ndarray] | None) -> None:
        positions = Positions.from_sequences(train)
        # @cpt-begin:cpt-shopseq-algo-models-fit-baselines:p1:inst-fit-ngram-counts
        codes, available = self._context_codes(positions, self.max_order)
        target = positions.target(1)
        self.tables = []
        for c in range(self.max_order + 1):
            usable = available >= c
            keys = codes[usable, c] * N_EVENTS + target[usable]
            unique_keys, key_counts = np.unique(keys, return_counts=True)
            contexts, row = np.unique(unique_keys // N_EVENTS, return_inverse=True)
            table = np.zeros((contexts.size, N_EVENTS))
            np.add.at(table, (row, unique_keys % N_EVENTS), key_counts)
            self.tables.append((contexts, table, table.sum(axis=1)))
        # @cpt-end:cpt-shopseq-algo-models-fit-baselines:p1:inst-fit-ngram-counts
        if self.requested_order is None:
            if valid is None:
                raise ValueError("validation sequences are required to select the n-gram order")
            self.order, self.selection = self._select_order(valid)
        else:
            self.order = self.requested_order

    # @cpt-algo:cpt-shopseq-algo-models-ngram-backoff:p1
    def _blend(self, codes: np.ndarray, available: np.ndarray, order: int) -> np.ndarray:
        # @cpt-begin:cpt-shopseq-algo-models-ngram-backoff:p1:inst-backoff-blend
        rows = codes.shape[0]
        probabilities = np.full((rows, N_EVENTS), 1.0 / N_EVENTS)
        active = np.ones(rows, dtype=bool)
        for c in range(order + 1):
            active &= available >= c
            contexts, table, totals = self.tables[c]
            if not active.any() or contexts.size == 0:
                break
            candidates = np.flatnonzero(active)
            where = np.minimum(np.searchsorted(contexts, codes[candidates, c]), contexts.size - 1)
            seen = contexts[where] == codes[candidates, c]
            hit, slot = candidates[seen], where[seen]
            probabilities[hit] = (table[slot] + self.beta * probabilities[hit]) / (totals[slot] + self.beta)[:, None]
            active[candidates[~seen]] = False  # a longer context cannot be seen if this one was not
        return probabilities
        # @cpt-end:cpt-shopseq-algo-models-ngram-backoff:p1:inst-backoff-blend

    def _select_order(self, valid: list[np.ndarray]) -> tuple[int, list[dict[str, Any]]]:
        # @cpt-begin:cpt-shopseq-algo-models-ngram-backoff:p1:inst-select-context
        positions = Positions.from_sequences(valid)
        codes, available = self._context_codes(positions, self.max_order)
        target = positions.target(1)
        rows = []
        for order in range(1, self.max_order + 1):
            probabilities = self._blend(codes, available, order)
            picked = probabilities[np.arange(positions.size), target]
            loss = float(-np.log(np.maximum(picked, _LOG_FLOOR)).mean())
            rows.append({"order": order, "valid_log_loss": loss})
        best = min(rows, key=lambda row: (row["valid_log_loss"], row["order"]))
        for row in rows:
            row["selected"] = row["order"] == best["order"]
        return int(best["order"]), rows
        # @cpt-end:cpt-shopseq-algo-models-ngram-backoff:p1:inst-select-context

    def _predict_positions(self, positions: Positions) -> np.ndarray:
        codes, available = self._context_codes(positions, self.order)
        return self._blend(codes, available, self.order)

    def _forecast_positions(self, positions: Positions, h: int) -> np.ndarray:
        codes, available = self._context_codes(positions, self.order)
        return self._forecast_codes(codes, available, h)

    def _forecast_codes(self, codes: np.ndarray, available: np.ndarray, h: int) -> np.ndarray:
        """Exact enumeration of intermediate events, vectorised over all prefixes."""
        # @cpt-begin:cpt-shopseq-algo-models-forecast:p1:inst-enumerate-forecast
        step = self._blend(codes, available, self.order)
        if h == 1:
            return step
        total = np.zeros_like(step)
        total[:, LEAVE] = step[:, LEAVE]  # leave is absorbing
        extended_available = np.minimum(self.order, available + 1)
        for event in range(N_EVENTS):
            if event == LEAVE:
                continue
            extended = np.zeros_like(codes)
            extended[:, 1:] = event + _BASE * codes[:, :-1]
            total += step[:, event : event + 1] * self._forecast_codes(extended, extended_available, h - 1)
        return total
        # @cpt-end:cpt-shopseq-algo-models-forecast:p1:inst-enumerate-forecast

    def _state(self) -> dict[str, Any]:
        return {
            "order": self.order,
            "max_order": self.max_order,
            "beta": self.beta,
            "selection": self.selection,
            "tables": [
                {"contexts": contexts.tolist(), "counts": table.astype(np.int64).tolist()}
                for contexts, table, _ in self.tables[: self.order + 1]
            ],
        }

    def _load_state(self, state: dict[str, Any]) -> None:
        self.order = int(state["order"])
        self.max_order = int(state["max_order"])
        self.requested_order = self.order
        self.beta = float(state["beta"])
        self.selection = state.get("selection")
        self.tables = []
        for entry in state["tables"]:
            contexts = np.asarray(entry["contexts"], dtype=np.int64)
            table = np.asarray(entry["counts"], dtype=float).reshape(contexts.size, N_EVENTS)
            self.tables.append((contexts, table, table.sum(axis=1)))

    def describe(self) -> str:
        return f"{self.display_name} (context of up to {self.order} events)"
