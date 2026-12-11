"""The Bayes-optimal oracle: the same posterior computation, with the true parameters.

Because the simulator's parameters are known, the oracle's next-event
distribution is the exact conditional distribution of the next event given the
prefix. No model can have higher expected accuracy on the same prefixes, so
the oracle defines the ceiling every other model is measured against. It is a
yardstick, not a deployable model: real data never comes with its generator.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .mixture import MarkovMixturePredictor


# @cpt-dod:cpt-shopseq-dod-models-oracle:p1
class OracleModel(MarkovMixturePredictor):
    """Predicts with the generator's true segment priors, start rows and transition tables."""

    kind = "oracle"
    display_name = "Bayes-optimal oracle"

    def __init__(self, params: Any = None) -> None:
        """``params`` is a ``GeneratorParams``; it is passed in so models never import the generator."""
        super().__init__()
        self.segment_names: tuple[str, ...] = ()
        if params is not None:
            arrays = params.arrays()
            self.segment_names = tuple(arrays.segment_names)
            self._set_parameters(arrays.priors, arrays.start, arrays.trans)
            self._fitted = True  # built from the truth: nothing to learn

    def _fit(self, train: list[np.ndarray], valid: list[np.ndarray] | None) -> None:
        if not self.segment_names:
            raise ValueError("the oracle is built from the true generator parameters, not fitted from data")

    def _state(self) -> dict[str, Any]:
        return {**self._parameter_state(), "segment_names": list(self.segment_names)}

    def _load_state(self, state: dict[str, Any]) -> None:
        self._load_parameters(state)
        self.segment_names = tuple(state.get("segment_names", ()))

    def describe(self) -> str:
        return f"{self.display_name} (true parameters of {self.n_types} segments)"
