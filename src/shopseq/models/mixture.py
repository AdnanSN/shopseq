"""The proposed model: a mixture of first-order Markov chains with a latent shopper type.

Each session is assumed to come from one of ``K`` unobserved shopper types;
within a type, events follow that type's Markov chain. The model learns the
types from unlabelled sequences by expectation-maximisation (EM). To predict,
it updates its belief over types from every observed transition and mixes the
types' next-event distributions with that belief, so the same last event can
lead to different predictions for a "browser" and a "buyer".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..events import LEAVE, N_EVENTS
from .base import NextEventModel, Positions, as_sequence, normalise_rows

_LOG_FLOOR = 1e-12


class MarkovMixturePredictor(NextEventModel):
    """Prediction with type priors, start distributions and per-type transition tables.

    Shared by the learned mixture and the oracle (which uses the true parameters).
    Zero probabilities are handled exactly: a type that cannot produce the prefix
    gets zero posterior weight.
    """

    def __init__(self) -> None:
        super().__init__()
        self.prior = np.ones(1)
        self.start = np.full((1, N_EVENTS), 1.0 / N_EVENTS)
        self.trans = normalise_rows(np.zeros((1, N_EVENTS, N_EVENTS)), 1.0)
        self._prepare()

    def _set_parameters(self, prior: np.ndarray, start: np.ndarray, trans: np.ndarray) -> None:
        self.prior = np.asarray(prior, dtype=float)
        self.start = np.asarray(start, dtype=float)
        self.trans = np.asarray(trans, dtype=float)
        self._prepare()

    def _prepare(self) -> None:
        self._impossible_start = self.start <= 0
        self._impossible_trans = self.trans <= 0
        with np.errstate(divide="ignore"):
            self._log_prior = np.log(self.prior)
            self._log_start = np.where(self._impossible_start, 0.0, np.log(self.start))
            self._log_trans = np.where(self._impossible_trans, 0.0, np.log(self.trans))

    @property
    def n_types(self) -> int:
        return int(self.prior.size)

    # @cpt-algo:cpt-shopseq-algo-models-posterior-predict:p1
    def _log_weights(self, positions: Positions) -> np.ndarray:
        """Log prior plus log-likelihood of every prefix under every type, shape (N, K)."""
        # @cpt-begin:cpt-shopseq-algo-models-posterior-predict:p1:inst-log-weights
        previous, following = positions.flat[:-1], positions.flat[1:]
        step_log = self._log_trans[:, previous, following].T
        step_impossible = self._impossible_trans[:, previous, following].T.astype(np.int64)
        crossing = positions.start[1:] - 1  # the step into a new sequence is not a transition
        step_log[crossing] = 0.0
        step_impossible[crossing] = 0
        types = self.n_types
        cumulative_log = np.vstack([np.zeros((1, types)), np.cumsum(step_log, axis=0)])
        cumulative_impossible = np.vstack([np.zeros((1, types), dtype=np.int64), np.cumsum(step_impossible, axis=0)])
        first_index = positions.start[positions.session]
        first = positions.flat[first_index]
        log_weights = (
            self._log_prior
            + self._log_start[:, first].T
            + cumulative_log[positions.index]
            - cumulative_log[first_index]
        )
        impossible = self._impossible_start[:, first].T | (
            cumulative_impossible[positions.index] - cumulative_impossible[first_index] > 0
        )
        log_weights[impossible] = -np.inf
        return log_weights
        # @cpt-end:cpt-shopseq-algo-models-posterior-predict:p1:inst-log-weights

    def _posterior(self, positions: Positions) -> np.ndarray:
        # @cpt-begin:cpt-shopseq-algo-models-posterior-predict:p1:inst-posterior
        log_weights = self._log_weights(positions)
        best = log_weights.max(axis=1, keepdims=True)
        if not np.all(np.isfinite(best)):
            raise ValueError("the prefix is impossible under every shopper type")
        weights = np.exp(log_weights - best)
        return weights / weights.sum(axis=1, keepdims=True)
        # @cpt-end:cpt-shopseq-algo-models-posterior-predict:p1:inst-posterior

    def _predict_positions(self, positions: Positions) -> np.ndarray:
        weights = self._posterior(positions)
        # @cpt-begin:cpt-shopseq-algo-models-posterior-predict:p1:inst-mix-rows
        return np.einsum("nk,knj->nj", weights, self.trans[:, positions.last, :])
        # @cpt-end:cpt-shopseq-algo-models-posterior-predict:p1:inst-mix-rows

    def _forecast_positions(self, positions: Positions, h: int) -> np.ndarray:
        weights = self._posterior(positions)
        # @cpt-begin:cpt-shopseq-algo-models-forecast:p1:inst-power-forecast
        powered = np.linalg.matrix_power(self.trans, h)  # leave stays absorbing in every power
        return np.einsum("nk,knj->nj", weights, powered[:, positions.last, :])
        # @cpt-end:cpt-shopseq-algo-models-forecast:p1:inst-power-forecast

    def segment_posterior(self, prefix: Any) -> np.ndarray:
        """Belief over shopper types after observing the prefix."""
        self._require_fitted()
        checked = as_sequence(prefix, complete=False, what="prefix")
        return self._posterior(Positions.from_sequences([checked], which="full"))[0]

    def segment_posterior_positions(self, positions: Positions) -> np.ndarray:
        self._require_fitted()
        return self._posterior(positions)

    def type_profiles(self) -> list[dict[str, float]]:
        """Per type: share of visitors, expected session length, and chance of a checkout.

        Computed from the parameters alone (absorbing Markov chain algebra), so it
        describes learned types without any labels.
        """
        checkout = 5
        transient = np.arange(LEAVE)
        before_checkout = np.arange(checkout)
        profiles = []
        for k in range(self.n_types):
            visits = np.linalg.inv(np.eye(transient.size) - self.trans[k][np.ix_(transient, transient)])
            length = 1.0 + float(self.start[k, transient] @ visits @ np.ones(transient.size))
            reach = np.linalg.solve(
                np.eye(before_checkout.size) - self.trans[k][np.ix_(before_checkout, before_checkout)],
                self.trans[k][before_checkout, checkout],
            )
            conversion = float(self.start[k, before_checkout] @ reach + self.start[k, checkout])
            profiles.append({"share": float(self.prior[k]), "expected_length": length, "conversion": conversion})
        return profiles

    def _parameter_state(self) -> dict[str, Any]:
        return {"prior": self.prior.tolist(), "start": self.start.tolist(), "transitions": self.trans.tolist()}

    def _load_parameters(self, state: dict[str, Any]) -> None:
        self._set_parameters(
            np.asarray(state["prior"], dtype=float),
            np.asarray(state["start"], dtype=float),
            np.asarray(state["transitions"], dtype=float),
        )


@dataclass(frozen=True)
class EMResult:
    prior: np.ndarray
    start: np.ndarray
    trans: np.ndarray
    objective: float
    iterations: int
    converged: bool


# @cpt-algo:cpt-shopseq-algo-models-em-fit:p1
def sufficient_statistics(sequences: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per distinct session: first event, 49 transition counts, and how many sessions share them."""
    # @cpt-begin:cpt-shopseq-algo-models-em-fit:p1:inst-sufficient-stats
    lengths = np.array([len(sequence) for sequence in sequences])
    flat = np.concatenate(sequences)
    owner = np.repeat(np.arange(lengths.size), lengths)
    same = owner[:-1] == owner[1:]
    keys = owner[:-1][same] * (N_EVENTS * N_EVENTS) + flat[:-1][same] * N_EVENTS + flat[1:][same]
    counts = np.bincount(keys, minlength=lengths.size * N_EVENTS * N_EVENTS).reshape(lengths.size, -1)
    first = flat[np.concatenate([[0], np.cumsum(lengths)[:-1]])]
    rows, weights = np.unique(np.column_stack([first, counts]), axis=0, return_counts=True)
    return rows[:, 0], rows[:, 1:].astype(float), weights.astype(float)
    # @cpt-end:cpt-shopseq-algo-models-em-fit:p1:inst-sufficient-stats


def fit_em(
    first: np.ndarray,
    counts: np.ndarray,
    weights: np.ndarray,
    n_types: int,
    *,
    alpha: float,
    rng: np.random.Generator,
    restarts: int,
    tol: float,
    max_iter: int,
) -> EMResult:
    """Maximum a-posteriori EM with ``restarts`` random starts; returns the best run.

    ``counts`` has one row of 49 transition counts per distinct session and
    ``weights`` says how many sessions share that row. Smoothing ``alpha``
    acts as a Dirichlet prior, so the objective (log-likelihood plus the prior
    term) never decreases between iterations.
    """
    rows = first.size
    counts_by_cell = np.ascontiguousarray(counts.T)  # (49, rows): faster products than counts.T
    first_one_hot = np.zeros((N_EVENTS, rows))
    first_one_hot[first, np.arange(rows)] = 1.0
    out_of_leave = slice(LEAVE * N_EVENTS, (LEAVE + 1) * N_EVENTS)
    best: EMResult | None = None
    for _ in range(1 if n_types == 1 else restarts):  # one type: every start gives the same answer
        # @cpt-begin:cpt-shopseq-algo-models-em-fit:p1:inst-init-responsibilities
        responsibilities = rng.dirichlet(np.ones(n_types), size=rows)
        # @cpt-end:cpt-shopseq-algo-models-em-fit:p1:inst-init-responsibilities
        previous = -np.inf
        converged = False
        for iteration in range(1, max_iter + 1):
            # @cpt-begin:cpt-shopseq-algo-models-em-fit:p1:inst-m-step
            weighted = responsibilities * weights[:, None]
            mass = weighted.sum(axis=0)
            prior = mass / mass.sum()
            start = (first_one_hot @ weighted).T + alpha
            start /= start.sum(axis=1, keepdims=True)
            trans = normalise_rows((counts_by_cell @ weighted).T.reshape(n_types, N_EVENTS, N_EVENTS), alpha)
            # @cpt-end:cpt-shopseq-algo-models-em-fit:p1:inst-m-step
            # @cpt-begin:cpt-shopseq-algo-models-em-fit:p1:inst-e-step
            log_start = np.log(start)
            with np.errstate(divide="ignore"):
                log_trans = np.log(trans.reshape(n_types, -1))
            log_trans[:, out_of_leave] = 0.0  # no session has a transition out of leave
            joint = counts @ log_trans.T
            joint += np.log(prior) + log_start.T[first]
            top = joint.max(axis=1)
            joint -= top[:, None]
            np.exp(joint, out=joint)
            total = joint.sum(axis=1)
            responsibilities = joint / total[:, None]
            log_likelihood = top + np.log(total)
            objective = float(weights @ log_likelihood + alpha * (log_start.sum() + log_trans.sum()))
            # @cpt-end:cpt-shopseq-algo-models-em-fit:p1:inst-e-step
            # @cpt-begin:cpt-shopseq-algo-models-em-fit:p1:inst-converge
            if abs(objective - previous) <= tol * abs(objective):
                converged = True
                break
            previous = objective
        if best is None or objective > best.objective:
            best = EMResult(prior, start, trans, objective, iteration, converged)
    assert best is not None
    order = np.argsort(-best.prior, kind="stable")  # canonical order: most common type first
    return EMResult(best.prior[order], best.start[order], best.trans[order], best.objective, best.iterations, best.converged)
    # @cpt-end:cpt-shopseq-algo-models-em-fit:p1:inst-converge


def _ratio_standard_error(values: np.ndarray, counts: np.ndarray) -> float:
    """Standard error of sum(values)/sum(counts) with sessions as independent units."""
    sessions = values.size
    if sessions < 2:
        return 0.0
    mean = values.sum() / counts.sum()
    residuals = values - mean * counts
    return float(np.sqrt(sessions / (sessions - 1) * np.sum(residuals**2)) / counts.sum())


# @cpt-dod:cpt-shopseq-dod-models-mixture:p1
class SegmentMixtureModel(MarkovMixturePredictor):
    """Latent-segment Markov mixture fitted by EM; the number of types is chosen on validation data."""

    kind = "mixture"
    display_name = "Latent-segment Markov mixture"

    def __init__(
        self,
        n_types: int | None = None,
        max_types: int = 6,
        alpha: float = 0.5,
        restarts: int = 8,
        tol: float = 1e-6,
        max_iter: int = 500,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if n_types is not None and n_types < 1:
            raise ValueError(f"number of types must be at least 1, got {n_types}")
        self.requested_types = n_types
        self.max_types = max_types if n_types is None else max(max_types, n_types)
        self.alpha = alpha
        self.restarts = restarts
        self.tol = tol
        self.max_iter = max_iter
        self.seed = seed
        self.selection: list[dict[str, Any]] | None = None
        self.em_objective = float("nan")
        self.em_iterations = 0

    def _candidate(self, result: EMResult) -> "SegmentMixtureModel":
        model = SegmentMixtureModel(n_types=result.prior.size, alpha=self.alpha)
        model._set_parameters(result.prior, result.start, result.trans)
        model._fitted = True
        return model

    # @cpt-algo:cpt-shopseq-algo-models-select-types:p1
    def _fit(self, train: list[np.ndarray], valid: list[np.ndarray] | None) -> None:
        first, counts, weights = sufficient_statistics(train)
        streams = np.random.SeedSequence(self.seed).spawn(self.max_types)

        def run(types: int) -> EMResult:
            rng = np.random.default_rng(streams[types - 1])
            return fit_em(
                first, counts, weights, types,
                alpha=self.alpha, rng=rng, restarts=self.restarts, tol=self.tol, max_iter=self.max_iter,
            )

        if self.requested_types is not None:
            chosen = run(self.requested_types)
            self.selection = None
        else:
            if valid is None:
                raise ValueError("validation sequences are required to select the number of shopper types")
            # @cpt-begin:cpt-shopseq-algo-models-select-types:p1:inst-fit-candidates
            results = {types: run(types) for types in range(1, self.max_types + 1)}
            # @cpt-end:cpt-shopseq-algo-models-select-types:p1:inst-fit-candidates
            # @cpt-begin:cpt-shopseq-algo-models-select-types:p1:inst-validation-loss
            positions = Positions.from_sequences(valid)
            target = positions.target(1)
            per_session_counts = np.bincount(positions.session, minlength=positions.n_sessions).astype(float)
            losses = {}
            for types, result in results.items():
                probabilities = self._candidate(result).predict_positions(positions)
                loss = -np.log(np.maximum(probabilities[np.arange(positions.size), target], _LOG_FLOOR))
                losses[types] = np.bincount(positions.session, weights=loss, minlength=positions.n_sessions)
            mean_loss = {types: float(losses[types].sum() / per_session_counts.sum()) for types in results}
            # @cpt-end:cpt-shopseq-algo-models-select-types:p1:inst-validation-loss
            # @cpt-begin:cpt-shopseq-algo-models-select-types:p1:inst-one-se-rule
            best = min(mean_loss, key=lambda types: (mean_loss[types], types))
            rows = []
            selected = None
            for types in sorted(results):
                difference = losses[types] - losses[best]
                excess = float(difference.sum() / per_session_counts.sum())
                standard_error = _ratio_standard_error(difference, per_session_counts)
                if selected is None and excess <= standard_error:
                    selected = types
                rows.append(
                    {
                        "n_types": types,
                        "train_objective": results[types].objective,
                        "em_iterations": results[types].iterations,
                        "valid_log_loss": mean_loss[types],
                        "excess_over_best": excess,
                        "standard_error": standard_error,
                    }
                )
            assert selected is not None
            for row in rows:
                row["selected"] = row["n_types"] == selected
            chosen = results[selected]
            self.selection = rows
            # @cpt-end:cpt-shopseq-algo-models-select-types:p1:inst-one-se-rule
        self._set_parameters(chosen.prior, chosen.start, chosen.trans)
        self.em_objective = chosen.objective
        self.em_iterations = chosen.iterations

    def _state(self) -> dict[str, Any]:
        return {
            **self._parameter_state(),
            "alpha": self.alpha,
            "restarts": self.restarts,
            "seed": self.seed,
            "selection": self.selection,
        }

    def _load_state(self, state: dict[str, Any]) -> None:
        self._load_parameters(state)
        self.alpha = float(state.get("alpha", self.alpha))
        self.restarts = int(state.get("restarts", self.restarts))
        self.seed = int(state.get("seed", self.seed))
        self.selection = state.get("selection")
        self.requested_types = self.n_types

    def describe(self) -> str:
        return f"{self.display_name} (K={self.n_types} shopper types)"
