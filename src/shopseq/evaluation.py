"""Scoring, the paired session-level bootstrap, and diagnostics.

A prediction is made after every prefix of a test session that is followed by
another event. It is *correct at top-1* when the most probable event is the
one that actually followed, and *correct at top-3* when the actual event is
among the three most probable. Log-loss rewards calibrated probabilities.

Predictions within one session are dependent, so confidence intervals come
from resampling whole sessions. All models are resampled with the same
weights, which makes their differences paired.
"""

from __future__ import annotations

from itertools import permutations
from typing import Any, Mapping, Sequence

import numpy as np

from .events import EVENT_NAMES, LEAVE, N_EVENTS
from .models.base import Positions

PROBABILITY_FLOOR = 1e-12
STATISTICS: tuple[str, ...] = ("top1", "top3", "log_loss", "expected_top1", "expected_top3")
_Z95 = 1.959963984540054


def ranked(probabilities: np.ndarray, k: int) -> np.ndarray:
    """Indices of the ``k`` most probable events; ties go to the earlier catalog event."""
    return np.argsort(-probabilities, axis=1, kind="stable")[:, :k]


def interval(estimate: float, replicates: np.ndarray) -> dict[str, Any]:
    """Point estimate with a 95% percentile interval."""
    low, high = np.percentile(replicates, [2.5, 97.5])
    return {"estimate": float(estimate), "ci95": [float(low), float(high)]}


def wilson_interval(successes: int, trials: int, z: float = _Z95) -> list[float]:
    """Wilson score interval for a binomial proportion."""
    if trials == 0:
        return [0.0, 1.0]
    p = successes / trials
    denominator = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    half = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return [float(max(0.0, centre - half)), float(min(1.0, centre + half))]


# @cpt-dod:cpt-shopseq-dod-benchmark-scoring:p1
# @cpt-algo:cpt-shopseq-algo-benchmark-score-predictions:p1
def predict(model: Any, positions: Positions, horizon: int = 1) -> np.ndarray:
    """Probabilities for every prefix in ``positions``, ``horizon`` steps ahead."""
    # @cpt-begin:cpt-shopseq-algo-benchmark-score-predictions:p1:inst-predict-positions
    if horizon == 1:
        return model.predict_positions(positions)
    return model.forecast_positions(positions, horizon)
    # @cpt-end:cpt-shopseq-algo-benchmark-score-predictions:p1:inst-predict-positions


def score_positions(probabilities: np.ndarray, targets: np.ndarray, oracle_probabilities: np.ndarray) -> np.ndarray:
    """Per-prediction scores, columns in :data:`STATISTICS` order.

    The expected accuracies are the true probability (from the oracle) that the
    event the model ranked first, or any of its top three, is the next event.
    They estimate the same accuracy with less noise than the 0/1 hits.
    """
    # @cpt-begin:cpt-shopseq-algo-benchmark-score-predictions:p1:inst-score-position
    rows = np.arange(targets.size)
    top = ranked(probabilities, 3)
    hit1 = top[:, 0] == targets
    hit3 = (top == targets[:, None]).any(axis=1)
    log_loss = -np.log(np.maximum(probabilities[rows, targets], PROBABILITY_FLOOR))
    expected1 = oracle_probabilities[rows, top[:, 0]]
    expected3 = np.take_along_axis(oracle_probabilities, top, axis=1).sum(axis=1)
    return np.column_stack([hit1, hit3, log_loss, expected1, expected3]).astype(float)
    # @cpt-end:cpt-shopseq-algo-benchmark-score-predictions:p1:inst-score-position


def per_session(scores: np.ndarray, positions: Positions) -> np.ndarray:
    """Sum every score column over the predictions of each session."""
    # @cpt-begin:cpt-shopseq-algo-benchmark-score-predictions:p1:inst-sum-per-session
    return np.column_stack(
        [np.bincount(positions.session, weights=scores[:, j], minlength=positions.n_sessions) for j in range(scores.shape[1])]
    )
    # @cpt-end:cpt-shopseq-algo-benchmark-score-predictions:p1:inst-sum-per-session


def position_counts(positions: Positions) -> np.ndarray:
    return np.bincount(positions.session, minlength=positions.n_sessions).astype(float)


# @cpt-dod:cpt-shopseq-dod-benchmark-statistics:p1
# @cpt-algo:cpt-shopseq-algo-benchmark-bootstrap:p1
def bootstrap_metrics(
    sums: Mapping[str, np.ndarray],
    counts: np.ndarray,
    replicates: int,
    rng: np.random.Generator,
    chunk: int = 250,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Point estimates and ``replicates`` paired bootstrap replicates of every model's metrics.

    ``sums[name]`` has one row per session (sums of the score columns); every
    replicate resamples sessions with replacement, with the same weights for
    all models.
    """
    names = list(sums)
    width = len(STATISTICS)
    matrix = np.column_stack([sums[name] for name in names] + [counts[:, None]])
    totals = matrix.sum(axis=0)
    point = {name: totals[i * width : (i + 1) * width] / totals[-1] for i, name in enumerate(names)}
    sessions = counts.size
    resampled = np.empty((replicates, matrix.shape[1]))
    done = 0
    while done < replicates:
        size = min(chunk, replicates - done)
        # @cpt-begin:cpt-shopseq-algo-benchmark-bootstrap:p1:inst-draw-weights
        draws = rng.integers(0, sessions, size=(size, sessions))
        draws += (np.arange(size) * sessions)[:, None]
        weights = np.bincount(draws.ravel(), minlength=size * sessions).reshape(size, sessions).astype(float)
        # @cpt-end:cpt-shopseq-algo-benchmark-bootstrap:p1:inst-draw-weights
        # @cpt-begin:cpt-shopseq-algo-benchmark-bootstrap:p1:inst-resample-metrics
        resampled[done : done + size] = weights @ matrix
        # @cpt-end:cpt-shopseq-algo-benchmark-bootstrap:p1:inst-resample-metrics
        done += size
    # @cpt-begin:cpt-shopseq-algo-benchmark-bootstrap:p1:inst-resample-metrics
    metrics = resampled[:, :-1] / resampled[:, -1:]
    draws_by_model = {name: metrics[:, i * width : (i + 1) * width] for i, name in enumerate(names)}
    # @cpt-end:cpt-shopseq-algo-benchmark-bootstrap:p1:inst-resample-metrics
    return point, draws_by_model


def summarize_bootstrap(
    point: Mapping[str, np.ndarray],
    draws: Mapping[str, np.ndarray],
    *,
    baseline: str,
    oracle: str,
    comparisons: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Intervals for every metric, paired differences, ceiling, distance to it, and gap closure."""
    column = {name: j for j, name in enumerate(STATISTICS)}
    # @cpt-begin:cpt-shopseq-algo-benchmark-bootstrap:p1:inst-paired-stats
    def difference(a: str, b: str, stat: str) -> tuple[float, np.ndarray]:
        j = column[stat]
        return point[a][j] - point[b][j], draws[a][:, j] - draws[b][:, j]

    def closure(model: str, stat: str, ceiling_stat: str) -> tuple[float, np.ndarray]:
        j, c = column[stat], column[ceiling_stat]
        estimate = (point[model][j] - point[baseline][j]) / (point[oracle][c] - point[baseline][j])
        replicates = (draws[model][:, j] - draws[baseline][:, j]) / (draws[oracle][:, c] - draws[baseline][:, j])
        return estimate, replicates

    pairs: dict[str, Any] = {}
    for a, b in comparisons:
        pairs[f"{a}_minus_{b}"] = {
            stat: interval(*difference(a, b, stat)) for stat in ("top1", "top3", "log_loss", "expected_top1")
        }
    ceiling_top1, ceiling_top1_draws = point[oracle][column["expected_top1"]], draws[oracle][:, column["expected_top1"]]
    # @cpt-end:cpt-shopseq-algo-benchmark-bootstrap:p1:inst-paired-stats
    # @cpt-begin:cpt-shopseq-algo-benchmark-bootstrap:p1:inst-percentiles
    models: dict[str, Any] = {}
    for name in point:
        entry = {stat: interval(point[name][column[stat]], draws[name][:, column[stat]]) for stat in STATISTICS}
        entry["distance_to_ceiling_top1"] = interval(
            ceiling_top1 - point[name][column["expected_top1"]],
            ceiling_top1_draws - draws[name][:, column["expected_top1"]],
        )
        if name not in (baseline, oracle):
            entry["gap_closure"] = {
                "top1": interval(*closure(name, "top1", "top1")),
                "top3": interval(*closure(name, "top3", "top3")),
                "log_loss": interval(*closure(name, "log_loss", "log_loss")),
                "expected_top1": interval(*closure(name, "expected_top1", "expected_top1")),
            }
        models[name] = entry
    ceiling = {
        "top1": interval(ceiling_top1, ceiling_top1_draws),
        "top3": interval(point[oracle][column["expected_top3"]], draws[oracle][:, column["expected_top3"]]),
        "oracle_observed_top1": interval(point[oracle][column["top1"]], draws[oracle][:, column["top1"]]),
        "oracle_log_loss": interval(point[oracle][column["log_loss"]], draws[oracle][:, column["log_loss"]]),
    }
    return {"models": models, "comparisons": pairs, "ceiling": ceiling}
    # @cpt-end:cpt-shopseq-algo-benchmark-bootstrap:p1:inst-percentiles


# @cpt-dod:cpt-shopseq-dod-benchmark-diagnostics:p2
# @cpt-algo:cpt-shopseq-algo-benchmark-diagnostics:p1
def accuracy_by_position(
    positions: Positions,
    scores: Mapping[str, np.ndarray],
    oracle: str,
    max_position: int = 12,
    lead: tuple[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Top-1 accuracy after exactly t events, with Wilson intervals.

    Each session contributes at most one prediction per position, so the
    predictions at one position are independent and the Wilson interval applies.
    ``lead=(a, b)`` adds the paired top-1 difference a - b on the same
    predictions, with a normal-approximation interval.
    """
    # @cpt-begin:cpt-shopseq-algo-benchmark-diagnostics:p1:inst-by-position
    length = positions.length
    rows = []
    for t in range(1, max_position + 1):
        mask = length == t
        n = int(mask.sum())
        if n == 0:
            continue
        best = scores[oracle][mask, 3]
        half = _Z95 * float(best.std(ddof=1)) / np.sqrt(n) if n > 1 else 0.0
        mean = float(best.mean())
        entry: dict[str, Any] = {
            "position": t,
            "predictions": n,
            "ceiling": {"estimate": mean, "ci95": [max(0.0, mean - half), min(1.0, mean + half)]},
        }
        entry["top1"] = {}
        for name, values in scores.items():
            hits = int(values[mask, 0].sum())
            entry["top1"][name] = {"estimate": hits / n, "ci95": wilson_interval(hits, n)}
        if lead is not None:
            difference = scores[lead[0]][mask, 0] - scores[lead[1]][mask, 0]
            mean = float(difference.mean())
            spread = _Z95 * float(difference.std(ddof=1)) / np.sqrt(n) if n > 1 else 0.0
            entry["lead"] = {"models": list(lead), "estimate": mean, "ci95": [mean - spread, mean + spread]}
        rows.append(entry)
    return rows
    # @cpt-end:cpt-shopseq-algo-benchmark-diagnostics:p1:inst-by-position


def accuracy_by_segment(
    sums: Mapping[str, np.ndarray],
    counts: np.ndarray,
    labels: Sequence[str],
    segment_names: Sequence[str],
    replicates: int,
    rng: np.random.Generator,
    oracle: str,
) -> dict[str, Any]:
    """Top-1 and top-3 accuracy per true segment, with bootstrap intervals over that segment's sessions.

    There is deliberately no ceiling here: slicing by the hidden segment uses
    information no model has, so the overall ceiling does not bound a slice.
    """
    # @cpt-begin:cpt-shopseq-algo-benchmark-diagnostics:p1:inst-by-segment
    labels_array = np.asarray(labels)
    result: dict[str, Any] = {}
    for segment in segment_names:
        mask = labels_array == segment
        if not mask.any():
            continue
        point, draws = bootstrap_metrics({name: values[mask] for name, values in sums.items()}, counts[mask], replicates, rng)
        result[segment] = {
            "sessions": int(mask.sum()),
            "predictions": int(counts[mask].sum()),
            "top1": {name: interval(point[name][0], draws[name][:, 0]) for name in point},
            "top3": {name: interval(point[name][1], draws[name][:, 1]) for name in point},
        }
    return result
    # @cpt-end:cpt-shopseq-algo-benchmark-diagnostics:p1:inst-by-segment


def accuracy_by_horizon(
    models: Mapping[str, Any],
    positions: Positions,
    oracle: str,
    horizons: int,
    replicates: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Score ``forecast`` against the event h steps ahead (``leave`` after the session ends)."""
    # @cpt-begin:cpt-shopseq-algo-benchmark-diagnostics:p1:inst-horizons
    counts = position_counts(positions)
    rows = []
    for h in range(1, horizons + 1):
        targets = positions.target(h)
        oracle_probabilities = predict(models[oracle], positions, h)
        sums = {}
        for name, model in models.items():
            probabilities = oracle_probabilities if name == oracle else predict(model, positions, h)
            sums[name] = per_session(score_positions(probabilities, targets, oracle_probabilities), positions)
        point, draws = bootstrap_metrics(sums, counts, replicates, rng)
        rows.append(
            {
                "horizon": h,
                "ceiling_top1": interval(point[oracle][3], draws[oracle][:, 3]),
                "top1": {name: interval(point[name][0], draws[name][:, 0]) for name in point},
                "top3": {name: interval(point[name][1], draws[name][:, 1]) for name in point},
                "log_loss": {name: interval(point[name][2], draws[name][:, 2]) for name in point},
            }
        )
    return rows
    # @cpt-end:cpt-shopseq-algo-benchmark-diagnostics:p1:inst-horizons


def segment_recovery(
    mixture: Any,
    oracle: Any,
    sequences: Sequence[np.ndarray],
    labels: Sequence[str],
    positions: Positions,
    max_position: int = 12,
) -> dict[str, Any]:
    """How well the unsupervised types match the hidden segments (labels used only here)."""
    # @cpt-begin:cpt-shopseq-algo-benchmark-diagnostics:p1:inst-segment-recovery
    names = list(oracle.segment_names)
    truth = np.array([names.index(label) for label in labels])
    full = Positions.from_sequences(sequences, which="full")
    learned = mixture.segment_posterior_positions(full).argmax(axis=1)
    types, segments = mixture.n_types, len(names)
    confusion = np.zeros((segments, types), dtype=np.int64)
    np.add.at(confusion, (truth, learned), 1)
    if types == segments:
        mapping = max(permutations(range(segments)), key=lambda perm: sum(confusion[perm[k], k] for k in range(types)))
        mapping = np.array(mapping)
    else:
        mapping = confusion.argmax(axis=0)
    assigned = mapping[learned]
    oracle_assigned = oracle.segment_posterior_positions(full).argmax(axis=1)
    result: dict[str, Any] = {
        "type_to_segment": [names[m] for m in mapping],
        "confusion": {
            "rows_true_segments": names,
            "columns_learned_types": [f"type {k + 1}" for k in range(types)],
            "counts": confusion.tolist(),
        },
        "session_accuracy": {
            "mixture": float((assigned == truth).mean()),
            "oracle": float((oracle_assigned == truth).mean()),
        },
        "priors": [
            {"type": f"type {k + 1}", "segment": names[mapping[k]], "learned": float(mixture.prior[k]), "true": float(oracle.prior[mapping[k]])}
            for k in range(types)
        ],
    }
    if types == segments:
        rows = np.arange(N_EVENTS) != LEAVE
        errors = np.abs(mixture.trans[:, rows, :] - oracle.trans[mapping][:, rows, :])
        start_errors = np.abs(mixture.start - oracle.start[mapping])
        result["mean_abs_error"] = {"transitions": float(errors.mean()), "start": float(start_errors.mean())}
    learned_by_position = mapping[mixture.segment_posterior_positions(positions).argmax(axis=1)]
    oracle_by_position = oracle.segment_posterior_positions(positions).argmax(axis=1)
    truth_by_position = truth[positions.session]
    length = positions.length
    by_position = []
    for t in range(1, max_position + 1):
        mask = length == t
        n = int(mask.sum())
        if n == 0:
            continue
        mixture_hits = int((learned_by_position[mask] == truth_by_position[mask]).sum())
        oracle_hits = int((oracle_by_position[mask] == truth_by_position[mask]).sum())
        by_position.append(
            {
                "position": t,
                "sessions": n,
                "mixture": {"estimate": mixture_hits / n, "ci95": wilson_interval(mixture_hits, n)},
                "oracle": {"estimate": oracle_hits / n, "ci95": wilson_interval(oracle_hits, n)},
            }
        )
    result["identification_by_position"] = by_position
    return result
    # @cpt-end:cpt-shopseq-algo-benchmark-diagnostics:p1:inst-segment-recovery


def worked_examples(
    markov: Any,
    mixture: Any,
    sequences: Sequence[np.ndarray],
    labels: Sequence[str],
    session_ids: Sequence[str],
    segment_names: Sequence[str],
    min_length: int = 6,
    max_length: int = 9,
) -> list[dict[str, Any]]:
    """Score one short test session per segment step by step, for the report.

    The segment label only selects which sessions to show; the models never see it.
    """
    # @cpt-begin:cpt-shopseq-algo-benchmark-diagnostics:p1:inst-worked-examples
    examples = []
    for segment in segment_names:
        index = next(
            (i for i, (sequence, label) in enumerate(zip(sequences, labels))
             if label == segment and min_length <= len(sequence) <= max_length),
            None,
        )
        if index is None:
            continue
        sequence = np.asarray(sequences[index])
        markov_rows = markov.predict_session(sequence)
        mixture_rows = mixture.predict_session(sequence)
        steps = []
        for t in range(1, len(sequence)):
            top3 = ranked(mixture_rows[t - 1][None, :], 3)[0]
            steps.append(
                {
                    "position": t,
                    "actual": EVENT_NAMES[int(sequence[t])],
                    "markov_top1": EVENT_NAMES[int(ranked(markov_rows[t - 1][None, :], 1)[0, 0])],
                    "mixture_top3": [EVENT_NAMES[int(code)] for code in top3],
                    "mixture_probabilities": [float(mixture_rows[t - 1][code]) for code in top3],
                }
            )
        examples.append(
            {
                "session_id": session_ids[index],
                "segment": segment,
                "events": [EVENT_NAMES[int(code)] for code in sequence],
                "steps": steps,
            }
        )
    return examples
    # @cpt-end:cpt-shopseq-algo-benchmark-diagnostics:p1:inst-worked-examples
