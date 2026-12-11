import numpy as np
import pytest

from conftest import MODEL_NAMES
from shopseq.events import EVENT_NAMES
from shopseq.evaluation import (
    worked_examples,
    STATISTICS,
    bootstrap_metrics,
    per_session,
    position_counts,
    predict,
    ranked,
    score_positions,
    wilson_interval,
)
from shopseq.models import Positions


def test_ties_go_to_the_earlier_catalog_event():
    assert ranked(np.array([[0.2, 0.2, 0.2, 0.2, 0.2, 0.0, 0.0]]), 3).tolist() == [[0, 1, 2]]
    assert ranked(np.array([[0.1, 0.3, 0.3, 0.0, 0.0, 0.0, 0.3]]), 3).tolist() == [[1, 2, 6]]


def test_scores_follow_the_definitions():
    probabilities = np.array([[0.5, 0.3, 0.2, 0, 0, 0, 0], [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.4]])
    oracle = np.array([[0.2, 0.7, 0.1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0.5, 0.5]])
    targets = np.array([1, 3])
    scores = score_positions(probabilities, targets, oracle)
    assert STATISTICS == ("top1", "top3", "log_loss", "expected_top1", "expected_top3")
    # first: ranked 0, 1, 2 -> miss at top-1, hit at top-3
    np.testing.assert_allclose(scores[0], [0, 1, -np.log(0.3), 0.2, 1.0])
    # second: ranked 6, 0, 1 -> miss, miss; the oracle gives the top choice probability 0.5
    np.testing.assert_allclose(scores[1], [0, 0, -np.log(0.1), 0.5, 0.5])


def test_wilson_interval_known_values():
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-4)
    assert high == pytest.approx(0.5962, abs=1e-4)
    low, high = wilson_interval(0, 10)
    assert low == 0.0
    assert high == pytest.approx(0.2775, abs=1e-4)
    assert wilson_interval(0, 0) == [0.0, 1.0]


def test_session_sums_add_up_to_the_overall_mean(fitted_models, test_sequences):
    positions = Positions.from_sequences(test_sequences)
    probabilities = predict(fitted_models["markov"], positions)
    scores = score_positions(probabilities, positions.target(1), predict(fitted_models["oracle"], positions))
    sums = per_session(scores, positions)
    counts = position_counts(positions)
    assert sums.shape == (len(test_sequences), len(STATISTICS))
    np.testing.assert_allclose(sums.sum(axis=0) / counts.sum(), scores.mean(axis=0))


def test_no_model_is_expected_to_beat_the_ceiling(fitted_models, test_sequences):
    """For every single prediction, P*(the model's top event) <= max P*."""
    positions = Positions.from_sequences(test_sequences)
    oracle = predict(fitted_models["oracle"], positions)
    ceiling = oracle.max(axis=1)
    for name in MODEL_NAMES:
        scores = score_positions(predict(fitted_models[name], positions), positions.target(1), oracle)
        assert np.all(scores[:, 3] <= ceiling + 1e-12), name


def test_bootstrap_intervals_cover_the_truth_about_95_percent_of_the_time():
    rng = np.random.default_rng(2026)
    true_rate, repetitions, covered = 0.6, 200, 0
    for _ in range(repetitions):
        counts = rng.integers(1, 6, size=300)
        hits = rng.binomial(counts, true_rate).astype(float)
        sums = {"model": np.column_stack([hits, np.zeros((counts.size, len(STATISTICS) - 1))])}
        _, draws = bootstrap_metrics(sums, counts.astype(float), 400, rng)
        low, high = np.percentile(draws["model"][:, 0], [2.5, 97.5])
        covered += low <= true_rate <= high
    assert 0.90 <= covered / repetitions <= 0.99


def test_bootstrap_is_paired_and_reproducible():
    rng_a, rng_b = np.random.default_rng(1), np.random.default_rng(1)
    counts = np.full(50, 2.0)
    sums = {"a": np.random.default_rng(3).random((50, len(STATISTICS))), "b": np.zeros((50, len(STATISTICS)))}
    point_a, draws_a = bootstrap_metrics(sums, counts, 100, rng_a)
    point_b, draws_b = bootstrap_metrics(sums, counts, 100, rng_b, chunk=7)
    np.testing.assert_allclose(draws_a["a"], draws_b["a"])  # the chunk size does not change the result
    np.testing.assert_allclose(point_a["a"], sums["a"].sum(axis=0) / counts.sum())


def test_worked_examples_replay_each_model_on_one_session_per_segment(splits, test_sequences, fitted_models):
    labels = [session.segment for session in splits["test"]]
    ids = [session.session_id for session in splits["test"]]
    names = ["browser", "comparer", "buyer"]
    examples = worked_examples(fitted_models["markov"], fitted_models["mixture"], test_sequences, labels, ids, names)
    assert [example["segment"] for example in examples] == names
    for example in examples:
        index = ids.index(example["session_id"])
        sequence = test_sequences[index]
        assert labels[index] == example["segment"] and 6 <= len(sequence) <= 9
        assert example["events"] == [EVENT_NAMES[code] for code in sequence]
        assert [step["actual"] for step in example["steps"]] == example["events"][1:]
        for step in example["steps"]:
            prefix = sequence[: step["position"]]
            markov = fitted_models["markov"].predict_proba(prefix)
            mixture = fitted_models["mixture"].predict_proba(prefix)
            assert step["markov_top1"] == EVENT_NAMES[int(np.argmax(markov))]
            assert step["mixture_top3"] == [EVENT_NAMES[i] for i in np.argsort(-mixture, kind="stable")[:3]]
            assert step["mixture_probabilities"] == pytest.approx(np.sort(mixture)[::-1][:3])

