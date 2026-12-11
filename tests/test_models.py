import time
from dataclasses import replace

import numpy as np
import pytest

from conftest import MODEL_NAMES
from shopseq.data import sequences
from shopseq.events import LEAVE, N_EVENTS
from shopseq.generator import generate_sessions
from shopseq.models import (
    MarkovModel,
    MostFrequentModel,
    NGramModel,
    NotFittedError,
    OracleModel,
    Positions,
    SegmentMixtureModel,
    load_model,
    save_model,
)

PREFIXES = ([1], [0, 2, 2], [1, 2, 3, 4], [1, 2, 1, 2, 2, 3, 4, 5])


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_probabilities_are_non_negative_and_sum_to_one(fitted_models, test_sequences, name):
    positions = Positions.from_sequences(test_sequences[:300])
    probabilities = fitted_models[name].predict_positions(positions)
    assert probabilities.shape == (positions.size, N_EVENTS)
    assert np.all(probabilities >= 0)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-9)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_batch_and_single_predictions_agree(fitted_models, test_sequences, name):
    model = fitted_models[name]
    session = test_sequences[0]
    rows = model.predict_session(session)
    for t in range(1, len(session)):
        np.testing.assert_allclose(rows[t - 1], model.predict_proba(session[:t]), atol=1e-12)


def test_one_type_mixture_equals_the_markov_baseline(train_sequences, test_sequences):
    markov = MarkovModel(alpha=0.5).fit(train_sequences)
    mixture = SegmentMixtureModel(n_types=1, alpha=0.5, restarts=1).fit(train_sequences)
    positions = Positions.from_sequences(test_sequences[:300])
    np.testing.assert_allclose(mixture.predict_positions(positions), markov.predict_positions(positions), atol=1e-9)


def test_oracle_matches_simulated_next_event_frequencies(params):
    oracle = OracleModel(params)
    sessions = generate_sessions(params, 200_000, np.random.default_rng(99))
    for prefix in ([1], [1, 2], [0, 2, 2], [1, 2, 3]):
        n = len(prefix)
        following = [s.events[n] for s in sessions if len(s.events) > n and list(s.events[:n]) == prefix]
        assert len(following) > 1_000
        frequencies = np.bincount(following, minlength=N_EVENTS) / len(following)
        probabilities = oracle.predict_proba(prefix)
        tolerance = 5 * np.sqrt(probabilities * (1 - probabilities) / len(following)) + 1e-12
        assert np.all(np.abs(frequencies - probabilities) <= tolerance), prefix


def test_training_never_sees_segment_labels(splits, valid_sequences):
    """Shuffling the hidden labels of the training sessions changes nothing."""
    sessions = splits["train"]
    labels = np.random.default_rng(0).permutation([s.segment for s in sessions])
    relabelled = [replace(s, segment=str(label)) for s, label in zip(sessions, labels)]
    original = SegmentMixtureModel(max_types=3, restarts=2).fit(sequences(sessions), valid=valid_sequences)
    shuffled = SegmentMixtureModel(max_types=3, restarts=2).fit(sequences(relabelled), valid=valid_sequences)
    assert original.to_dict() == shuffled.to_dict()


def test_mixture_selects_the_true_number_of_segments(fitted_models):
    assert fitted_models["mixture"].n_types == 3
    rows = fitted_models["mixture"].selection
    assert [row["n_types"] for row in rows] == [1, 2, 3, 4]
    assert sum(row["selected"] for row in rows) == 1


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_one_step_forecast_equals_next_event_prediction(fitted_models, name):
    model = fitted_models[name]
    for prefix in PREFIXES:
        np.testing.assert_allclose(model.forecast(prefix, 1), model.predict_proba(prefix), atol=1e-12)


@pytest.mark.parametrize("name", ["markov", "ngram", "mixture", "oracle"])
def test_fast_forecasts_match_exact_enumeration(fitted_models, name):
    """Matrix-power forecasts equal the sum over every possible intermediate path."""
    model = fitted_models[name]
    for prefix in PREFIXES[:3]:
        for h in (2, 3):
            exact = model._enumerate_forecast(np.asarray(prefix), h)
            np.testing.assert_allclose(model.forecast(prefix, h), exact, atol=1e-9)
            assert exact.sum() == pytest.approx(1.0)


def test_continuations_are_sorted_probabilities_that_sum_to_one(fitted_models):
    found = fitted_models["mixture"].top_continuations([1, 2], length=3, k=1_000)
    probabilities = [p for _, p in found]
    assert probabilities == sorted(probabilities, reverse=True)
    assert all(0 < p <= 1 for p in probabilities)
    assert sum(probabilities) == pytest.approx(1.0)
    assert all(len(path) == 3 or path[-1] == LEAVE for path, _ in found)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_an_ended_session_predicts_leave(fitted_models, name):
    probabilities = fitted_models[name].predict_proba([0, 2, LEAVE])
    assert probabilities[LEAVE] == 1.0
    assert probabilities.sum() == 1.0


@pytest.mark.parametrize("model", [MostFrequentModel(), MarkovModel(), NGramModel(), SegmentMixtureModel(), OracleModel()])
def test_unfitted_models_refuse_to_predict(model):
    with pytest.raises(NotFittedError):
        model.predict_proba([1])


@pytest.mark.parametrize("prefix", [[], [9], [6, 1], [1, 6, 6]])
def test_invalid_prefixes_are_rejected(fitted_models, prefix):
    with pytest.raises(ValueError):
        fitted_models["markov"].predict_proba(prefix)


def test_selection_needs_validation_data(train_sequences):
    with pytest.raises(ValueError, match="validation"):
        SegmentMixtureModel().fit(train_sequences)
    with pytest.raises(ValueError, match="validation"):
        NGramModel().fit(train_sequences)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_saved_models_predict_the_same(fitted_models, tmp_path, name):
    model = fitted_models[name]
    loaded = load_model(save_model(model, tmp_path / f"{name}.json"))
    assert type(loaded) is type(model)
    for prefix in PREFIXES:
        np.testing.assert_allclose(loaded.predict_proba(prefix), model.predict_proba(prefix), atol=1e-12)
        np.testing.assert_allclose(loaded.forecast(prefix, 2), model.forecast(prefix, 2), atol=1e-12)


def test_mixture_is_close_to_the_oracle(fitted_models, test_sequences):
    positions = Positions.from_sequences(test_sequences)
    truth = fitted_models["oracle"].predict_positions(positions)
    learned = fitted_models["mixture"].predict_positions(positions)
    assert np.abs(learned - truth).max(axis=1).mean() < 0.03


def test_prediction_is_fast_enough_for_interactive_use(fitted_models):
    """NFR: a next-event prediction for a 20-event prefix takes under 10 ms."""
    model = fitted_models["mixture"]
    prefix = [1, 2] * 9 + [2, 3]
    model.predict_proba(prefix)
    started = time.perf_counter()
    for _ in range(50):
        model.predict_proba(prefix)
    assert (time.perf_counter() - started) / 50 < 0.010
