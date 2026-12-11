"""Shared fixtures: one small simulated dataset and the models fitted on it."""

from __future__ import annotations

import pytest

from shopseq.data import sequences
from shopseq.generator import default_params, make_splits
from shopseq.models import MarkovModel, MostFrequentModel, NGramModel, OracleModel, SegmentMixtureModel

MODEL_NAMES = ("most_frequent", "markov", "ngram", "mixture", "oracle")


@pytest.fixture(scope="session")
def params():
    return default_params()


@pytest.fixture(scope="session")
def splits(params):
    return make_splits(params, {"train": 3_000, "valid": 1_000, "test": 1_000}, seed=11)


@pytest.fixture(scope="session")
def train_sequences(splits):
    return sequences(splits["train"])


@pytest.fixture(scope="session")
def valid_sequences(splits):
    return sequences(splits["valid"])


@pytest.fixture(scope="session")
def test_sequences(splits):
    return sequences(splits["test"])


@pytest.fixture(scope="session")
def fitted_models(params, train_sequences, valid_sequences):
    return {
        "most_frequent": MostFrequentModel().fit(train_sequences),
        "markov": MarkovModel().fit(train_sequences),
        "ngram": NGramModel(max_order=4).fit(train_sequences, valid=valid_sequences),
        "mixture": SegmentMixtureModel(max_types=4, restarts=3).fit(train_sequences, valid=valid_sequences),
        "oracle": OracleModel(params),
    }
