from dataclasses import replace

import numpy as np
import pytest

from shopseq.events import EVENT_NAMES, LEAVE, N_EVENTS
from shopseq.generator import (
    GeneratorParams,
    default_params,
    generate_sessions,
    make_splits,
    summarize,
    validate_params,
)


def test_every_session_ends_with_exactly_one_leave(splits):
    for sessions in splits.values():
        for session in sessions:
            assert session.events[-1] == LEAVE
            assert LEAVE not in session.events[:-1]
            assert len(session.events) == len(session.timestamps_ms)
            assert list(session.timestamps_ms) == sorted(session.timestamps_ms)


def test_same_seed_gives_identical_sessions(params):
    first = make_splits(params, {"train": 200, "test": 100}, seed=5)
    again = make_splits(params, {"train": 200, "test": 100}, seed=5)
    other = make_splits(params, {"train": 200}, seed=6)
    assert first == again
    assert other["train"] != first["train"]


def test_a_split_does_not_depend_on_which_other_splits_are_requested(params):
    alone = make_splits(params, {"test": 100}, seed=5)["test"]
    together = make_splits(params, {"train": 50, "valid": 50, "test": 100}, seed=5)["test"]
    assert alone == together


def test_empirical_frequencies_match_the_parameters(params):
    """Segment shares, start events and transitions agree with the configuration within 5 standard errors."""
    arrays = validate_params(params)
    sessions = generate_sessions(params, 60_000, np.random.default_rng(123))
    for k, name in enumerate(arrays.segment_names):
        mine = [session for session in sessions if session.segment == name]
        share, prior = len(mine) / len(sessions), arrays.priors[k]
        assert abs(share - prior) <= 5 * np.sqrt(prior * (1 - prior) / len(sessions))

        first = np.bincount([session.events[0] for session in mine], minlength=N_EVENTS) / len(mine)
        expected = arrays.start[k]
        assert np.all(np.abs(first - expected) <= 5 * np.sqrt(expected * (1 - expected) / len(mine)) + 1e-12)

        counts = np.zeros((N_EVENTS, N_EVENTS))
        for session in mine:
            events = np.asarray(session.events)
            np.add.at(counts, (events[:-1], events[1:]), 1)
        for row in range(LEAVE):
            n = counts[row].sum()
            if n < 500:
                continue
            expected = arrays.trans[k, row]
            error = np.abs(counts[row] / n - expected)
            assert np.all(error <= 5 * np.sqrt(expected * (1 - expected) / n) + 1e-12), (name, EVENT_NAMES[row])


def test_default_segments_behave_differently(splits):
    by_segment = summarize(splits["train"])["by_segment"]
    assert by_segment["buyer"]["conversion"] > 0.5
    assert by_segment["browser"]["conversion"] < 0.05
    assert by_segment["comparer"]["mean_length"] > by_segment["buyer"]["mean_length"]


def _change_segment(params: GeneratorParams, name: str, **changes) -> GeneratorParams:
    segments = tuple(replace(s, **changes) if s.name == name else s for s in params.segments)
    return replace(params, segments=segments)


def _change_row(params: GeneratorParams, name: str, event: str, row: dict) -> GeneratorParams:
    segment = next(s for s in params.segments if s.name == name)
    return _change_segment(params, name, transitions={**segment.transitions, event: row})


@pytest.mark.parametrize(
    "make_invalid, expected",
    [
        (lambda p: _change_row(p, "buyer", "cart", {"checkout": 1.0}), ["'buyer'", "'cart'", "'leave'"]),
        (lambda p: _change_row(p, "comparer", "view", {"view": 0.5, "leave": 0.4}), ["'comparer'", "'view'", "sum to 1"]),
        (lambda p: _change_row(p, "browser", "home", {"basket": 0.5, "leave": 0.5}), ["'browser'", "'home'", "'basket'"]),
        (lambda p: _change_segment(p, "buyer", start={"home": 0.5, "leave": 0.5}), ["'buyer'", "start", "'leave'"]),
        (lambda p: _change_segment(p, "buyer", prior=0.3), ["priors must sum to 1"]),
    ],
)
def test_invalid_parameters_name_the_segment_and_event(make_invalid, expected):
    with pytest.raises(ValueError) as error:
        validate_params(make_invalid(default_params()))
    for fragment in expected:
        assert fragment in str(error.value)


def test_parameters_round_trip_through_a_dictionary(params):
    assert GeneratorParams.from_dict(params.to_dict()) == params
