"""Ground-truth shopper segments and the session simulator.

Each simulated visitor belongs to one hidden segment for the whole session.
Within a segment, events follow a first-order Markov chain that ends in the
absorbing ``leave`` event. Timestamps come from exponential dwell times whose
mean depends only on the event type, so they carry no information about the
segment beyond the events themselves (which keeps the oracle Bayes-optimal).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .data import SPLITS, Session
from .events import EVENT_DESCRIPTIONS, EVENT_NAMES, LEAVE, N_EVENTS

MAX_EVENTS = 10_000
"""Guard against degenerate parameters: no session may exceed this many events."""

_SUM_TOLERANCE = 1e-6
_DAY_MS = 24 * 3600 * 1000
_JAN_1_2026_MS = 1_767_225_600_000

SPLIT_WINDOWS_MS: dict[str, tuple[int, int]] = {
    "train": (_JAN_1_2026_MS, 28 * _DAY_MS),
    "valid": (_JAN_1_2026_MS + 28 * _DAY_MS, 7 * _DAY_MS),
    "test": (_JAN_1_2026_MS + 35 * _DAY_MS, 28 * _DAY_MS),
}
"""Calendar window of session start times per split (test sessions come last)."""

SEED_STREAMS: tuple[str, ...] = ("data", "models", "bootstrap", "learning_curve")


def seed_stream(seed: int, name: str) -> np.random.SeedSequence:
    """Independent random stream ``name`` derived from the root seed."""
    return np.random.SeedSequence(int(seed), spawn_key=(SEED_STREAMS.index(name),))


@dataclass(frozen=True)
class SegmentProfile:
    """Behaviour of one hidden shopper segment, keyed by event names."""

    name: str
    prior: float
    start: Mapping[str, float]
    transitions: Mapping[str, Mapping[str, float]]
    description: str = ""


@dataclass(frozen=True)
class ParamArrays:
    """Validated parameters as dense arrays aligned with the event catalog."""

    segment_names: tuple[str, ...]
    priors: np.ndarray  # (S,)
    start: np.ndarray  # (S, 7)
    trans: np.ndarray  # (S, 7, 7); the leave row stays in leave
    dwell_seconds: np.ndarray  # (7,) mean time spent after each event type


@dataclass(frozen=True)
class GeneratorParams:
    """Ground truth of the simulator: segments plus dwell-time means."""

    segments: tuple[SegmentProfile, ...]
    dwell_mean_seconds: Mapping[str, float] = field(default_factory=dict)

    @property
    def segment_names(self) -> tuple[str, ...]:
        return tuple(segment.name for segment in self.segments)

    def arrays(self) -> ParamArrays:
        """Validate and convert to dense arrays (see :func:`validate_params`)."""
        return validate_params(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "catalog": [
                {"code": code, "event": name, "description": EVENT_DESCRIPTIONS[name]}
                for code, name in enumerate(EVENT_NAMES)
            ],
            "segments": [
                {
                    "name": segment.name,
                    "description": segment.description,
                    "prior": segment.prior,
                    "start": dict(segment.start),
                    "transitions": {event: dict(row) for event, row in segment.transitions.items()},
                }
                for segment in self.segments
            ],
            "dwell_mean_seconds": dict(self.dwell_mean_seconds),
        }

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> "GeneratorParams":
        catalog = document.get("catalog")
        if catalog is not None and [entry["event"] for entry in catalog] != list(EVENT_NAMES):
            raise ValueError("the parameter file uses a different event catalog")
        segments = tuple(
            SegmentProfile(
                name=str(entry["name"]),
                prior=float(entry["prior"]),
                start={str(k): float(v) for k, v in entry["start"].items()},
                transitions={
                    str(event): {str(k): float(v) for k, v in row.items()}
                    for event, row in entry["transitions"].items()
                },
                description=str(entry.get("description", "")),
            )
            for entry in document["segments"]
        )
        dwell = {str(k): float(v) for k, v in document.get("dwell_mean_seconds", {}).items()}
        params = cls(segments=segments, dwell_mean_seconds=dwell)
        validate_params(params)
        return params


def default_params() -> GeneratorParams:
    """The three default shopper segments used throughout the benchmark."""
    browser = SegmentProfile(
        name="browser",
        prior=0.45,
        description="Lands on the home page and wanders between products; rarely buys.",
        start={"home": 0.65, "search": 0.10, "view": 0.25},
        transitions={
            "home": {"search": 0.10, "view": 0.70, "cart": 0.02, "leave": 0.18},
            "search": {"home": 0.05, "search": 0.05, "view": 0.70, "leave": 0.20},
            "view": {"home": 0.15, "search": 0.05, "view": 0.58, "add_to_cart": 0.04, "leave": 0.18},
            "add_to_cart": {"home": 0.10, "search": 0.05, "view": 0.55, "cart": 0.10, "leave": 0.20},
            "cart": {"home": 0.15, "view": 0.30, "checkout": 0.05, "leave": 0.50},
            "checkout": {"home": 0.10, "view": 0.10, "leave": 0.80},
        },
    )
    comparer = SegmentProfile(
        name="comparer",
        prior=0.35,
        description="Searches and alternates between results and products; often abandons the cart.",
        start={"home": 0.15, "search": 0.75, "view": 0.10},
        transitions={
            "home": {"search": 0.80, "view": 0.10, "leave": 0.10},
            "search": {"search": 0.10, "view": 0.82, "leave": 0.08},
            "view": {"search": 0.52, "view": 0.22, "add_to_cart": 0.14, "cart": 0.02, "leave": 0.10},
            "add_to_cart": {"search": 0.45, "view": 0.15, "cart": 0.30, "leave": 0.10},
            "cart": {"search": 0.20, "view": 0.15, "checkout": 0.20, "leave": 0.45},
            "checkout": {"search": 0.10, "leave": 0.90},
        },
    )
    buyer = SegmentProfile(
        name="buyer",
        prior=0.20,
        description="Goal-directed: search, view, add to cart, check out.",
        start={"home": 0.20, "search": 0.50, "view": 0.30},
        transitions={
            "home": {"search": 0.65, "view": 0.25, "cart": 0.05, "leave": 0.05},
            "search": {"search": 0.05, "view": 0.90, "leave": 0.05},
            "view": {"search": 0.08, "view": 0.17, "add_to_cart": 0.65, "cart": 0.05, "leave": 0.05},
            "add_to_cart": {"view": 0.15, "cart": 0.65, "checkout": 0.15, "leave": 0.05},
            "cart": {"view": 0.05, "checkout": 0.85, "leave": 0.10},
            "checkout": {"view": 0.05, "leave": 0.95},
        },
    )
    dwell = {
        "home": 20.0,
        "search": 25.0,
        "view": 45.0,
        "add_to_cart": 8.0,
        "cart": 30.0,
        "checkout": 90.0,
        "leave": 0.0,
    }
    return GeneratorParams(segments=(browser, comparer, buyer), dwell_mean_seconds=dwell)


def _probability_vector(mapping: Mapping[str, float], where: str) -> np.ndarray:
    vector = np.zeros(N_EVENTS)
    for name, value in mapping.items():
        if name not in EVENT_NAMES:
            raise ValueError(f"{where}: unknown event {name!r}; valid events are: {', '.join(EVENT_NAMES)}")
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{where}: probability of {name!r} must be a non-negative number, got {value}")
        vector[EVENT_NAMES.index(name)] = value
    total = vector.sum()
    if abs(total - 1.0) > _SUM_TOLERANCE:
        raise ValueError(f"{where}: probabilities must sum to 1, got {total:.6f}")
    return vector / total


# @cpt-dod:cpt-shopseq-dod-generator-simulator:p1
# @cpt-algo:cpt-shopseq-algo-generator-validate-params:p1
def validate_params(params: GeneratorParams) -> ParamArrays:
    """Check the behaviour parameters and return them as dense arrays.

    Raises ``ValueError`` naming the offending segment (and event) when a prior,
    start distribution or transition row is invalid.
    """
    segments = params.segments
    if not segments:
        raise ValueError("at least one shopper segment is required")
    names = [segment.name for segment in segments]
    if len(set(names)) != len(names):
        raise ValueError(f"segment names must be unique, got {names}")
    # @cpt-begin:cpt-shopseq-algo-generator-validate-params:p1:inst-check-priors
    priors = np.array([float(segment.prior) for segment in segments])
    for segment, prior in zip(segments, priors):
        if not math.isfinite(prior) or prior <= 0:
            raise ValueError(f"segment {segment.name!r}: prior must be positive, got {prior}")
    if abs(priors.sum() - 1.0) > _SUM_TOLERANCE:
        raise ValueError(f"segment priors must sum to 1, got {priors.sum():.6f} for segments {names}")
    priors = priors / priors.sum()
    # @cpt-end:cpt-shopseq-algo-generator-validate-params:p1:inst-check-priors
    start = np.zeros((len(segments), N_EVENTS))
    trans = np.zeros((len(segments), N_EVENTS, N_EVENTS))
    non_terminal = EVENT_NAMES[:LEAVE]
    for k, segment in enumerate(segments):
        # @cpt-begin:cpt-shopseq-algo-generator-validate-params:p1:inst-check-start
        start[k] = _probability_vector(segment.start, f"segment {segment.name!r}, start distribution")
        if start[k, LEAVE] > 0:
            raise ValueError(f"segment {segment.name!r}, start distribution: a session cannot start with 'leave'")
        # @cpt-end:cpt-shopseq-algo-generator-validate-params:p1:inst-check-start
        # @cpt-begin:cpt-shopseq-algo-generator-validate-params:p1:inst-check-rows
        for event in segment.transitions:
            if event not in non_terminal:
                raise ValueError(
                    f"segment {segment.name!r}, event {event!r}: transition rows are defined for "
                    f"non-terminal events only ({', '.join(non_terminal)})"
                )
        for code, event in enumerate(non_terminal):
            where = f"segment {segment.name!r}, event {event!r}"
            if event not in segment.transitions:
                raise ValueError(f"{where}: transition row is missing")
            trans[k, code] = _probability_vector(segment.transitions[event], where)
            if trans[k, code, LEAVE] <= 0:
                raise ValueError(f"{where}: 'leave' must have positive probability so that every session ends")
        # @cpt-end:cpt-shopseq-algo-generator-validate-params:p1:inst-check-rows
    dwell = np.zeros(N_EVENTS)
    for name, value in params.dwell_mean_seconds.items():
        if name not in EVENT_NAMES or not math.isfinite(float(value)) or float(value) < 0:
            raise ValueError(f"dwell time for {name!r} must be a known event with a non-negative mean, got {value}")
        dwell[EVENT_NAMES.index(name)] = float(value)
    # @cpt-begin:cpt-shopseq-algo-generator-validate-params:p1:inst-return-arrays
    trans[:, LEAVE, :] = 0.0
    trans[:, LEAVE, LEAVE] = 1.0
    return ParamArrays(tuple(names), priors, start, trans, dwell)
    # @cpt-end:cpt-shopseq-algo-generator-validate-params:p1:inst-return-arrays


def _cumulative(probabilities: np.ndarray) -> np.ndarray:
    cumulative = np.cumsum(probabilities, axis=-1)
    cumulative[..., -1] = 1.0  # guard against rounding so every draw lands in range
    return cumulative


def _draw(cumulative_rows: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    """Inverse-CDF draw: one category per row of ``cumulative_rows``."""
    return (cumulative_rows <= uniforms[:, None]).sum(axis=1).astype(np.int64)


# @cpt-algo:cpt-shopseq-algo-generator-sample-session:p1
# @cpt-state:cpt-shopseq-state-generator-visitor-session:p1
def generate_sessions(
    params: GeneratorParams,
    n: int,
    rng: np.random.Generator,
    prefix: str = "session",
    window_ms: tuple[int, int] = SPLIT_WINDOWS_MS["train"],
) -> list[Session]:
    """Simulate ``n`` sessions; all sessions are simulated side by side for speed.

    Sessions are returned in order of their start time and numbered
    ``<prefix>-000001`` onwards.
    """
    if n < 0:
        raise ValueError(f"number of sessions must be non-negative, got {n}")
    if n == 0:
        return []
    arrays = validate_params(params)
    # @cpt-begin:cpt-shopseq-algo-generator-sample-session:p1:inst-draw-segment
    segment = np.searchsorted(_cumulative(arrays.priors), rng.random(n), side="right").astype(np.int64)
    # @cpt-end:cpt-shopseq-algo-generator-sample-session:p1:inst-draw-segment
    # @cpt-begin:cpt-shopseq-algo-generator-sample-session:p1:inst-run-session
    cumulative_start = _cumulative(arrays.start)
    cumulative_trans = _cumulative(arrays.trans)
    # @cpt-begin:cpt-shopseq-state-generator-visitor-session:p1:inst-to-active
    current = _draw(cumulative_start[segment], rng.random(n))
    # @cpt-end:cpt-shopseq-state-generator-visitor-session:p1:inst-to-active
    columns = [current.copy()]
    lengths = np.ones(n, dtype=np.int64)
    active = np.flatnonzero(current != LEAVE)
    while active.size:
        if len(columns) >= MAX_EVENTS:
            raise RuntimeError(f"a session exceeded {MAX_EVENTS} events; the behaviour parameters are degenerate")
        # @cpt-begin:cpt-shopseq-state-generator-visitor-session:p1:inst-to-ended
        drawn = _draw(cumulative_trans[segment[active], current[active]], rng.random(active.size))
        column = np.full(n, -1, dtype=np.int64)
        column[active] = drawn
        columns.append(column)
        current[active] = drawn
        lengths[active] += 1
        active = active[drawn != LEAVE]
        # @cpt-end:cpt-shopseq-state-generator-visitor-session:p1:inst-to-ended
    matrix = np.stack(columns, axis=1)
    flat_events = matrix[matrix >= 0]  # row-major: each session's events stay contiguous
    # @cpt-end:cpt-shopseq-algo-generator-sample-session:p1:inst-run-session
    # @cpt-begin:cpt-shopseq-algo-generator-sample-session:p1:inst-draw-timestamps
    window_start, window_length = window_ms
    session_start = window_start + rng.integers(0, window_length, size=n)
    dwell_ms = np.rint(1000.0 * arrays.dwell_seconds[flat_events] * rng.exponential(1.0, size=flat_events.size))
    dwell_ms = dwell_ms.astype(np.int64)
    bounds = np.concatenate([[0], np.cumsum(lengths)])
    owner = np.repeat(np.arange(n), lengths)
    elapsed = np.cumsum(dwell_ms) - dwell_ms  # time before each event, across all sessions
    elapsed -= elapsed[bounds[:-1]][owner]  # restart the clock at every session
    timestamps = session_start[owner] + elapsed
    # @cpt-end:cpt-shopseq-algo-generator-sample-session:p1:inst-draw-timestamps
    # @cpt-begin:cpt-shopseq-algo-generator-sample-session:p1:inst-return-session
    names = arrays.segment_names
    sessions = []
    for rank, i in enumerate(np.argsort(session_start, kind="stable"), start=1):
        lo, hi = bounds[i], bounds[i + 1]
        sessions.append(
            Session(
                session_id=f"{prefix}-{rank:06d}",
                segment=names[segment[i]],
                events=tuple(flat_events[lo:hi].tolist()),
                timestamps_ms=tuple(timestamps[lo:hi].tolist()),
            )
        )
    return sessions
    # @cpt-end:cpt-shopseq-algo-generator-sample-session:p1:inst-return-session


# @cpt-flow:cpt-shopseq-flow-generator-generate-dataset:p1
def make_splits(params: GeneratorParams, sizes: Mapping[str, int], seed: int) -> dict[str, list[Session]]:
    """Simulate the train, validation and test splits from one root seed.

    The same seed always yields the same sessions, whichever command asks.
    """
    for split, size in sizes.items():
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
        if int(size) <= 0:
            raise ValueError(f"split {split!r} must contain at least one session, got {size}")
    # @cpt-begin:cpt-shopseq-flow-generator-generate-dataset:p1:inst-spawn-seeds
    children = dict(zip(SPLITS, seed_stream(seed, "data").spawn(len(SPLITS))))
    # @cpt-end:cpt-shopseq-flow-generator-generate-dataset:p1:inst-spawn-seeds
    # @cpt-begin:cpt-shopseq-flow-generator-generate-dataset:p1:inst-generate-splits
    splits = {}
    for split in SPLITS:
        if split in sizes:
            rng = np.random.default_rng(children[split])
            splits[split] = generate_sessions(params, int(sizes[split]), rng, split, SPLIT_WINDOWS_MS[split])
    return splits
    # @cpt-end:cpt-shopseq-flow-generator-generate-dataset:p1:inst-generate-splits


def summarize(sessions: Sequence[Session]) -> dict[str, Any]:
    """Counts, mean length and conversion (share of sessions with a checkout)."""
    if not sessions:
        return {"sessions": 0}
    lengths = np.array([session.length for session in sessions])
    checkout = EVENT_NAMES.index("checkout")
    converted = np.array([checkout in session.events for session in sessions])
    by_segment = {}
    for name in sorted({session.segment for session in sessions}):
        mask = np.array([session.segment == name for session in sessions])
        by_segment[name] = {
            "sessions": int(mask.sum()),
            "mean_length": float(lengths[mask].mean()),
            "conversion": float(converted[mask].mean()),
        }
    return {
        "sessions": len(sessions),
        "events": int(lengths.sum()),
        "mean_length": float(lengths.mean()),
        "median_length": float(np.median(lengths)),
        "max_length": int(lengths.max()),
        "conversion": float(converted.mean()),
        "by_segment": by_segment,
    }
