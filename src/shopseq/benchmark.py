"""End-to-end benchmark: simulate, train, score, bootstrap, diagnose, report.

``run_benchmark(BenchmarkConfig())`` reproduces every number in the report.
Each random step draws from its own stream derived from the root seed, so the
data are identical to what ``shopseq generate`` writes for the same seed, and
two runs write byte-identical ``metrics.json`` files.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .data import Session, segment_labels, sequences
from .evaluation import (
    accuracy_by_horizon,
    accuracy_by_position,
    accuracy_by_segment,
    bootstrap_metrics,
    per_session,
    position_counts,
    predict,
    score_positions,
    segment_recovery,
    summarize_bootstrap,
    worked_examples,
)
from .generator import GeneratorParams, default_params, generate_sessions, make_splits, seed_stream, summarize
from .models import (
    MarkovModel,
    MostFrequentModel,
    NextEventModel,
    NGramModel,
    OracleModel,
    Positions,
    SegmentMixtureModel,
    load_model,
    save_model,
)
from .models.base import PAD
from .report import write_report

METRICS_FORMAT_VERSION = 1
MODEL_ORDER: tuple[str, ...] = ("most_frequent", "markov", "ngram", "mixture", "oracle")
BASELINE, PROPOSED, ORACLE = "markov", "mixture", "oracle"
COMPARISONS: tuple[tuple[str, str], ...] = (
    ("mixture", "most_frequent"),
    ("mixture", "markov"),
    ("mixture", "ngram"),
    ("ngram", "markov"),
    ("markov", "most_frequent"),
    ("oracle", "mixture"),
)
ALIGNMENT_FILE = "mixture_alignment.json"

Progress = Callable[[str], None]


def _silent(_: str) -> None:
    return None


@dataclass(frozen=True)
class BenchmarkConfig:
    """Every setting that influences ``metrics.json``."""

    seed: int = 2026
    n_train: int = 20_000
    n_valid: int = 5_000
    n_test: int = 20_000
    bootstrap: int = 2_000
    segment_bootstrap: int = 1_000
    restarts: int = 8
    max_types: int = 6
    max_order: int = 6
    horizons: int = 3
    learning_curve: bool = True
    curve_sizes: tuple[int, ...] = (50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000)
    curve_repeats: int = 3
    curve_restarts: int = 4
    quick_mode: bool = False

    @classmethod
    def quick(cls, seed: int = 2026) -> "BenchmarkConfig":
        """A smoke-test configuration that finishes in seconds; it skips the learning curve."""
        return cls(
            seed=seed,
            n_train=2_000,
            n_valid=1_000,
            n_test=2_000,
            bootstrap=300,
            segment_bootstrap=200,
            restarts=3,
            learning_curve=False,
            quick_mode=True,
        )

    def validate(self) -> None:
        positive = ("n_train", "n_valid", "n_test", "bootstrap", "segment_bootstrap", "restarts", "max_types",
                    "curve_repeats", "curve_restarts")
        for name in positive:
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")
        if not 1 <= self.max_order <= 6:
            raise ValueError(f"max_order must be between 1 and 6, got {self.max_order}")
        if not 1 <= self.horizons <= PAD:
            raise ValueError(f"horizons must be between 1 and {PAD}, got {self.horizons}")
        if not self.curve_sizes or min(self.curve_sizes) < 1:
            raise ValueError("learning-curve sizes must be positive")


class RunStage(Enum):
    CONFIGURED = "configured"
    DATA_READY = "data ready"
    MODELS_READY = "models ready"
    EVALUATED = "evaluated"
    REPORTED = "reported"


_NEXT_STAGE = {
    RunStage.CONFIGURED: RunStage.DATA_READY,
    RunStage.DATA_READY: RunStage.MODELS_READY,
    RunStage.MODELS_READY: RunStage.EVALUATED,
    RunStage.EVALUATED: RunStage.REPORTED,
}


@dataclass
class BenchmarkRun:
    """Tracks the stage of one run; stages can only be reached in order."""

    stage: RunStage = RunStage.CONFIGURED
    timings: dict[str, float] = field(default_factory=dict)
    _clock: float = field(default_factory=time.perf_counter)

    # @cpt-state:cpt-shopseq-state-benchmark-run:p1
    def advance(self, target: RunStage) -> None:
        expected = _NEXT_STAGE.get(self.stage)
        if target is not expected:
            raise RuntimeError(f"cannot move from {self.stage.value!r} to {target.value!r}")
        now = time.perf_counter()
        self.timings[target.name.lower()] = round(now - self._clock, 3)
        self._clock = now
        self.stage = target


@dataclass
class BenchmarkResult:
    config: BenchmarkConfig
    metrics: dict[str, Any]
    run_info: dict[str, Any]
    models: dict[str, NextEventModel]
    splits: dict[str, list[Session]]
    params: GeneratorParams
    stage: RunStage
    files: list[Path] = field(default_factory=list)


def _model_seed(seed: int) -> int:
    return int(seed_stream(seed, "models").generate_state(1)[0])


def train_models(
    train: Sequence[np.ndarray],
    valid: Sequence[np.ndarray],
    params: GeneratorParams,
    config: BenchmarkConfig,
    timings: dict[str, float] | None = None,
    progress: Progress = _silent,
) -> dict[str, NextEventModel]:
    """Fit the baselines, the n-gram reference and the mixture; build the oracle."""
    builders: dict[str, Callable[[], NextEventModel]] = {
        "most_frequent": lambda: MostFrequentModel().fit(train),
        "markov": lambda: MarkovModel().fit(train),
        "ngram": lambda: NGramModel(max_order=config.max_order).fit(train, valid=valid),
        "mixture": lambda: SegmentMixtureModel(
            max_types=config.max_types, restarts=config.restarts, seed=_model_seed(config.seed)
        ).fit(train, valid=valid),
        "oracle": lambda: OracleModel(params),
    }
    models = {}
    for name in MODEL_ORDER:
        started = time.perf_counter()
        models[name] = builders[name]()
        if timings is not None:
            timings[f"fit_{name}"] = round(time.perf_counter() - started, 3)
        progress(f"  fitted {models[name].describe()}")
    return models


def evaluate_models(
    models: Mapping[str, NextEventModel],
    test: Sequence[Session],
    config: BenchmarkConfig,
    segment_names: Sequence[str],
) -> dict[str, Any]:
    """Score every model on the test sessions; statistics and diagnostics."""
    test_sequences = sequences(test)
    labels = segment_labels(test)  # evaluation only
    positions = Positions.from_sequences(test_sequences)
    counts = position_counts(positions)
    targets = positions.target(1)
    main_rng, segment_rng, horizon_rng = (np.random.default_rng(s) for s in seed_stream(config.seed, "bootstrap").spawn(3))
    # @cpt-begin:cpt-shopseq-flow-benchmark-run-benchmark:p1:inst-score-test
    oracle_probabilities = predict(models[ORACLE], positions)
    scores = {
        name: score_positions(
            oracle_probabilities if name == ORACLE else predict(model, positions), targets, oracle_probabilities
        )
        for name, model in models.items()
    }
    sums = {name: per_session(values, positions) for name, values in scores.items()}
    # @cpt-end:cpt-shopseq-flow-benchmark-run-benchmark:p1:inst-score-test
    # @cpt-begin:cpt-shopseq-flow-benchmark-run-benchmark:p1:inst-compute-statistics
    point, draws = bootstrap_metrics(sums, counts, config.bootstrap, main_rng)
    summary = summarize_bootstrap(point, draws, baseline=BASELINE, oracle=ORACLE, comparisons=COMPARISONS)
    # @cpt-end:cpt-shopseq-flow-benchmark-run-benchmark:p1:inst-compute-statistics
    # @cpt-begin:cpt-shopseq-flow-benchmark-run-benchmark:p1:inst-diagnostics
    diagnostics = {
        "by_position": accuracy_by_position(positions, scores, ORACLE, lead=(PROPOSED, BASELINE)),
        "by_segment": accuracy_by_segment(
            sums, counts, labels, segment_names, config.segment_bootstrap, segment_rng, ORACLE
        ),
        "horizons": accuracy_by_horizon(models, positions, ORACLE, config.horizons, config.bootstrap, horizon_rng),
        "segment_recovery": segment_recovery(models[PROPOSED], models[ORACLE], test_sequences, labels, positions),
        "examples": worked_examples(
            models[BASELINE], models[PROPOSED], test_sequences, labels, [s.session_id for s in test], segment_names
        ),
    }
    # @cpt-end:cpt-shopseq-flow-benchmark-run-benchmark:p1:inst-diagnostics
    return {"scored_predictions": positions.size, **summary, **diagnostics}


# @cpt-algo:cpt-shopseq-algo-benchmark-learning-curve:p1
def learning_curve(
    params: GeneratorParams,
    valid: Sequence[np.ndarray],
    test: Sequence[np.ndarray],
    oracle: NextEventModel,
    config: BenchmarkConfig,
    progress: Progress = _silent,
) -> dict[str, Any]:
    """Test accuracy as a function of training-set size, on fresh training sets."""
    positions = Positions.from_sequences(list(test))
    targets = positions.target(1)
    oracle_probabilities = predict(oracle, positions)
    ceiling = float(oracle_probabilities.max(axis=1).mean())
    sizes = sorted(set(int(size) for size in config.curve_sizes))
    streams = seed_stream(config.seed, "learning_curve").spawn(len(sizes) * config.curve_repeats)
    runs = []
    for i, size in enumerate(sizes):
        for repeat in range(config.curve_repeats):
            data_stream, model_stream = streams[i * config.curve_repeats + repeat].spawn(2)
            # @cpt-begin:cpt-shopseq-algo-benchmark-learning-curve:p1:inst-draw-train
            train = sequences(generate_sessions(params, size, np.random.default_rng(data_stream), prefix="curve"))
            # @cpt-end:cpt-shopseq-algo-benchmark-learning-curve:p1:inst-draw-train
            # @cpt-begin:cpt-shopseq-algo-benchmark-learning-curve:p1:inst-fit-and-score
            fitted = {
                "markov": MarkovModel().fit(train),
                "ngram": NGramModel(max_order=config.max_order).fit(train, valid=valid),
                "mixture": SegmentMixtureModel(
                    max_types=config.max_types,
                    restarts=config.curve_restarts,
                    seed=int(model_stream.generate_state(1)[0]),
                ).fit(train, valid=valid),
            }
            for name, model in fitted.items():
                probabilities = predict(model, positions)
                scores = score_positions(probabilities, targets, oracle_probabilities)
                runs.append(
                    {
                        "train_sessions": size,
                        "repeat": repeat,
                        "model": name,
                        "top1": float(scores[:, 0].mean()),
                        "expected_top1": float(scores[:, 3].mean()),
                        "log_loss": float(scores[:, 2].mean()),
                        "complexity": model.n_types if name == "mixture" else (model.order if name == "ngram" else 1),
                    }
                )
            # @cpt-end:cpt-shopseq-algo-benchmark-learning-curve:p1:inst-fit-and-score
        progress(f"  learning curve: {size} training sessions done")
    # @cpt-begin:cpt-shopseq-algo-benchmark-learning-curve:p1:inst-aggregate
    summary = []
    for size in sizes:
        for name in ("markov", "ngram", "mixture"):
            rows = [run for run in runs if run["train_sessions"] == size and run["model"] == name]
            entry: dict[str, Any] = {"train_sessions": size, "model": name}
            for metric in ("top1", "expected_top1", "log_loss"):
                values = np.array([row[metric] for row in rows])
                entry[metric] = {"mean": float(values.mean()), "min": float(values.min()), "max": float(values.max())}
            summary.append(entry)
    return {
        "sizes": sizes,
        "repeats": config.curve_repeats,
        "restarts": config.curve_restarts,
        "ceiling_top1": ceiling,
        "summary": summary,
        "runs": runs,
    }
    # @cpt-end:cpt-shopseq-algo-benchmark-learning-curve:p1:inst-aggregate


def assemble_metrics(
    config: BenchmarkConfig,
    splits: Mapping[str, Sequence[Session]],
    models: Mapping[str, NextEventModel],
    evaluation: Mapping[str, Any],
    curve: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build the ``metrics.json`` document (contract ``cpt-shopseq-contract-metrics-file``)."""
    mixture, ngram = models[PROPOSED], models["ngram"]
    settings = asdict(config)
    settings["curve_sizes"] = list(config.curve_sizes)
    return {
        "format_version": METRICS_FORMAT_VERSION,
        "settings": settings,
        "dataset": {
            **{split: summarize(sessions) for split, sessions in splits.items()},
            "scored_test_predictions": evaluation["scored_predictions"],
        },
        "models": {
            name: {"description": models[name].describe(), **evaluation["models"][name]} for name in models
        },
        "comparisons": evaluation["comparisons"],
        "ceiling": evaluation["ceiling"],
        "by_position": evaluation["by_position"],
        "by_segment": evaluation["by_segment"],
        "horizons": evaluation["horizons"],
        "model_selection": {
            "mixture": {"selected_types": mixture.n_types, "candidates": mixture.selection},
            "ngram": {"selected_order": ngram.order, "candidates": ngram.selection},
        },
        "segment_recovery": evaluation["segment_recovery"],
        "examples": evaluation["examples"],
        "learning_curve": curve,
    }


def runtime_info(timings: Mapping[str, float]) -> dict[str, Any]:
    """Wall-clock timings and library versions: kept out of ``metrics.json`` on purpose."""
    import matplotlib

    from . import __version__

    return {
        "shopseq": __version__,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
        "timings_seconds": dict(timings),
    }


def save_models(models: Mapping[str, NextEventModel], folder: Path | str, alignment: Mapping[str, Any] | None = None) -> list[Path]:
    folder = Path(folder)
    paths = [save_model(model, folder / f"{name}.json") for name, model in models.items()]
    if alignment is not None:
        path = folder / ALIGNMENT_FILE
        document = {
            "type_to_segment": list(alignment["type_to_segment"]),
            "note": "Display names only, matched to hidden segments on test data during evaluation; the model never sees them.",
        }
        path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
        paths.append(path)
    return paths


def load_models(folder: Path | str, names: Sequence[str] = MODEL_ORDER) -> dict[str, NextEventModel]:
    folder = Path(folder)
    return {name: load_model(folder / f"{name}.json") for name in names}


def load_alignment(folder: Path | str) -> list[str] | None:
    path = Path(folder) / ALIGNMENT_FILE
    if not path.exists():
        return None
    return list(json.loads(path.read_text(encoding="utf-8"))["type_to_segment"])


# @cpt-dod:cpt-shopseq-dod-benchmark-pipeline-report:p1
# @cpt-flow:cpt-shopseq-flow-benchmark-run-benchmark:p1
def run_benchmark(
    config: BenchmarkConfig | None = None,
    out_dir: Path | str | None = None,
    progress: Progress = _silent,
) -> BenchmarkResult:
    """Run the whole pipeline; write the results when ``out_dir`` is given."""
    config = config or BenchmarkConfig()
    config.validate()
    run = BenchmarkRun()
    params = default_params()
    # @cpt-begin:cpt-shopseq-flow-benchmark-run-benchmark:p1:inst-make-data
    progress(f"Simulating {config.n_train} train, {config.n_valid} validation and {config.n_test} test sessions")
    splits = make_splits(params, {"train": config.n_train, "valid": config.n_valid, "test": config.n_test}, config.seed)
    train, valid = sequences(splits["train"]), sequences(splits["valid"])
    # @cpt-end:cpt-shopseq-flow-benchmark-run-benchmark:p1:inst-make-data
    # @cpt-begin:cpt-shopseq-state-benchmark-run:p1:inst-data-ready
    run.advance(RunStage.DATA_READY)
    # @cpt-end:cpt-shopseq-state-benchmark-run:p1:inst-data-ready
    # @cpt-begin:cpt-shopseq-flow-benchmark-run-benchmark:p1:inst-train-models
    progress("Training models")
    models = train_models(train, valid, params, config, run.timings, progress)
    # @cpt-end:cpt-shopseq-flow-benchmark-run-benchmark:p1:inst-train-models
    # @cpt-begin:cpt-shopseq-state-benchmark-run:p1:inst-models-ready
    run.advance(RunStage.MODELS_READY)
    # @cpt-end:cpt-shopseq-state-benchmark-run:p1:inst-models-ready
    progress(f"Scoring {len(splits['test'])} test sessions and bootstrapping ({config.bootstrap} replicates)")
    evaluation = evaluate_models(models, splits["test"], config, params.segment_names)
    # @cpt-begin:cpt-shopseq-flow-benchmark-run-benchmark:p1:inst-learning-curve
    curve = None
    if config.learning_curve:
        progress("Learning curve")
        started = time.perf_counter()
        curve = learning_curve(params, valid, sequences(splits["test"]), models[ORACLE], config, progress)
        run.timings["learning_curve"] = round(time.perf_counter() - started, 3)
    # @cpt-end:cpt-shopseq-flow-benchmark-run-benchmark:p1:inst-learning-curve
    # @cpt-begin:cpt-shopseq-state-benchmark-run:p1:inst-evaluated
    run.advance(RunStage.EVALUATED)
    # @cpt-end:cpt-shopseq-state-benchmark-run:p1:inst-evaluated
    metrics = assemble_metrics(config, splits, models, evaluation, curve)
    files: list[Path] = []
    # @cpt-begin:cpt-shopseq-flow-benchmark-run-benchmark:p1:inst-write-report
    if out_dir is not None:
        out = Path(out_dir)
        files += save_models(models, out / "models", evaluation["segment_recovery"])
        files += write_report(metrics, runtime_info(run.timings), out, progress)
        # @cpt-begin:cpt-shopseq-state-benchmark-run:p1:inst-reported
        run.advance(RunStage.REPORTED)
        # @cpt-end:cpt-shopseq-state-benchmark-run:p1:inst-reported
    return BenchmarkResult(config, metrics, runtime_info(run.timings), models, splits, params, run.stage, files)
    # @cpt-end:cpt-shopseq-flow-benchmark-run-benchmark:p1:inst-write-report
