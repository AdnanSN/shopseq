"""Command-line interface: ``shopseq <command>`` or ``python -m shopseq <command>``."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .benchmark import (
    MODEL_ORDER,
    BenchmarkConfig,
    BenchmarkRun,
    RunStage,
    assemble_metrics,
    evaluate_models,
    load_alignment,
    load_models,
    run_benchmark,
    runtime_info,
    save_models,
    train_models,
)
from .data import read_dataset, sequences, write_dataset
from .evaluation import ranked
from .events import EVENT_NAMES, LEAVE, parse_event_list
from .generator import default_params, make_splits, summarize, validate_params
from .models import OracleModel
from .report import summary_lines, write_report

DEFAULT_SEED = 2026
DEFAULT_RESULTS = Path("results")
DEFAULT_MODELS = DEFAULT_RESULTS / "models"


def _names(codes: Sequence[int], separator: str = " > ") -> str:
    return separator.join(EVENT_NAMES[int(code)] for code in codes)


def _bar(probability: float, width: int = 30) -> str:
    return "#" * int(round(probability * width))


def _load_or_train(folder: Path, names: Sequence[str]) -> dict[str, Any]:
    """Load saved models; if any is missing, train the default models first and save them."""
    if all((folder / f"{name}.json").exists() for name in names):
        return load_models(folder, names)
    print(f"No saved models in {folder}; training the default models on the default data first "
          "(takes under a minute) ...")
    params = default_params()
    splits = make_splits(params, {"train": 20_000, "valid": 5_000}, DEFAULT_SEED)
    models = train_models(sequences(splits["train"]), sequences(splits["valid"]), params,
                          BenchmarkConfig(seed=DEFAULT_SEED), progress=print)
    save_models(models, folder)
    print(f"Saved the models to {folder}\n")
    return {name: models[name] for name in names}


def _type_labels(mixture: Any, folder: Path) -> list[str]:
    alignment = load_alignment(folder)
    profiles = mixture.type_profiles()
    labels = []
    for k, profile in enumerate(profiles):
        name = f"type {k + 1}"
        if alignment is not None and len(alignment) == len(profiles):
            name += f" (~{alignment[k]})"
        labels.append(
            f"{name:<20} {100 * profile['share']:4.0f}% of visitors, {profile['expected_length']:4.1f} events, "
            f"checks out in {100 * profile['conversion']:4.1f}% of sessions"
        )
    return labels


# @cpt-flow:cpt-shopseq-flow-generator-generate-dataset:p1
def cmd_generate(args: argparse.Namespace) -> int:
    # @cpt-begin:cpt-shopseq-flow-generator-generate-dataset:p1:inst-run-generate
    sizes = {"train": args.n_train, "valid": args.n_valid, "test": args.n_test}
    for split, size in sizes.items():
        if size < 1:
            raise ValueError(f"--n-{split} must be at least 1, got {size}")
    params = default_params()
    # @cpt-end:cpt-shopseq-flow-generator-generate-dataset:p1:inst-run-generate
    # @cpt-begin:cpt-shopseq-flow-generator-generate-dataset:p1:inst-validate-params
    validate_params(params)
    # @cpt-end:cpt-shopseq-flow-generator-generate-dataset:p1:inst-validate-params
    splits = make_splits(params, sizes, args.seed)
    # @cpt-begin:cpt-shopseq-flow-generator-generate-dataset:p1:inst-write-files
    paths = write_dataset(args.out, splits, params, args.seed)
    # @cpt-end:cpt-shopseq-flow-generator-generate-dataset:p1:inst-write-files
    # @cpt-begin:cpt-shopseq-flow-generator-generate-dataset:p1:inst-return-summary
    print(f"Simulated sessions with seed {args.seed}:")
    for split, sessions in splits.items():
        info = summarize(sessions)
        print(f"  {split:<5} {info['sessions']:>7,} sessions, {info['events']:>8,} events, "
              f"mean length {info['mean_length']:.2f}, checkout in {100 * info['conversion']:.1f}% of sessions")
    for path in paths:
        print(f"  wrote {path}")
    return 0
    # @cpt-end:cpt-shopseq-flow-generator-generate-dataset:p1:inst-return-summary


# @cpt-flow:cpt-shopseq-flow-benchmark-train-evaluate:p1
def cmd_train(args: argparse.Namespace) -> int:
    # @cpt-begin:cpt-shopseq-flow-benchmark-train-evaluate:p1:inst-run-train
    dataset = read_dataset(args.data)
    train = dataset.require("train", args.data)
    valid = dataset.require("valid", args.data)
    seed = args.seed if args.seed is not None else (dataset.seed if dataset.seed is not None else DEFAULT_SEED)
    config = BenchmarkConfig(seed=seed, restarts=args.restarts)
    # @cpt-end:cpt-shopseq-flow-benchmark-train-evaluate:p1:inst-run-train
    # @cpt-begin:cpt-shopseq-flow-benchmark-train-evaluate:p1:inst-save-models
    print(f"Training on {len(train):,} sessions (model selection on {len(valid):,} validation sessions)")
    models = train_models(sequences(train), sequences(valid), dataset.params, config, progress=print)
    for path in save_models(models, args.out):
        print(f"  wrote {path}")
    return 0
    # @cpt-end:cpt-shopseq-flow-benchmark-train-evaluate:p1:inst-save-models


def cmd_evaluate(args: argparse.Namespace) -> int:
    # @cpt-begin:cpt-shopseq-flow-benchmark-train-evaluate:p1:inst-run-evaluate
    dataset = read_dataset(args.data)
    test = dataset.require("test", args.data)
    models = load_models(args.models)
    models["oracle"] = OracleModel(dataset.params)  # always the truth of this dataset
    seed = args.seed if args.seed is not None else (dataset.seed if dataset.seed is not None else DEFAULT_SEED)
    sizes = {f"n_{split}": len(dataset.splits[split]) for split in ("train", "valid") if split in dataset.splits}
    config = BenchmarkConfig(seed=seed, n_test=len(test), bootstrap=args.bootstrap, learning_curve=False, **sizes)
    run = BenchmarkRun(stage=RunStage.MODELS_READY)
    # @cpt-end:cpt-shopseq-flow-benchmark-train-evaluate:p1:inst-run-evaluate
    # @cpt-begin:cpt-shopseq-flow-benchmark-train-evaluate:p1:inst-write-results
    print(f"Scoring {len(test):,} test sessions with {args.bootstrap:,} bootstrap replicates")
    evaluation = evaluate_models(models, test, config, dataset.params.segment_names)
    run.advance(RunStage.EVALUATED)
    metrics = assemble_metrics(config, dataset.splits, models, evaluation, None)
    save_models({}, args.models, evaluation["segment_recovery"])
    paths = write_report(metrics, runtime_info(run.timings), args.out)
    run.advance(RunStage.REPORTED)
    print("\n".join(summary_lines(metrics)))
    for path in paths:
        print(f"  wrote {path}")
    return 0
    # @cpt-end:cpt-shopseq-flow-benchmark-train-evaluate:p1:inst-write-results


# @cpt-flow:cpt-shopseq-flow-benchmark-run-benchmark:p1
def cmd_benchmark(args: argparse.Namespace) -> int:
    # @cpt-begin:cpt-shopseq-flow-benchmark-run-benchmark:p1:inst-run-command
    config = BenchmarkConfig.quick(args.seed) if args.quick else BenchmarkConfig(seed=args.seed)
    if args.no_learning_curve:
        config = replace(config, learning_curve=False)
    if args.bootstrap is not None:
        config = replace(config, bootstrap=args.bootstrap)
    started = time.perf_counter()
    result = run_benchmark(config, args.out, progress=print)
    # @cpt-end:cpt-shopseq-flow-benchmark-run-benchmark:p1:inst-run-command
    print("")
    print("\n".join(summary_lines(result.metrics)))
    print(f"\nFinished in {time.perf_counter() - started:.0f} s. Report: {Path(args.out) / 'REPORT.md'}")
    return 0


# @cpt-flow:cpt-shopseq-flow-models-predict-prefix:p1
def cmd_predict(args: argparse.Namespace) -> int:
    # @cpt-begin:cpt-shopseq-flow-models-predict-prefix:p1:inst-request-prediction
    folder = Path(args.models)
    # @cpt-end:cpt-shopseq-flow-models-predict-prefix:p1:inst-request-prediction
    # @cpt-begin:cpt-shopseq-flow-models-predict-prefix:p1:inst-validate-prefix
    prefix = parse_event_list(args.events)
    # @cpt-end:cpt-shopseq-flow-models-predict-prefix:p1:inst-validate-prefix
    # @cpt-begin:cpt-shopseq-flow-models-predict-prefix:p1:inst-load-models
    models = _load_or_train(folder, ("markov", "mixture"))
    mixture, markov = models["mixture"], models["markov"]
    # @cpt-end:cpt-shopseq-flow-models-predict-prefix:p1:inst-load-models
    # @cpt-begin:cpt-shopseq-flow-models-predict-prefix:p1:inst-predict-next
    probabilities = mixture.predict_proba(prefix)
    top3 = ranked(probabilities[None, :], 3)[0]
    markov_top3 = ranked(markov.predict_proba(prefix)[None, :], 3)[0]
    # @cpt-end:cpt-shopseq-flow-models-predict-prefix:p1:inst-predict-next
    # @cpt-begin:cpt-shopseq-flow-models-predict-prefix:p1:inst-predict-extras
    belief = mixture.segment_posterior(prefix)
    labels = _type_labels(mixture, folder)
    ahead = {h: mixture.forecast(prefix, h) for h in (2, 3)}
    continuations = mixture.top_continuations(prefix, length=3, k=args.k)
    # @cpt-end:cpt-shopseq-flow-models-predict-prefix:p1:inst-predict-extras
    # @cpt-begin:cpt-shopseq-flow-models-predict-prefix:p1:inst-return-prediction
    print(f"Prefix: {_names(prefix)}")
    print(f"Model:  {mixture.describe()}, trained on {mixture.training_sessions:,} sessions")
    if prefix[-1] == LEAVE:
        print("The session has ended: the next event is 'leave' with certainty.")
        return 0
    print("\nNext event       probability")
    for code in ranked(probabilities[None, :], len(EVENT_NAMES))[0]:
        print(f"  {EVENT_NAMES[code]:<14} {probabilities[code]:6.3f}  {_bar(probabilities[code])}")
    print(f"Top-3: {_names(top3, ', ')}   (first-order Markov: {_names(markov_top3, ', ')})")
    print("\nShopper-type belief")
    for label, weight in zip(labels, belief):
        print(f"  {label}   belief {weight:5.3f}")
    for h, distribution in ahead.items():
        best = ranked(distribution[None, :], 3)[0]
        print(f"\n{h} steps ahead: " + ", ".join(f"{EVENT_NAMES[c]} {distribution[c]:.3f}" for c in best), end="")
    print("\n\nMost likely continuations (up to 3 events)")
    for path, probability in continuations:
        print(f"  {_names(path):<40} {probability:6.3f}")
    return 0
    # @cpt-end:cpt-shopseq-flow-models-predict-prefix:p1:inst-return-prediction


# @cpt-flow:cpt-shopseq-flow-benchmark-demo:p1
def cmd_demo(args: argparse.Namespace) -> int:
    # @cpt-begin:cpt-shopseq-flow-benchmark-demo:p1:inst-load-assets
    folder = Path(args.models)
    models = _load_or_train(folder, ("markov", "mixture"))
    markov, mixture = models["markov"], models["mixture"]
    if args.data:
        test = read_dataset(args.data).require("test", args.data)
        source = f"test split in {args.data}"
    else:
        test = make_splits(default_params(), {"test": 20_000}, args.seed)["test"]
        source = f"default benchmark test split (seed {args.seed})"
    alignment = load_alignment(folder)
    type_names = alignment if alignment and len(alignment) == mixture.n_types else [f"type {k + 1}" for k in range(mixture.n_types)]
    # @cpt-end:cpt-shopseq-flow-benchmark-demo:p1:inst-load-assets
    # @cpt-begin:cpt-shopseq-flow-benchmark-demo:p1:inst-replay
    print(f"Replaying sessions from the {source}. The hidden segment is shown for reference only.\n")
    totals = {"predictions": 0, "markov_top1": 0, "mixture_top1": 0, "mixture_top3": 0}
    segments = [segment.name for segment in default_params().segments]
    for segment in segments:
        session = next((s for s in test if s.segment == segment and args.min_length <= s.length <= args.max_length),
                       None)
        if session is None:
            continue
        events = np.asarray(session.events)
        print(f"Session {session.session_id}  (hidden segment: {segment}, {session.length} events)")
        print(f"  {'t':>2}  {'last events':<38} {'actual':<12} {'Markov top-1':<18} {'Mixture top-3':<34} "
              f"belief ({' / '.join(type_names)})")
        markov_rows = markov.predict_session(events)
        mixture_rows = mixture.predict_session(events)
        beliefs = [mixture.segment_posterior(events[:t]) for t in range(1, len(events))]
        for t in range(1, len(events)):
            actual = int(events[t])
            markov_top = int(ranked(markov_rows[t - 1][None, :], 1)[0, 0])
            mixture_top = ranked(mixture_rows[t - 1][None, :], 3)[0]
            markov_mark = "hit " if markov_top == actual else "miss"
            mixture_mark = "hit@1" if mixture_top[0] == actual else ("hit@3" if actual in mixture_top else "miss")
            shown = _names(events[max(0, t - 3):t])
            if t > 3:
                shown = "... > " + shown
            print(f"  {t:>2}  {shown:<38} {EVENT_NAMES[actual]:<12} {EVENT_NAMES[markov_top]:<12} {markov_mark:<5} "
                  f"{_names(mixture_top, ', '):<27} {mixture_mark:<6} "
                  + " / ".join(f"{w:.2f}" for w in beliefs[t - 1]))
            totals["predictions"] += 1
            totals["markov_top1"] += markov_top == actual
            totals["mixture_top1"] += mixture_top[0] == actual
            totals["mixture_top3"] += actual in mixture_top
        print("")
    # @cpt-end:cpt-shopseq-flow-benchmark-demo:p1:inst-replay
    # @cpt-begin:cpt-shopseq-flow-benchmark-demo:p1:inst-return-demo
    n = totals["predictions"]
    print(f"Over these {n} predictions: Markov top-1 {totals['markov_top1']}/{n}, mixture top-1 "
          f"{totals['mixture_top1']}/{n}, mixture top-3 {totals['mixture_top3']}/{n}.")
    print("A handful of sessions proves little: `shopseq benchmark` scores every prediction in 20,000 test sessions "
          "and reports confidence intervals.")
    return 0
    # @cpt-end:cpt-shopseq-flow-benchmark-demo:p1:inst-return-demo


# @cpt-dod:cpt-shopseq-dod-benchmark-cli:p1
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shopseq",
        description="Predict the next events of online-shop sessions, and prove it with a benchmark.",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    generate = commands.add_parser("generate", help="simulate train/valid/test sessions and write them to files")
    generate.add_argument("--out", default="data", help="output folder (default: data)")
    generate.add_argument("--n-train", type=int, default=20_000, help="training sessions (default: 20000)")
    generate.add_argument("--n-valid", type=int, default=5_000, help="validation sessions (default: 5000)")
    generate.add_argument("--n-test", type=int, default=20_000, help="test sessions (default: 20000)")
    generate.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"random seed (default: {DEFAULT_SEED})")
    generate.set_defaults(handler=cmd_generate)

    train = commands.add_parser("train", help="fit and select all models on a dataset folder")
    train.add_argument("--data", default="data", help="dataset folder written by 'generate' (default: data)")
    train.add_argument("--out", default=str(DEFAULT_MODELS), help=f"folder for the model files (default: {DEFAULT_MODELS.as_posix()})")
    train.add_argument("--seed", type=int, default=None, help="seed for EM restarts (default: the dataset's seed)")
    train.add_argument("--restarts", type=int, default=8, help="EM restarts per number of types (default: 8)")
    train.set_defaults(handler=cmd_train)

    evaluate = commands.add_parser("evaluate", help="score saved models on a test split and write a report")
    evaluate.add_argument("--data", default="data", help="dataset folder written by 'generate' (default: data)")
    evaluate.add_argument("--models", default=str(DEFAULT_MODELS), help=f"folder with the trained models (default: {DEFAULT_MODELS.as_posix()})")
    evaluate.add_argument("--out", default="results/evaluation", help="folder for the report (default: results/evaluation)")
    evaluate.add_argument("--bootstrap", type=int, default=2_000, help="bootstrap replicates (default: 2000)")
    evaluate.add_argument("--seed", type=int, default=None, help="seed for the bootstrap (default: the dataset's seed)")
    evaluate.set_defaults(handler=cmd_evaluate)

    benchmark = commands.add_parser("benchmark", help="generate, train, evaluate and report in one go")
    benchmark.add_argument("--out", default=str(DEFAULT_RESULTS), help=f"output folder (default: {DEFAULT_RESULTS.as_posix()})")
    benchmark.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"seed for data, training and bootstrap (default: {DEFAULT_SEED})")
    benchmark.add_argument("--quick", action="store_true", help="small smoke-test run (seconds); not the reported benchmark")
    benchmark.add_argument("--no-learning-curve", action="store_true", help="skip the learning curve, the slowest part")
    benchmark.add_argument("--bootstrap", type=int, default=None, help="override the number of bootstrap replicates")
    benchmark.set_defaults(handler=cmd_benchmark)

    predict = commands.add_parser("predict", help="predict what a visitor does next")
    predict.add_argument("--events", required=True, help="observed events, e.g. 'search,view,add_to_cart'")
    predict.add_argument("--models", default=str(DEFAULT_MODELS), help=f"folder with the trained models (default: {DEFAULT_MODELS.as_posix()})")
    predict.add_argument("-k", type=int, default=5, help="continuations to show (default: 5)")
    predict.set_defaults(handler=cmd_predict)

    demo = commands.add_parser("demo", help="replay test sessions with predictions, hits and misses")
    demo.add_argument("--models", default=str(DEFAULT_MODELS), help=f"folder with the trained models (default: {DEFAULT_MODELS.as_posix()})")
    demo.add_argument("--data", default=None, help="dataset folder (default: simulate the benchmark's test split)")
    demo.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"seed of the simulated test split (default: {DEFAULT_SEED})")
    demo.add_argument("--min-length", type=int, default=6, help="replay sessions with at least this many events (default: 6)")
    demo.add_argument("--max-length", type=int, default=14, help="... and at most this many events (default: 14)")
    demo.set_defaults(handler=cmd_demo)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
