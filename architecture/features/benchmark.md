---
description: FEATURE spec for the shopseq benchmark, covering prediction scoring, session-level paired bootstrap, the Bayes-optimal ceiling, diagnostics, learning curve, report writing and the command-line entry points.
version: 1.0
---

# Feature: Benchmark and Evaluation

- [x] `p1` - **ID**: `cpt-shopseq-featstatus-benchmark`

<!-- toc -->

- [1. Feature Context](#1-feature-context)
  - [1.1 Overview](#11-overview)
  - [1.2 Purpose](#12-purpose)
  - [1.3 Actors](#13-actors)
  - [1.4 References](#14-references)
- [2. Actor Flows (CDSL)](#2-actor-flows-cdsl)
  - [Run the Full Benchmark](#run-the-full-benchmark)
  - [Train and Evaluate on a Saved Dataset](#train-and-evaluate-on-a-saved-dataset)
  - [Replay Test Sessions](#replay-test-sessions)
- [3. Processes / Business Logic (CDSL)](#3-processes--business-logic-cdsl)
  - [Score Predictions](#score-predictions)
  - [Paired Session-Level Bootstrap](#paired-session-level-bootstrap)
  - [Diagnostics](#diagnostics)
  - [Learning Curve](#learning-curve)
  - [Write the Report](#write-the-report)
- [4. States (CDSL)](#4-states-cdsl)
  - [Benchmark Run](#benchmark-run)
- [5. Definitions of Done](#5-definitions-of-done)
  - [Prediction Scoring](#prediction-scoring)
  - [Statistics](#statistics)
  - [Diagnostic Reports](#diagnostic-reports)
  - [Pipeline and Report](#pipeline-and-report)
  - [Command-Line Interface](#command-line-interface)
- [6. Acceptance Criteria](#6-acceptance-criteria)

<!-- /toc -->

## 1. Feature Context

- [x] `p1` - `cpt-shopseq-feature-benchmark`

### 1.1 Overview

The benchmark turns "the model predicts something" into numbers a reviewer can check. Every prediction on a held-out test session is scored as correct or incorrect against the event that actually followed; every metric carries a 95% session-level bootstrap confidence interval; models are compared pairwise on the same sessions; and the Bayes-optimal oracle gives the best accuracy any model could reach, so each model's result is placed between the baselines and that ceiling.

### 1.2 Purpose

Delivers the evaluation protocol of `cpt-shopseq-adr-evaluation-protocol` and the one-command reproduction a reviewer needs.

**Requirements**: `cpt-shopseq-fr-accuracy-metrics`, `cpt-shopseq-fr-confidence-intervals`, `cpt-shopseq-fr-bayes-ceiling`, `cpt-shopseq-fr-diagnostics`, `cpt-shopseq-fr-benchmark-report`, `cpt-shopseq-fr-cli`, `cpt-shopseq-nfr-reproducibility`, `cpt-shopseq-nfr-runtime`

**Principles**: `cpt-shopseq-principle-labels-evaluation-only`, `cpt-shopseq-principle-seeded-determinism`

### 1.3 Actors

| Actor | Role in Feature |
|-------|-----------------|
| `cpt-shopseq-actor-reviewer` | Runs the benchmark and the demo, reads the report. |
| `cpt-shopseq-actor-data-scientist` | Trains and evaluates models on a saved dataset. |
| `cpt-shopseq-actor-ci-runner` | Runs the quick benchmark and the tests on every change. |

### 1.4 References

- **PRD**: [PRD.md](../PRD.md)
- **Design**: [DESIGN.md](../DESIGN.md)
- **Dependencies**: `cpt-shopseq-feature-generator`, `cpt-shopseq-feature-models`

## 2. Actor Flows (CDSL)

User-facing interactions that start with an actor (human or external system) and describe the end-to-end flow of a use case. Each flow has a triggering actor and shows how the system responds to actor actions.

**Use cases**: `cpt-shopseq-usecase-run-benchmark`

### Run the Full Benchmark

- [x] `p1` - **ID**: `cpt-shopseq-flow-benchmark-run-benchmark`

**Actor**: `cpt-shopseq-actor-reviewer`

**Success Scenarios**:
- `metrics.json`, `run_info.json`, the figures and `REPORT.md` are written and a summary table is printed.

**Error Scenarios**:
- Invalid configuration (for example a non-positive split size): rejected before any work starts.

**Steps**:
1. [x] - `p1` - Reviewer runs `shopseq benchmark`, optionally with `--quick`, `--seed` and `--out` - `inst-run-command`
2. [x] - `p1` - Simulate the train, validation and test splits from the default parameters with independent seeds - `inst-make-data`
3. [x] - `p1` - Fit the baselines and the n-gram reference, fit and select the mixture on the validation split, and build the oracle from the true parameters - `inst-train-models`
4. [x] - `p1` - Algorithm: score every model on every test prediction using `cpt-shopseq-algo-benchmark-score-predictions` - `inst-score-test`
5. [x] - `p1` - Algorithm: compute confidence intervals, paired differences, the ceiling and gap closure using `cpt-shopseq-algo-benchmark-bootstrap` - `inst-compute-statistics`
6. [x] - `p1` - Algorithm: compute the diagnostics using `cpt-shopseq-algo-benchmark-diagnostics` - `inst-diagnostics`
7. [x] - `p1` - **IF** the learning curve is enabled, compute it using `cpt-shopseq-algo-benchmark-learning-curve` - `inst-learning-curve`
8. [x] - `p1` - Algorithm: write the results using `cpt-shopseq-algo-benchmark-write-report`, then **RETURN** the summary table - `inst-write-report`

### Train and Evaluate on a Saved Dataset

- [x] `p2` - **ID**: `cpt-shopseq-flow-benchmark-train-evaluate`

**Actor**: `cpt-shopseq-actor-data-scientist`

**Success Scenarios**:
- Model files are written by `train`; metrics, figures and report are written by `evaluate`.

**Error Scenarios**:
- Missing dataset or model files: the command stops with the missing path.

**Steps**:
1. [x] - `p1` - Data scientist runs `shopseq train --data <dir> --out <dir>` - `inst-run-train`
2. [x] - `p1` - Read the splits, fit and select every model on the train and validation splits, and save each model's parameters as JSON - `inst-save-models`
3. [x] - `p1` - Data scientist runs `shopseq evaluate --data <dir> --models <dir> --out <dir>` - `inst-run-evaluate`
4. [x] - `p1` - Load the models, the test split and the true parameters; score, bootstrap and diagnose without the learning curve; write the results and **RETURN** the summary table - `inst-write-results`

### Replay Test Sessions

- [x] `p2` - **ID**: `cpt-shopseq-flow-benchmark-demo`

**Actor**: `cpt-shopseq-actor-reviewer`

**Success Scenarios**:
- One test session per segment is replayed event by event with predictions, the actual event and a hit or miss mark.

**Error Scenarios**:
- Saved models or test split not found: a small default dataset and models are created first.

**Steps**:
1. [x] - `p1` - Reviewer runs `shopseq demo`; load the saved models and test split, creating defaults when they are missing - `inst-load-assets`
2. [x] - `p1` - **FOR EACH** segment, take the first test session of that segment and, after every event, print the Markov top-1 event, the mixture's top-3 events, the actual next event, hit or miss, and the mixture's type belief - `inst-replay`
3. [x] - `p1` - **RETURN** the walkthrough with the hit counts per model - `inst-return-demo`

## 3. Processes / Business Logic (CDSL)

Internal system functions and procedures that do not interact with actors directly. Examples: database layer operations, authorization logic, middleware, validation routines, library functions, background jobs. These are reusable building blocks called by Actor Flows or other processes.

### Score Predictions

- [x] `p1` - **ID**: `cpt-shopseq-algo-benchmark-score-predictions`

**Input**: A fitted model, the oracle, test event sequences

**Output**: Per-session sums of hits, log-loss and expected accuracy, and the number of scored positions per session

**Steps**:
1. [x] - `p1` - Predict next-event probabilities after every prefix of every test session that does not end with `leave` - `inst-predict-positions`
2. [x] - `p1` - **FOR EACH** position: top-1 hit (ties broken by catalog order), top-3 hit, log-loss with the probability floored at 1e-12, and expected top-1 and top-3 accuracy as the oracle's probability of the events the model ranked first and in its top three - `inst-score-position`
3. [x] - `p1` - Sum every statistic and count the positions per session - `inst-sum-per-session`

### Paired Session-Level Bootstrap

- [x] `p1` - **ID**: `cpt-shopseq-algo-benchmark-bootstrap`

**Input**: Per-session sums for all models, number of replicates B (2000 by default), seeded random generator

**Output**: Point estimate and 95% interval for every metric, paired difference, ceiling and gap closure

**Steps**:
1. [x] - `p1` - Draw B multinomial weight vectors over test sessions, which resample whole sessions with replacement; draw them in chunks to bound memory - `inst-draw-weights`
2. [x] - `p1` - **FOR EACH** replicate, compute every model's metrics as weighted statistic sums divided by weighted position counts - `inst-resample-metrics`
3. [x] - `p1` - **FOR EACH** replicate, compute paired differences between models on the same weights and the gap closure `(model - Markov) / (oracle - Markov)` - `inst-paired-stats`
4. [x] - `p1` - **RETURN** full-sample point estimates with the 2.5th and 97.5th percentiles of the replicates as 95% intervals - `inst-percentiles`

### Diagnostics

- [x] `p1` - **ID**: `cpt-shopseq-algo-benchmark-diagnostics`

**Input**: Scored positions, test sessions with their hidden segments, fitted mixture, true parameters

**Output**: Accuracy by position, by segment and by horizon; segment recovery; worked examples

**Steps**:
1. [x] - `p1` - By position 1 to 12: top-1 accuracy with Wilson 95% intervals (one prediction per session per position) the ceiling at that position, and the proposed model's paired top-1 lead over the Markov baseline, both with normal-approximation 95% intervals - `inst-by-position`
2. [x] - `p1` - By true segment (labels read only here): top-1 and top-3 accuracy with bootstrap intervals over the segment's sessions, without a ceiling, because a slice chosen by the hidden label is not bounded by the overall ceiling - `inst-by-segment`
3. [x] - `p1` - By horizon 1 to 3: score `forecast` against the event that many steps ahead, with `leave` repeated after the session ends - `inst-horizons`
4. [x] - `p1` - Segment recovery: match learned types to true segments by best agreement, then report the confusion matrix, prior and transition errors, and how often the most probable type after t events is the true segment - `inst-segment-recovery`
5. [x] - `p1` - Worked examples: for the first test session of each segment with 6 to 9 events, record at every position the actual next event, the Markov baseline's top-1 event and the mixture's top-3 events with their probabilities, so the report can show hits and misses on real sessions - `inst-worked-examples`

### Learning Curve

- [x] `p2` - **ID**: `cpt-shopseq-algo-benchmark-learning-curve`

**Input**: Training sizes, repeats, validation and test splits, seeded random generator

**Output**: Test top-1 accuracy, expected top-1 accuracy and log-loss per model, size and repeat, with mean, minimum and maximum per size

**Steps**:
1. [x] - `p1` - **FOR EACH** training size and repeat, simulate a fresh training set with its own seed - `inst-draw-train`
2. [x] - `p1` - Fit the Markov baseline, the n-gram reference and the mixture with selection on the validation split, and score them on the test split - `inst-fit-and-score`
3. [x] - `p1` - Aggregate the mean, minimum and maximum over repeats for every size and model - `inst-aggregate`

### Write the Report

- [x] `p1` - **ID**: `cpt-shopseq-algo-benchmark-write-report`

**Input**: Benchmark result, output directory

**Output**: `metrics.json`, `run_info.json`, figures, `REPORT.md`

**Steps**:
1. [x] - `p1` - Write `metrics.json` with values rounded to six decimals and sorted keys, and timings and library versions to `run_info.json` - `inst-write-metrics`
2. [x] - `p1` - Draw the figures: accuracy by position, accuracy by horizon, segment identification by position, learning curve - `inst-draw-figures`
3. [x] - `p1` - Render `REPORT.md` from the metrics: settings, worked examples, headline table, paired comparisons, ceiling and gap closure, diagnostics, model selection and learning curve - `inst-render-report`

## 4. States (CDSL)

Optional: Include when entities have explicit lifecycle states.

### Benchmark Run

- [x] `p2` - **ID**: `cpt-shopseq-state-benchmark-run`

**States**: CONFIGURED, DATA_READY, MODELS_READY, EVALUATED, REPORTED

**Initial State**: CONFIGURED

**Transitions**:
1. [x] - `p1` - **FROM** CONFIGURED **TO** DATA_READY **WHEN** all splits are simulated or read - `inst-data-ready`
2. [x] - `p1` - **FROM** DATA_READY **TO** MODELS_READY **WHEN** every model is fitted or loaded - `inst-models-ready`
3. [x] - `p1` - **FROM** MODELS_READY **TO** EVALUATED **WHEN** scoring, statistics and diagnostics are complete - `inst-evaluated`
4. [x] - `p1` - **FROM** EVALUATED **TO** REPORTED **WHEN** all output files are written - `inst-reported`

## 5. Definitions of Done

Specific implementation tasks derived from flows/algorithms above.

### Prediction Scoring

- [x] `p1` - **ID**: `cpt-shopseq-dod-benchmark-scoring`

The system **MUST** score every test prediction of every model as top-1 and top-3 hits, log-loss and expected accuracy, aggregated per session.

**Implements**:
- `cpt-shopseq-algo-benchmark-score-predictions`

**Constraints**: `cpt-shopseq-constraint-offline-in-memory`

**Touches**:
- Module: `shopseq.evaluation`

### Statistics

- [x] `p1` - **ID**: `cpt-shopseq-dod-benchmark-statistics`

The system **MUST** report 95% session-level bootstrap intervals for every metric, paired intervals for model differences, the Bayes-optimal ceiling and gap closure.

**Implements**:
- `cpt-shopseq-algo-benchmark-bootstrap`

**Constraints**: `cpt-shopseq-constraint-offline-in-memory`

**Touches**:
- Module: `shopseq.evaluation`

### Diagnostic Reports

- [x] `p2` - **ID**: `cpt-shopseq-dod-benchmark-diagnostics`

The system **MUST** report accuracy by position, by segment and by horizon, and the recovery of the hidden segments by the mixture.

**Implements**:
- `cpt-shopseq-algo-benchmark-diagnostics`

**Constraints**: `cpt-shopseq-constraint-offline-in-memory`

**Touches**:
- Module: `shopseq.evaluation`

### Pipeline and Report

- [x] `p1` - **ID**: `cpt-shopseq-dod-benchmark-pipeline-report`

The system **MUST** run the whole benchmark from one call, track the run's stage, compute the learning curve, and write byte-reproducible metrics, figures and a Markdown report.

**Implements**:
- `cpt-shopseq-flow-benchmark-run-benchmark`
- `cpt-shopseq-state-benchmark-run`
- `cpt-shopseq-algo-benchmark-learning-curve`
- `cpt-shopseq-algo-benchmark-write-report`

**Constraints**: `cpt-shopseq-constraint-offline-in-memory`

**Touches**:
- Module: `shopseq.benchmark`, `shopseq.report`

### Command-Line Interface

- [x] `p1` - **ID**: `cpt-shopseq-dod-benchmark-cli`

The system **MUST** provide the `generate`, `train`, `evaluate`, `benchmark`, `predict` and `demo` commands, runnable as `shopseq` and `python -m shopseq`.

**Implements**:
- `cpt-shopseq-flow-benchmark-train-evaluate`
- `cpt-shopseq-flow-benchmark-demo`

**Constraints**: `cpt-shopseq-constraint-offline-in-memory`

**Touches**:
- Module: `shopseq.cli`

## 6. Acceptance Criteria

- [x] Two runs of `shopseq benchmark` with the same settings write byte-identical `metrics.json` files.
- [x] Every reported accuracy and log-loss has a 95% interval, and every model comparison has a paired interval.
- [x] No model's expected top-1 accuracy exceeds the oracle's on the test sessions.
- [x] The full benchmark finishes in under 5 minutes on a laptop CPU; `--quick` finishes in under 30 seconds.
- [x] Bootstrap intervals for a simulated proportion contain the true value in about 95% of repetitions.
