---
description: Decomposition of the shopseq design into three features (session generator, next-event models, benchmark and evaluation) with coverage of every PRD requirement and DESIGN element.
version: 1.0
---

# Decomposition: Shop Session Next-Event Predictor

<!-- toc -->

- [1. Overview](#1-overview)
- [2. Entries](#2-entries)
  - [2.1 Session Generator - HIGH](#21-session-generator---high)
  - [2.2 Next-Event Models - HIGH](#22-next-event-models---high)
  - [2.3 Benchmark and Evaluation - HIGH](#23-benchmark-and-evaluation---high)
- [3. Feature Dependencies](#3-feature-dependencies)

<!-- /toc -->

## 1. Overview

The DESIGN is decomposed along the data flow of the pipeline into three features, each owning a disjoint set of components:

1. **Session generator** (foundation): the event catalog, the segment-driven simulator and the dataset files. Everything else consumes its sessions and ground truth.
2. **Next-event models**: the shared predictor interface, the two required baselines and the n-gram reference, the proposed latent-segment Markov mixture, and the Bayes-optimal oracle.
3. **Benchmark and evaluation**: scoring, the paired session bootstrap, the ceiling, diagnostics, the learning curve, the report, and the command-line interface that exposes all features.

Shared design elements are assigned to the feature that enforces them, with documented sharing where a principle constrains more than one feature: `cpt-shopseq-principle-seeded-determinism` is enforced by the generator (sampling) and by the benchmark (seed spawning and resampling); `cpt-shopseq-principle-labels-evaluation-only` is enforced by the models (training takes sequences only) and by the benchmark (only the evaluator reads labels). The command-line component lives in the benchmark feature even though its `generate` and `predict` commands start flows specified in the other two features; this keeps one owner for argument parsing and console output.

## 2. Entries

**Overall implementation status:**

- [x] `p1` - **ID**: `cpt-shopseq-status-overall`

### 2.1 [Session Generator](features/generator.md) - HIGH

- [x] `p1` - **ID**: `cpt-shopseq-feature-generator`

- **Purpose**: Define the shop-session event vocabulary and produce reproducible synthetic sessions from hidden shopper segments, persisted as inspectable files together with the ground truth needed for the ceiling.

- **Depends On**: None

- **Scope**:
  - Seven-event catalog with descriptions, encoding and decoding.
  - Ground-truth parameters for the default browser, comparer and buyer segments, and their validation.
  - Seeded simulation of sessions with segment-independent timestamps.
  - Writing and reading the train, validation and test split files and the parameter file.

- **Out of scope**:
  - Any prediction or scoring.
  - Command-line parsing (owned by the benchmark feature).

- **Requirements Covered**:

  - [x] `p1` - `cpt-shopseq-fr-event-catalog`
  - [x] `p1` - `cpt-shopseq-fr-session-generator`
  - [x] `p2` - `cpt-shopseq-fr-dataset-export`
  - [x] `p2` - `cpt-shopseq-nfr-lightweight`

- **Design Principles Covered**:

  - [x] `p2` - `cpt-shopseq-principle-seeded-determinism`

- **Design Constraints Covered**:

  - [x] `p2` - `cpt-shopseq-constraint-fixed-catalog`

- **Domain Model Entities**:
  - Event
  - SegmentProfile
  - GeneratorParams
  - Session

- **Design Components**:

  - [x] `p2` - `cpt-shopseq-component-event-catalog`
  - [x] `p2` - `cpt-shopseq-component-session-generator`
  - [x] `p2` - `cpt-shopseq-component-dataset-io`

- **API**:
  - `shopseq generate`
  - `generate_sessions`, `make_splits`, `write_dataset`, `read_dataset`

- **Sequences**:

  - `cpt-shopseq-seq-generate-data`

- **Data**:
  - Session split files and `params.json` (no database).

### 2.2 [Next-Event Models](features/models.md) - HIGH

- [x] `p1` - **ID**: `cpt-shopseq-feature-models`

- **Purpose**: Turn any session prefix into next-event probabilities through one interface, with the proposed latent-segment Markov mixture, the required baselines, a stronger reference, and the Bayes-optimal oracle that defines the ceiling.

- **Depends On**: `cpt-shopseq-feature-generator`

- **Scope**:
  - `NextEventModel` interface and model lifecycle.
  - Most-frequent and first-order Markov baselines; back-off n-gram reference with context length chosen on validation sessions.
  - Latent-segment Markov mixture fitted by expectation-maximisation, with the number of types chosen on validation sessions.
  - Oracle built from the true parameters; shopper-type posteriors; multi-step forecasts and most likely continuations.
  - Saving and loading model parameters.

- **Out of scope**:
  - Scoring, intervals and reports (benchmark feature).
  - Neural sequence models.

- **Requirements Covered**:

  - [x] `p1` - `cpt-shopseq-fr-next-event-prediction`
  - [x] `p1` - `cpt-shopseq-fr-model-training`
  - [x] `p2` - `cpt-shopseq-fr-segment-inference`
  - [x] `p2` - `cpt-shopseq-fr-multi-step-forecast`
  - [x] `p1` - `cpt-shopseq-fr-baselines`
  - [x] `p1` - `cpt-shopseq-nfr-no-leakage`

- **Design Principles Covered**:

  - [x] `p2` - `cpt-shopseq-principle-single-model-interface`
  - [x] `p2` - `cpt-shopseq-principle-probabilities-first`
  - [x] `p2` - `cpt-shopseq-principle-labels-evaluation-only`

- **Design Constraints Covered**:

  - [x] `p2` - `cpt-shopseq-constraint-numpy-only`

- **Domain Model Entities**:
  - NextEventModel

- **Design Components**:

  - [x] `p2` - `cpt-shopseq-component-baselines`
  - [x] `p1` - `cpt-shopseq-component-segment-mixture`
  - [x] `p1` - `cpt-shopseq-component-oracle`

- **API**:
  - `shopseq predict`
  - `NextEventModel.fit`, `predict_proba`, `predict_batch`, `forecast`, `top_continuations`, `segment_posterior`

- **Sequences**:

  - `cpt-shopseq-seq-predict-next`

- **Data**:
  - Model parameter files written by the benchmark runner (no database).

### 2.3 [Benchmark and Evaluation](features/benchmark.md) - HIGH

- [x] `p1` - **ID**: `cpt-shopseq-feature-benchmark`

- **Purpose**: Prove that the model predicts: score every test prediction as correct or incorrect, compare models with paired session-level bootstrap intervals, anchor results to the Bayes-optimal ceiling, explain them with diagnostics and a learning curve, and expose everything through one command.

- **Depends On**: `cpt-shopseq-feature-generator`, `cpt-shopseq-feature-models`

- **Scope**:
  - Scoring of top-1 and top-3 hits, log-loss and probability mass per test position.
  - Paired session-level bootstrap, ceiling, gap closure and model differences.
  - Accuracy by position and by segment, multi-step horizons, segment recovery, model-selection evidence, learning curve.
  - `metrics.json`, `run_info.json`, `REPORT.md` and figures.
  - Command-line interface (`generate`, `train`, `evaluate`, `benchmark`, `predict`, `demo`) and the step-by-step demonstration.

- **Out of scope**:
  - Evaluation on real clickstream data.
  - Online serving.

- **Requirements Covered**:

  - [x] `p1` - `cpt-shopseq-fr-accuracy-metrics`
  - [x] `p1` - `cpt-shopseq-fr-confidence-intervals`
  - [x] `p1` - `cpt-shopseq-fr-bayes-ceiling`
  - [x] `p2` - `cpt-shopseq-fr-diagnostics`
  - [x] `p1` - `cpt-shopseq-fr-benchmark-report`
  - [x] `p1` - `cpt-shopseq-fr-cli`
  - [x] `p1` - `cpt-shopseq-nfr-reproducibility`
  - [x] `p2` - `cpt-shopseq-nfr-runtime`

- **Design Principles Covered**:

  - [x] `p2` - `cpt-shopseq-principle-labels-evaluation-only`
  - [x] `p2` - `cpt-shopseq-principle-seeded-determinism`

- **Design Constraints Covered**:

  - [x] `p2` - `cpt-shopseq-constraint-offline-in-memory`

- **Domain Model Entities**:
  - SessionScores
  - BenchmarkResult

- **Design Components**:

  - [x] `p1` - `cpt-shopseq-component-evaluator`
  - [x] `p1` - `cpt-shopseq-component-benchmark-runner`
  - [x] `p2` - `cpt-shopseq-component-report-writer`
  - [x] `p2` - `cpt-shopseq-component-cli`

- **API**:
  - `shopseq train`, `shopseq evaluate`, `shopseq benchmark`, `shopseq demo`
  - `run_benchmark`, `score_predictions`, `paired_bootstrap`, `write_report`

- **Sequences**:

  - `cpt-shopseq-seq-run-benchmark`

- **Data**:
  - `metrics.json`, `run_info.json`, `REPORT.md`, figures (no database).

---

## 3. Feature Dependencies

```text
cpt-shopseq-feature-generator
    ↓
    ├─→ cpt-shopseq-feature-models
    │       ↓
    └───────┴─→ cpt-shopseq-feature-benchmark
```

**Dependency Rationale**:

- `cpt-shopseq-feature-models` requires `cpt-shopseq-feature-generator`: models consume event-code sequences defined by the catalog, and the oracle consumes the ground-truth parameters.
- `cpt-shopseq-feature-benchmark` requires `cpt-shopseq-feature-generator`: it generates the splits and reads hidden segment labels for diagnostics.
- `cpt-shopseq-feature-benchmark` requires `cpt-shopseq-feature-models`: it trains, selects, scores and compares the models.
- The generator feature has no dependencies and can be built and tested on its own.
