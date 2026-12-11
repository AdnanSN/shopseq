---
description: Technical design of shopseq, covering the event catalog, segment-driven session generator, next-event models (baselines, latent-segment Markov mixture, Bayes-optimal oracle), and the bootstrap-based benchmark.
version: 1.0
---

# Technical Design — Shop Session Next-Event Predictor

- [x] `p3` - **ID**: `cpt-shopseq-design-next-event-predictor`

<!-- toc -->

- [1. Architecture Overview](#1-architecture-overview)
  - [1.1 Architectural Vision](#11-architectural-vision)
  - [1.2 Architecture Drivers](#12-architecture-drivers)
  - [1.3 Architecture Layers](#13-architecture-layers)
- [2. Principles & Constraints](#2-principles--constraints)
  - [2.1 Design Principles](#21-design-principles)
  - [2.2 Constraints](#22-constraints)
- [3. Technical Architecture](#3-technical-architecture)
  - [3.1 Domain Model](#31-domain-model)
  - [3.2 Component Model](#32-component-model)
  - [3.3 API Contracts](#33-api-contracts)
  - [3.4 Internal Dependencies](#34-internal-dependencies)
  - [3.5 External Dependencies](#35-external-dependencies)
  - [3.6 Interactions & Sequences](#36-interactions--sequences)
  - [3.7 Database schemas & tables](#37-database-schemas--tables)
- [4. Additional context](#4-additional-context)
- [5. Traceability](#5-traceability)

<!-- /toc -->

## 1. Architecture Overview

### 1.1 Architectural Vision

`shopseq` is a single Python package organised as a straight pipeline: an **event catalog** defines the vocabulary; a **session generator** turns ground-truth shopper-segment parameters into sessions; **dataset I/O** persists sessions as JSON Lines; **models** turn session prefixes into next-event probability vectors; an **evaluator** scores those vectors against what actually happened and attaches session-level bootstrap intervals; a **benchmark runner** wires the whole pipeline together from seeds; a **report writer** renders the results; and a **CLI** exposes every step.

Two decisions shape the design. First, every predictor (the two required baselines, the stronger n-gram reference, the proposed latent-segment Markov mixture, and the Bayes-optimal oracle) implements the same small interface and returns full probability vectors, so the evaluator treats them identically and derives top-k decisions, log-loss and ceilings itself (`cpt-shopseq-adr-latent-segment-mixture`). Second, the hidden segment labels and the true generator parameters flow along a separate path that reaches only the oracle and the evaluator, never training or model selection, which makes leakage structurally impossible (`cpt-shopseq-adr-evaluation-protocol`).

All randomness descends from one benchmark seed through NumPy `SeedSequence` spawning, so data, model initialisations and bootstrap resamples are reproducible and independent of each other. Everything runs in memory on a CPU with NumPy; Matplotlib is used only to draw report figures.

### 1.2 Architecture Drivers

Requirements that significantly influence architecture decisions.

**ADRs**: `cpt-shopseq-adr-latent-segment-mixture`, `cpt-shopseq-adr-evaluation-protocol`

#### Functional Drivers

| Requirement | Design Response |
|-------------|------------------|
| `cpt-shopseq-fr-event-catalog` | `cpt-shopseq-component-event-catalog` holds the immutable seven-event catalog with descriptions and integer codes; every other component encodes and decodes through it. |
| `cpt-shopseq-fr-session-generator` | `cpt-shopseq-component-session-generator` samples a segment per session, then a first event and Markov transitions until `leave`, from validated `GeneratorParams` and a seeded generator. |
| `cpt-shopseq-fr-dataset-export` | `cpt-shopseq-component-dataset-io` writes and reads the split files and the ground-truth parameter file defined by `cpt-shopseq-contract-session-dataset`. |
| `cpt-shopseq-fr-next-event-prediction` | Every model implements `predict_proba(prefix)`; `top_k` is derived from the vector by a stable sort. |
| `cpt-shopseq-fr-model-training` | `fit` accepts event sequences only; `select_mixture` and `select_ngram` choose structure on validation sequences. |
| `cpt-shopseq-fr-segment-inference` | `cpt-shopseq-component-segment-mixture` and `cpt-shopseq-component-oracle` expose `segment_posterior(prefix)`. |
| `cpt-shopseq-fr-multi-step-forecast` | `forecast(prefix, h)` uses matrix powers for Markov-type models and exact enumeration otherwise; `top_continuations` enumerates continuations up to three events. |
| `cpt-shopseq-fr-baselines` | `cpt-shopseq-component-baselines` provides the most-frequent and first-order Markov baselines and the back-off n-gram reference. |
| `cpt-shopseq-fr-accuracy-metrics` | `cpt-shopseq-component-evaluator` scores each prediction as top-1 and top-3 hit or miss and accumulates log-loss per session. |
| `cpt-shopseq-fr-confidence-intervals` | The evaluator's paired session-level bootstrap computes intervals for all metrics, differences and ratios from shared resample weights. |
| `cpt-shopseq-fr-bayes-ceiling` | `cpt-shopseq-component-oracle` predicts with the true parameters; the evaluator reports realised and expected oracle accuracy and gap closure. |
| `cpt-shopseq-fr-diagnostics` | The evaluator computes accuracy by position and by segment, horizon accuracy and segment recovery; the benchmark runner records model-selection tables and the learning curve. |
| `cpt-shopseq-fr-benchmark-report` | `cpt-shopseq-component-report-writer` emits `metrics.json` (`cpt-shopseq-contract-metrics-file`), `REPORT.md` and figures from one result object. |
| `cpt-shopseq-fr-cli` | `cpt-shopseq-component-cli` maps the `generate`, `train`, `evaluate`, `benchmark`, `predict` and `demo` commands onto library calls. |

#### NFR Allocation

This table maps non-functional requirements from PRD to specific design/architecture responses, demonstrating how quality attributes are realized.

| NFR ID | NFR Summary | Allocated To | Design Response | Verification Approach |
|--------|-------------|--------------|-----------------|----------------------|
| `cpt-shopseq-nfr-reproducibility` | Same seeds, same outputs | Benchmark runner, all random consumers | One root seed spawns independent child seeds for each split, model restart and bootstrap; no global random state; JSON written with sorted keys and fixed rounding. | Test runs the quick benchmark twice and compares the metrics files byte for byte. |
| `cpt-shopseq-nfr-runtime` | Benchmark within 5 minutes | Models, evaluator | Sufficient statistics (first event plus per-session transition-count matrices) make each EM iteration a few dense array operations; bootstrap uses resample-weight matrices instead of copying data. | Benchmark records per-stage timings in `run_info.json`; a test bounds single-prediction latency. |
| `cpt-shopseq-nfr-no-leakage` | Labels and true parameters never reach training | Model interface, benchmark runner | `fit` and selection functions take plain event sequences; labels live on `Session` objects that only the evaluator reads; the oracle is built from `GeneratorParams`, never fitted. | Test shows training is unchanged when the stored segment labels are shuffled. |
| `cpt-shopseq-nfr-lightweight` | Two runtime dependencies | Packaging | `pyproject.toml` declares NumPy and Matplotlib only; Matplotlib is imported lazily by the report writer. | Installation check in the README; dependency list inspected in review. |

### 1.3 Architecture Layers

```text
 CLI (cli.py)                      Presentation: commands, argument parsing, console output
   |
 Benchmark runner (benchmark.py)   Application: orchestration, seeding, model selection, learning curve
 Report writer (report.py)         Application: metrics.json, REPORT.md, figures
   |
 Evaluator (evaluation.py)         Domain: scoring, bootstrap, ceiling, breakdowns
 Models (models/*.py)              Domain: baselines, mixture, oracle behind one interface
 Generator (generator.py)          Domain: segment-driven session simulation
 Event catalog (events.py)         Domain: vocabulary
   |
 Dataset I/O (data.py)             Infrastructure: JSON Lines and JSON files
```

- [x] `p3` - **ID**: `cpt-shopseq-tech-python-numpy-stack`

| Layer | Responsibility | Technology |
|-------|---------------|------------|
| Presentation | Command parsing and console rendering | Python `argparse` |
| Application | Pipeline orchestration and reporting | Python standard library, Matplotlib (figures only) |
| Domain | Simulation, models, statistics | NumPy |
| Infrastructure | Dataset and metrics persistence | JSON Lines and JSON via the standard library |

## 2. Principles & Constraints

### 2.1 Design Principles

#### One Interface for Every Predictor

- [x] `p2` - **ID**: `cpt-shopseq-principle-single-model-interface`

Every predictor, including the baselines and the oracle, implements `NextEventModel`: `fit`, `predict_proba`, `predict_session`, `forecast`, and optionally `segment_posterior`. The evaluator never special-cases a model, so adding a model means implementing one class, and all models are measured by exactly the same code.

**ADRs**: `cpt-shopseq-adr-latent-segment-mixture`, `cpt-shopseq-adr-evaluation-protocol`

#### Labels Are for Evaluation Only

- [x] `p2` - **ID**: `cpt-shopseq-principle-labels-evaluation-only`

Hidden segment labels and true generator parameters are kept on a separate path that reaches only the oracle and the evaluator. Training and model selection receive event sequences only.

**ADRs**: `cpt-shopseq-adr-evaluation-protocol`

#### Probabilities, Not Labels

- [x] `p2` - **ID**: `cpt-shopseq-principle-probabilities-first`

Models return a full probability vector over the catalog. Top-k decisions, log-loss, expected accuracy and multi-step forecasts are all derived from these vectors, which keeps models simple and makes proper scoring possible.

**ADRs**: `cpt-shopseq-adr-latent-segment-mixture`

#### Seeded Determinism

- [x] `p2` - **ID**: `cpt-shopseq-principle-seeded-determinism`

Every random draw uses a NumPy `Generator` passed in explicitly and derived from the run's root seed; no component touches global random state.

**ADRs**: `cpt-shopseq-adr-evaluation-protocol`

### 2.2 Constraints

#### NumPy-Only Numerics

- [x] `p2` - **ID**: `cpt-shopseq-constraint-numpy-only`

Runtime numerics use NumPy only (Matplotlib for figures); no SciPy, scikit-learn or deep-learning frameworks. Statistical routines such as the bootstrap, Wilson intervals and the assignment of learned types to segments are implemented in the package.

**ADRs**: `cpt-shopseq-adr-latent-segment-mixture`

#### Offline, In-Memory, Single CPU

- [x] `p2` - **ID**: `cpt-shopseq-constraint-offline-in-memory`

Datasets up to about 100,000 sessions are held in memory; no network, database or GPU is used. Python 3.10 or newer.

**ADRs**: `cpt-shopseq-adr-evaluation-protocol`

#### Fixed Event Catalog

- [x] `p2` - **ID**: `cpt-shopseq-constraint-fixed-catalog`

The seven-event catalog and its order are part of the data contract; changing them requires a new major dataset format version.

**ADRs**: `cpt-shopseq-adr-latent-segment-mixture`

## 3. Technical Architecture

### 3.1 Domain Model

**Technology**: Python dataclasses and NumPy arrays

**Location**: [src/shopseq/](../src/shopseq/)

**Core Entities**:

| Entity | Description | Schema |
|--------|-------------|--------|
| `Event` | Catalog entry: integer code, machine name, text description. | [events.py](../src/shopseq/events.py) |
| `SegmentProfile` | One hidden shopper type: name, prior weight, start distribution, transition table (rows for every non-terminal event). | [generator.py](../src/shopseq/generator.py) |
| `GeneratorParams` | The full ground truth: ordered segment profiles plus per-event dwell-time scales; validated on construction. | [generator.py](../src/shopseq/generator.py) |
| `Session` | One visit: identifier, hidden segment name, event codes (ending in `leave`), event timestamps. | [data.py](../src/shopseq/data.py) |
| `NextEventModel` | Abstract predictor interface implemented by every model. | [models/base.py](../src/shopseq/models/base.py) |
| `SessionScores` | Per-session sums of top-1 hits, top-3 hits, log-loss, top-1 and top-3 probability mass, and prediction counts, per model. | [evaluation.py](../src/shopseq/evaluation.py) |
| `BenchmarkResult` | Everything the report needs: settings, metric estimates with intervals, comparisons, diagnostics, timings. | [benchmark.py](../src/shopseq/benchmark.py) |

**Relationships**:
- `GeneratorParams` → `SegmentProfile`: owns one profile per segment, in a fixed order.
- `Session` → `Event`: holds an ordered list of event codes defined by the catalog.
- `NextEventModel` → `Session`: consumes only the event codes of sessions.
- `SessionScores` → `Session`: one row per test session, aligned by index for paired resampling.

### 3.2 Component Model

```text
            +-------------------+
            |   event-catalog   |<-------------------------------+
            +-------------------+                                |
                     ^                                           |
  +------------------+---+      +-------------+                  |
  |  session-generator   |----->| dataset-io  |                  |
  +----------------------+      +-------------+                  |
             | params (truth)          | sessions                |
             v                         v                         |
  +-----------+   +-----------+   +------------------+           |
  |  oracle   |   | baselines |   | segment-mixture  |-----------+
  +-----------+   +-----------+   +------------------+
        \               |                /
         v              v               v
          +-------------------------------+      +----------------+
          |          evaluator            |----->| report-writer  |
          +-------------------------------+      +----------------+
                         ^                               ^
                 +-------+--------+                      |
                 | benchmark-runner|---------------------+
                 +-------+--------+
                         ^
                     +---+---+
                     |  cli  |
                     +-------+
```

#### Event Catalog

- [x] `p2` - **ID**: `cpt-shopseq-component-event-catalog`

##### Why this component exists

A single source of truth for the event vocabulary, so that the generator, models, files and reports agree on names, codes and descriptions.

##### Responsibility scope

Defines the seven events (`home`, `search`, `view`, `add_to_cart`, `cart`, `checkout`, `leave`) with descriptions and integer codes 0 to 6; encodes and decodes names; identifies the terminal event.

##### Responsibility boundaries

Holds no behaviour parameters and no randomness.

##### Related components (by ID)

- `cpt-shopseq-component-session-generator` — is used by
- `cpt-shopseq-component-dataset-io` — is used by
- `cpt-shopseq-component-cli` — is used by (parses user prefixes)

#### Session Generator

- [x] `p2` - **ID**: `cpt-shopseq-component-session-generator`

##### Why this component exists

Produces realistic synthetic sessions with a known data-generating process, which is what makes the Bayes-optimal ceiling computable.

##### Responsibility scope

Owns `SegmentProfile` and `GeneratorParams`, the default three-segment behaviour, parameter validation (rows sum to one, every non-terminal event can reach `leave`), sampling of segments, first events, transitions and dwell-time timestamps from a seeded generator.

##### Responsibility boundaries

Does not write files and does not predict; timestamps depend only on the event type, never on the segment.

##### Related components (by ID)

- `cpt-shopseq-component-event-catalog` — depends on
- `cpt-shopseq-component-dataset-io` — hands sessions and parameters to
- `cpt-shopseq-component-oracle` — provides true parameters to

#### Dataset I/O

- [x] `p2` - **ID**: `cpt-shopseq-component-dataset-io`

##### Why this component exists

Separates the file formats from the simulation and the models so that datasets can be inspected and reused.

##### Responsibility scope

Defines `Session`; reads and writes split files and the parameter file; validates format version and event names on load; converts sessions to plain event-code arrays for training.

##### Responsibility boundaries

No sampling and no modelling.

##### Related components (by ID)

- `cpt-shopseq-component-event-catalog` — depends on
- `cpt-shopseq-component-benchmark-runner` — is used by
- `cpt-shopseq-component-cli` — is used by

#### Baseline Models

- [x] `p2` - **ID**: `cpt-shopseq-component-baselines`

##### Why this component exists

Provides the two required baselines and one stronger reference so that the proposed model is compared against both trivial and competent alternatives.

##### Responsibility scope

`MostFrequentModel` (training frequency of next events, also per forecast horizon), `MarkovModel` (first-order transition counts with additive smoothing), `NGramModel` (interpolated back-off over up to six previous events) and `select_ngram` (context length by validation log-loss).

##### Responsibility boundaries

No knowledge of segments; no access to labels or true parameters.

##### Related components (by ID)

- `cpt-shopseq-component-evaluator` — is scored by
- `cpt-shopseq-component-benchmark-runner` — is trained by

#### Segment Mixture Model

- [x] `p1` - **ID**: `cpt-shopseq-component-segment-mixture`

##### Why this component exists

The proposed model: infers a visitor's latent shopper type from the whole session and predicts with that type's dynamics (`cpt-shopseq-adr-latent-segment-mixture`).

##### Responsibility scope

`SegmentMixtureModel` with expectation-maximisation on sufficient statistics, random restarts, canonical ordering of learned types, posterior over types for a prefix, next-event and multi-step predictions, serialisation; `select_mixture` chooses the number of types by validation log-loss with the one-standard-error rule.

##### Responsibility boundaries

Never reads labels or true parameters; does not decide how predictions are scored.

##### Related components (by ID)

- `cpt-shopseq-component-oracle` — shares the posterior computation with
- `cpt-shopseq-component-evaluator` — is scored by
- `cpt-shopseq-component-benchmark-runner` — is trained and selected by

#### Bayes-Optimal Oracle

- [x] `p1` - **ID**: `cpt-shopseq-component-oracle`

##### Why this component exists

Defines the ceiling: the best predictions any model could make, because it uses the true generator parameters.

##### Responsibility scope

`OracleModel` computes the exact posterior over true segments and the exact predictive distribution for any prefix; reports whether a prefix is impossible under the truth.

##### Responsibility boundaries

Not trainable; used only for evaluation and explanation, never as a production predictor.

##### Related components (by ID)

- `cpt-shopseq-component-session-generator` — takes true parameters from
- `cpt-shopseq-component-evaluator` — defines the ceiling for

#### Evaluator

- [x] `p1` - **ID**: `cpt-shopseq-component-evaluator`

##### Why this component exists

Turns probability vectors into evidence: correct or incorrect per prediction, metrics, intervals, comparisons and diagnostics (`cpt-shopseq-adr-evaluation-protocol`).

##### Responsibility scope

Scoring of every test position; per-session score sums; paired session-level bootstrap with shared resample weights; ceiling, gap closure and differences; accuracy by position with Wilson intervals; accuracy by segment; horizon accuracy; alignment of learned types to segments.

##### Responsibility boundaries

Does not train models and does not render reports.

##### Related components (by ID)

- `cpt-shopseq-component-baselines` — scores
- `cpt-shopseq-component-segment-mixture` — scores
- `cpt-shopseq-component-oracle` — scores and uses as ceiling
- `cpt-shopseq-component-report-writer` — provides results to

#### Benchmark Runner

- [x] `p1` - **ID**: `cpt-shopseq-component-benchmark-runner`

##### Why this component exists

One function that reproduces every number in the report from a seed.

##### Responsibility scope

Spawns seeds; generates splits; trains and selects models; collects predictions; calls the evaluator; runs the learning curve on independent training sets; measures stage timings; returns `BenchmarkResult`; saves and loads trained models; tracks the run through the stages configured, data ready, models ready, evaluated and reported.

##### Responsibility boundaries

Contains no statistics of its own and no rendering.

##### Related components (by ID)

- `cpt-shopseq-component-session-generator` — calls
- `cpt-shopseq-component-dataset-io` — calls
- `cpt-shopseq-component-evaluator` — calls
- `cpt-shopseq-component-report-writer` — calls

#### Report Writer

- [x] `p2` - **ID**: `cpt-shopseq-component-report-writer`

##### Why this component exists

Separates presentation of results from their computation.

##### Responsibility scope

Writes `metrics.json` deterministically and `run_info.json` with timings and versions, renders `REPORT.md` with tables and an explanation of correctness scoring, and draws the figures (accuracy by position, learning curve, model selection).

##### Responsibility boundaries

Computes nothing new; reads `BenchmarkResult` only.

##### Related components (by ID)

- `cpt-shopseq-component-benchmark-runner` — is called by
- `cpt-shopseq-component-evaluator` — renders results of

#### Command-Line Interface

- [x] `p2` - **ID**: `cpt-shopseq-component-cli`

##### Why this component exists

Makes every capability available without writing code, including the step-by-step demonstration.

##### Responsibility scope

Parses commands and options, validates user-supplied prefixes against the catalog, prints predictions and demonstrations, trains default models on the fly when none are saved.

##### Responsibility boundaries

No business logic beyond argument handling and formatting.

##### Related components (by ID)

- `cpt-shopseq-component-benchmark-runner` — calls
- `cpt-shopseq-component-event-catalog` — depends on

### 3.3 API Contracts

**Interfaces**: `cpt-shopseq-interface-python-api`, `cpt-shopseq-interface-cli`

**Contracts**: `cpt-shopseq-contract-session-dataset`, `cpt-shopseq-contract-metrics-file`

- **Technology**: Python package API, command-line interface, JSON Lines and JSON files
- **Location**: [src/shopseq/](../src/shopseq/)

**Python API** (`cpt-shopseq-interface-python-api`):

| Callable | Description | Stability |
|----------|-------------|-----------|
| `NextEventModel.fit(sequences) -> self` | Learn from a list of event-code arrays, each ending in `leave`. | experimental |
| `NextEventModel.predict_proba(prefix) -> ndarray[7]` | Next-event probabilities for a non-empty prefix of event codes. | experimental |
| `NextEventModel.predict_session(sequence) -> ndarray[L-1, 7]` | Predictions after every prefix of one session, computed incrementally. | experimental |
| `NextEventModel.forecast(prefix, h) -> ndarray[7]` | Distribution of the event `h` steps ahead, `leave` absorbing. | experimental |
| `NextEventModel.top_continuations(prefix, length, k)` | The `k` most likely continuations of up to `length` events, with probabilities. | experimental |
| `SegmentMixtureModel.segment_posterior(prefix) -> ndarray[K]` | Belief over learned shopper types. | experimental |
| `generate_sessions(params, n, rng, prefix)` | Simulate sessions from ground-truth parameters. | experimental |
| `run_benchmark(config) -> BenchmarkResult` | Full pipeline; deterministic for a given configuration. | experimental |

**CLI** (`cpt-shopseq-interface-cli`), invoked as `shopseq <command>` or `python -m shopseq <command>`:

| Command | Description | Stability |
|---------|-------------|-----------|
| `generate` | Write train, validation and test splits and the parameter file. | experimental |
| `train` | Fit and select all models on a dataset; save them as JSON. | experimental |
| `evaluate` | Score saved models on the test split; write metrics and report. | experimental |
| `benchmark` | Run generate, train and evaluate plus learning curve in one go; `--quick` for a smoke run. | experimental |
| `predict` | Show next-event probabilities, top-3, segment belief and continuations for `--events a,b,c`. | experimental |
| `demo` | Replay test sessions step by step, marking each prediction as a hit or a miss. | experimental |

**Session dataset** (`cpt-shopseq-contract-session-dataset`): one JSON object per line.

| Field | Type | Description |
|-------|------|-------------|
| `session_id` | string | Unique within the split, for example `test-000042`. |
| `segment` | string | Hidden shopper segment; evaluation only. |
| `events` | array of objects | Time-ordered events, each `{"ts": ISO-8601 UTC timestamp, "event": catalog name}`; the last event is `leave`. |

The parameter file `params.json` holds `format_version` (1), the catalog, each segment's prior, start distribution and transition table keyed by event names, the dwell-time scales, and the seeds used.

**Metrics file** (`cpt-shopseq-contract-metrics-file`): `metrics.json` with top-level keys `format_version`, `settings`, `dataset`, `models`, `comparisons`, `ceiling`, `by_position`, `by_segment`, `horizons`, `model_selection`, `segment_recovery`, `examples`, `learning_curve`. Every metric is `{"estimate": x, "ci95": [lo, hi]}`; `examples` holds the worked examples (one short test session per segment, scored step by step). Wall-clock timings, library versions and platform details go to a separate `run_info.json`, so that `metrics.json` is byte-identical across runs with the same settings.

### 3.4 Internal Dependencies

| Dependency Module | Interface Used | Purpose |
|-------------------|----------------|----------|
| `events` | catalog constants and encode/decode functions | Shared vocabulary for all modules |
| `generator` | `GeneratorParams`, `generate_sessions` | Ground truth and simulation |
| `data` | `Session`, read/write functions | Persistence and conversion to sequences |
| `models` | `NextEventModel` and implementations | Prediction |
| `evaluation` | scoring and bootstrap functions | Statistics |
| `benchmark` | `run_benchmark`, model save/load | Orchestration |
| `report` | `write_report` | Presentation |

**Dependency Rules** (per project conventions):
- No circular module imports: `events` ← `data` ← `generator`; `events` ← `models` ← `evaluation`; `report` uses only `events` and plain dictionaries; `benchmark` composes `generator`, `models`, `evaluation` and `report`; `cli` sits on top. The one back-reference, `data.read_dataset` rebuilding `GeneratorParams` from `params.json`, is a function-level import.
- Models never import `generator` or `data` labels; the oracle receives `GeneratorParams` as a constructor argument.
- Only `report` imports Matplotlib, and only inside its plotting functions.

### 3.5 External Dependencies

#### NumPy

| Dependency Module | Interface Used | Purpose |
|-------------------|---------------|---------|
| `numpy` (1.24 or newer) | `ndarray`, `random.Generator`, `SeedSequence` | Arrays, linear algebra, random sampling |

#### Matplotlib

| Dependency Module | Interface Used | Purpose |
|-------------------|---------------|---------|
| `matplotlib` (3.6 or newer, `Agg` backend) | `pyplot` | Report figures |

**Dependency Rules** (per project conventions):
- No other runtime dependency; `pytest` is a development dependency only.

### 3.6 Interactions & Sequences

#### Run the Benchmark

**ID**: `cpt-shopseq-seq-run-benchmark`

**Use cases**: `cpt-shopseq-usecase-run-benchmark`

**Actors**: `cpt-shopseq-actor-reviewer`, `cpt-shopseq-actor-ci-runner`

```mermaid
sequenceDiagram
    Reviewer ->> CLI: shopseq benchmark
    CLI ->> Runner: run_benchmark(config)
    Runner ->> Generator: train / valid / test splits (child seeds)
    Runner ->> Models: fit baselines; select n-gram and mixture on valid
    Runner ->> Evaluator: predictions of every model and the oracle on test
    Evaluator -->> Runner: metrics, bootstrap intervals, ceiling, diagnostics
    Runner ->> Runner: learning curve on independent training sets
    Runner ->> Report: write_report(result)
    Report -->> Reviewer: metrics.json, REPORT.md, figures
```

**Description**: Reproduces every reported number from the configuration's root seed.

#### Predict the Next Events

**ID**: `cpt-shopseq-seq-predict-next`

**Use cases**: `cpt-shopseq-usecase-predict-next`

**Actors**: `cpt-shopseq-actor-data-scientist`, `cpt-shopseq-actor-consuming-app`

```mermaid
sequenceDiagram
    DataScientist ->> CLI: shopseq predict --events search,view
    CLI ->> Catalog: encode names (reject unknown)
    CLI ->> Runner: load saved models (train defaults if absent)
    CLI ->> Mixture: predict_proba, segment_posterior, forecast, top_continuations
    Mixture -->> CLI: probabilities and beliefs
    CLI -->> DataScientist: ranked next events, segment belief, continuations
```

**Description**: Answers a single prefix; no state is changed.

#### Generate a Dataset

**ID**: `cpt-shopseq-seq-generate-data`

**Use cases**: `cpt-shopseq-usecase-generate-data`

**Actors**: `cpt-shopseq-actor-data-scientist`

```mermaid
sequenceDiagram
    DataScientist ->> CLI: shopseq generate --n-train ... --seed ...
    CLI ->> Generator: validate params, generate_sessions per split
    Generator -->> CLI: sessions
    CLI ->> DatasetIO: write splits and params.json
```

**Description**: Writes reproducible splits and the ground truth.

### 3.7 Database schemas & tables

Not applicable: the product uses no database. All persistent data are the files defined under API Contracts (session dataset, parameter file, metrics file) plus model parameter files written by the benchmark runner.

## 4. Additional context

**Generator.** For session `n`: draw segment `z ~ Categorical(prior)`, first event `x1 ~ start[z]`, then `x(t+1) ~ T[z][x(t)]` until `leave`. Every non-terminal row of every segment gives `leave` a probability of at least 0.05, so sessions end with probability one; a guard aborts after 10,000 events. Dwell time before the next event is exponential with an event-specific mean and independent of the segment, so timestamps carry no information about the next event beyond the event sequence.

**Mixture model.** For K types with prior `pi`, start distributions `S` and transition tables `A`, the likelihood of a session is `pi_k * S_k(x1) * prod_t A_k(x_t, x_(t+1))`. Expectation-maximisation uses per-session sufficient statistics (first event and a 7x7 transition-count matrix), additive smoothing `alpha = 0.5` in the M-step, eight random restarts, and stops when the relative change of the objective falls below 1e-6 (a tighter 1e-7 tripled the fitting time without changing any reported digit). Next-event probabilities are `sum_k w_k(prefix) * A_k(x_t, .)` where `w(prefix)` is the posterior over types given the prefix; `h`-step forecasts replace `A_k` by its `h`-th power with `leave` absorbing.

**Oracle.** Identical formulas with the true parameters and no smoothing. Its expected top-1 accuracy, the mean of its largest predicted probability over test positions, is the Bayes-optimal ceiling; its realised accuracy is reported next to it.

**Bootstrap.** For `B = 2000` resamples, a multinomial weight vector over test sessions is drawn once per resample and applied to the per-session score sums of all models, so every metric, difference and ratio is computed on identical resamples. Intervals are 2.5th and 97.5th percentiles.

## 5. Traceability

- **PRD**: [PRD.md](./PRD.md)
- **ADRs**: [ADR/](./ADR/)
- **Features**: [features/](./features/)
