---
description: Product requirements for shopseq, next-event prediction for online-shop sessions with a synthetic generator and a benchmark against baselines and the Bayes-optimal ceiling.
version: 1.0
---

# PRD — Shop Session Next-Event Predictor

Product requirements for `shopseq`: a library and command-line tool that predicts the next events of online-shop visitor sessions, together with the synthetic session generator it is trained on and a benchmark that scores predictions against baselines and the Bayes-optimal ceiling with bootstrap confidence intervals.

<!-- toc -->

- [1. Overview](#1-overview)
  - [1.1 Purpose](#11-purpose)
  - [1.2 Background / Problem Statement](#12-background--problem-statement)
  - [1.3 Goals (Business Outcomes)](#13-goals-business-outcomes)
  - [1.4 Glossary](#14-glossary)
- [2. Actors](#2-actors)
  - [2.1 Human Actors](#21-human-actors)
  - [2.2 System Actors](#22-system-actors)
- [3. Operational Concept & Environment](#3-operational-concept--environment)
  - [3.1 Module-Specific Environment Constraints](#31-module-specific-environment-constraints)
- [4. Scope](#4-scope)
  - [4.1 In Scope](#41-in-scope)
  - [4.2 Out of Scope](#42-out-of-scope)
- [5. Functional Requirements](#5-functional-requirements)
  - [5.1 Event Domain and Synthetic Data](#51-event-domain-and-synthetic-data)
  - [5.2 Prediction](#52-prediction)
  - [5.3 Evaluation](#53-evaluation)
  - [5.4 Operation](#54-operation)
- [6. Non-Functional Requirements](#6-non-functional-requirements)
  - [6.1 NFR Inclusions](#61-nfr-inclusions)
  - [6.2 NFR Exclusions](#62-nfr-exclusions)
- [7. Public Library Interfaces](#7-public-library-interfaces)
  - [7.1 Public API Surface](#71-public-api-surface)
  - [7.2 External Integration Contracts](#72-external-integration-contracts)
- [8. Use Cases](#8-use-cases)
  - [8.1 Primary Use Cases](#81-primary-use-cases)
- [9. Acceptance Criteria](#9-acceptance-criteria)
- [10. Dependencies](#10-dependencies)
- [11. Assumptions](#11-assumptions)
- [12. Risks](#12-risks)

<!-- /toc -->

## 1. Overview

### 1.1 Purpose

The Shop Session Next-Event Predictor (`shopseq`) is a small, self-contained library and command-line tool that predicts what a visitor of an online shop will do next. A visitor session is an ordered-in-time sequence of discrete events (open the home page, search, view a product, add to cart, open the cart, check out, leave). Given the events observed so far, the product returns a probability for every possible next event, a ranked top-3 list, and its belief about what kind of shopper the visitor is.

The product ships with everything needed to show that the predictions are real and measurable: a documented event catalog, a simulator that produces realistic synthetic session logs from hidden shopper types, the prediction model, simple reference baselines, and a benchmark that scores every prediction as correct or incorrect and reports the results with statistical confidence intervals and with the best accuracy any model could reach on this data.

### 1.2 Background / Problem Statement

Next-event prediction on shop sessions drives personalisation, page prefetching, and interventions such as reminding a visitor who is about to abandon a full cart. Real clickstream logs are private, and they never reveal the visitor's underlying intent, so it is impossible to say how good a predictor *could* be: a 60% hit rate might be excellent or poor depending on how predictable the visitors are.

A simulator with known hidden shopper types removes that blind spot. Because the data-generating process is known, the theoretically best achievable accuracy (the Bayes-optimal ceiling) can be computed exactly and any model can be placed between "trivial baseline" and "cannot be improved". This turns the evaluation from "better than a baseline" into "captures X% of what is achievable".

The assignment this product answers asks for a defined event sequence, a generator, a prediction model, and an evaluation that shows the model actually predicts something and how its outputs are judged correct or incorrect. Reviewers need to reproduce every number with one command.

### 1.3 Goals (Business Outcomes)

All targets apply to release 0.1, delivered within the five-day assignment window. Baselines are not assumed: they are measured by the benchmark itself on every run.

- The proposed model beats both required baselines (always predict the most common event; first-order Markov model) on top-1 and top-3 accuracy, and the 95% confidence interval of each paired improvement excludes zero.
- The proposed model closes at least 90% of the top-1 accuracy gap between the first-order Markov baseline and the Bayes-optimal ceiling on the default benchmark.
- A reviewer reproduces every reported number, table and figure with a single command in under 5 minutes on a laptop CPU.

### 1.4 Glossary

| Term | Definition |
|------|------------|
| Event | One discrete visitor action from the fixed event catalog, for example `view` or `checkout`. |
| Session | The ordered-in-time list of events of one visit; it always ends with `leave`. |
| Prefix | The events of a session observed so far; predictions are made after every prefix of length 1 or more. |
| Segment | A hidden shopper type (default: browser, comparer, buyer) that drives a session's behaviour; never shown to the models. |
| Next-event prediction | A probability for each catalog event being the very next event after a prefix. |
| Top-k accuracy | Share of predictions whose actual next event is among the k most probable predicted events. |
| Bayes-optimal ceiling | Expected accuracy of the best possible predictor, computed with the true generator; no model can beat it on average. |
| Gap closure | Share of the distance between the first-order Markov baseline and the ceiling that a model recovers. |
| Session-level bootstrap | Resampling whole sessions with replacement to estimate confidence intervals while respecting the dependence of predictions within one session. |

## 2. Actors

### 2.1 Human Actors

#### Reviewer

**ID**: `cpt-shopseq-actor-reviewer`

**Role**: Assesses the submission: reads the requirements and design, runs the benchmark, and judges whether the model genuinely predicts and whether the evaluation is sound.
**Needs**: One-command reproduction, clear definitions of correct and incorrect predictions, baselines, confidence intervals, and an absolute reference point for "how good is good".

#### Data Scientist

**ID**: `cpt-shopseq-actor-data-scientist`

**Role**: Generates datasets, trains and queries models, and extends the product with new segments, events or models.
**Needs**: A documented event catalog, a configurable reproducible generator, a uniform model interface, and an evaluation harness that any new model plugs into.

### 2.2 System Actors

#### Consuming Application

**ID**: `cpt-shopseq-actor-consuming-app`

**Role**: A downstream program (for example a recommendation or prefetching service, or a notebook) that imports the library and asks for next-event probabilities for a live session prefix.

#### Continuous Integration Runner

**ID**: `cpt-shopseq-actor-ci-runner`

**Role**: Automated pipeline that runs the test suite and the Constructor Studio traceability validation on every change.

## 3. Operational Concept & Environment

### 3.1 Module-Specific Environment Constraints

- Runs offline on a single CPU machine with Python 3.10 or newer; no GPU and no network access are required at run time.
- Runtime third-party dependencies are limited to NumPy and Matplotlib so that reviewers can install the product in seconds.
- All randomness is driven by explicit seeds so that every artefact can be regenerated bit-for-bit on the same platform.

## 4. Scope

### 4.1 In Scope

- A fixed catalog of seven shop-session events, each with a short text description.
- A simulator of visitor sessions driven by hidden shopper segments, with configurable size and seed, producing train, validation and test splits.
- A next-event prediction model trained without access to segment labels, plus the two required baselines, one stronger reference baseline, and the Bayes-optimal oracle.
- Predictions one, two and three steps ahead, and a belief over the hidden segments for any prefix.
- A benchmark reporting top-1 accuracy, top-3 accuracy and log-loss with 95% session-level bootstrap confidence intervals, paired model comparisons, the Bayes-optimal ceiling, gap closure, accuracy by position and by segment, model selection evidence, and a learning curve.
- A command-line interface and a step-by-step demonstration on test sessions.
- Product requirements, design, decomposition and feature specifications maintained with Constructor Studio, with requirement-to-code traceability.

### 4.2 Out of Scope

- Ingesting real clickstream data or any personal data.
- Online serving (network service, latency service levels, scaling).
- Predicting which product a visitor will view or buy; only the event type is predicted.
- Using event timestamps as predictive features; timestamps are emitted for realism only.
- Deep neural sequence models; they are a possible extension, not part of this release.

## 5. Functional Requirements

> **Testing strategy**: All requirements verified via automated tests (unit, integration, e2e) targeting 90%+ code coverage unless otherwise specified. Document verification method only for non-test approaches (analysis, inspection, demonstration).

### 5.1 Event Domain and Synthetic Data

#### Event Catalog

- [x] `p1` - **ID**: `cpt-shopseq-fr-event-catalog`

The system **MUST** define a fixed catalog of session events, each with a stable machine name and a short human-readable description, and every session **MUST** be an ordered-in-time sequence of catalog events that ends with exactly one `leave` event.

**Rationale**: The assignment asks for a defined discrete event sequence with each event described in text; a fixed catalog makes predictions and their correctness unambiguous.

**Actors**: `cpt-shopseq-actor-data-scientist`, `cpt-shopseq-actor-reviewer`

#### Segment-Driven Session Generator

- [x] `p1` - **ID**: `cpt-shopseq-fr-session-generator`

The system **MUST** generate synthetic sessions whose behaviour depends on a hidden shopper segment drawn per session (default segments: browser, comparer, buyer), with the number of sessions and the random seed chosen by the user, and **MUST** produce identical sessions for identical seeds and settings.

**Rationale**: Hidden segments make the history informative beyond the last event, and a known generator makes the best achievable accuracy computable.

**Actors**: `cpt-shopseq-actor-data-scientist`

#### Dataset Export

- [x] `p2` - **ID**: `cpt-shopseq-fr-dataset-export`

The system **MUST** save independent train, validation and test splits as line-delimited files, keep the hidden segment label of each session apart from its events for evaluation-only use, and save the generator's ground-truth behaviour parameters next to the data.

**Rationale**: Reviewers and data scientists must be able to inspect the data, and the evaluation needs the labels and true parameters without exposing them to the models.

**Actors**: `cpt-shopseq-actor-data-scientist`, `cpt-shopseq-actor-reviewer`

### 5.2 Prediction

#### Next-Event Prediction

- [x] `p1` - **ID**: `cpt-shopseq-fr-next-event-prediction`

The system **MUST** return, for any session prefix of one or more events, a probability for every catalog event being the next event (probabilities non-negative and summing to one) and the ranked list of the three most probable next events.

**Rationale**: This is the core capability requested by the assignment; probabilities make top-k decisions and calibration measurable.

**Actors**: `cpt-shopseq-actor-data-scientist`, `cpt-shopseq-actor-consuming-app`

#### Unsupervised Model Training

- [x] `p1` - **ID**: `cpt-shopseq-fr-model-training`

The system **MUST** learn the prediction model from training sessions alone, without access to segment labels or generator parameters, and **MUST** choose any structural setting (such as the number of shopper types) using validation sessions only, never test sessions.

**Rationale**: Real logs carry no intent labels; selecting settings on test data would inflate the reported accuracy.

**Actors**: `cpt-shopseq-actor-data-scientist`

#### Shopper Segment Belief

- [x] `p2` - **ID**: `cpt-shopseq-fr-segment-inference`

The system **MUST** report, for any prefix, the model's probability that the session belongs to each shopper type it has learned.

**Rationale**: Shows why a prediction was made and lets the benchmark verify that the hidden structure was actually discovered.

**Actors**: `cpt-shopseq-actor-data-scientist`, `cpt-shopseq-actor-consuming-app`

#### Multi-Step Forecast

- [x] `p2` - **ID**: `cpt-shopseq-fr-multi-step-forecast`

The system **MUST** forecast the probability of each event occurring two and three steps ahead of a prefix, treating a session that has already ended as staying in `leave`, and **MUST** return the most likely continuation of the session up to three events.

**Rationale**: The assignment asks to predict the next events of a sequence, not only the immediate next one.

**Actors**: `cpt-shopseq-actor-data-scientist`, `cpt-shopseq-actor-consuming-app`

### 5.3 Evaluation

#### Reference Baselines

- [x] `p1` - **ID**: `cpt-shopseq-fr-baselines`

The system **MUST** evaluate the proposed model against two required baselines trained on the same sessions: one that always predicts the most common next event, and a first-order Markov model that predicts from the last event only. It **MUST** also report a stronger history-aware reference baseline.

**Rationale**: Baselines show the model learns more than event frequencies or one-step habits; a strong reference guards against beating only weak opponents.

**Actors**: `cpt-shopseq-actor-reviewer`

#### Correctness Scoring and Accuracy Metrics

- [x] `p1` - **ID**: `cpt-shopseq-fr-accuracy-metrics`

The system **MUST** score every prediction on held-out test sessions as correct or incorrect against the event that actually followed (top-1: the most probable event is the actual one; top-3: the actual event is among the three most probable), and **MUST** report top-1 accuracy, top-3 accuracy and log-loss for every model.

**Rationale**: Gives the assignment's required definition of a correct prediction and a proper probabilistic score.

**Actors**: `cpt-shopseq-actor-reviewer`

#### Statistical Confidence

- [x] `p1` - **ID**: `cpt-shopseq-fr-confidence-intervals`

The system **MUST** attach a 95% confidence interval to every reported metric using a bootstrap that resamples whole test sessions, and **MUST** report paired confidence intervals for the difference between models evaluated on the same sessions.

**Rationale**: Predictions within one session are dependent; resampling sessions keeps the intervals honest, and paired intervals show whether a difference is real.

**Actors**: `cpt-shopseq-actor-reviewer`

#### Bayes-Optimal Ceiling

- [x] `p1` - **ID**: `cpt-shopseq-fr-bayes-ceiling`

The system **MUST** compute the best accuracy any model could achieve on the test sessions, using the true generator, and **MUST** report each model's distance to that ceiling and the share of the baseline-to-ceiling gap it closes.

**Rationale**: An absolute reference point turns "beats a baseline" into "captures X% of what is achievable".

**Actors**: `cpt-shopseq-actor-reviewer`

#### Diagnostic Breakdowns

- [x] `p2` - **ID**: `cpt-shopseq-fr-diagnostics`

The system **MUST** report accuracy by position within the session and by hidden segment, the evidence used to choose the model's structural settings, how well the learned shopper types match the hidden segments, and a learning curve of accuracy against training-set size.

**Rationale**: Breakdowns explain where the model's advantage comes from and how much data it needs.

**Actors**: `cpt-shopseq-actor-reviewer`, `cpt-shopseq-actor-data-scientist`

#### Benchmark Report

- [x] `p1` - **ID**: `cpt-shopseq-fr-benchmark-report`

The system **MUST** produce, from a single command, a machine-readable metrics file and a human-readable report with tables and figures covering all evaluation requirements.

**Rationale**: Reviewers need one artefact to read and one command to reproduce it.

**Actors**: `cpt-shopseq-actor-reviewer`, `cpt-shopseq-actor-ci-runner`

### 5.4 Operation

#### Command-Line Commands

- [x] `p1` - **ID**: `cpt-shopseq-fr-cli`

The system **MUST** offer command-line commands to generate data, train models, evaluate them, run the full benchmark, predict the next events for a user-supplied prefix, and replay test sessions step by step showing each prediction and whether it was correct.

**Rationale**: Makes every capability usable without writing code and gives reviewers a working demonstration.

**Actors**: `cpt-shopseq-actor-reviewer`, `cpt-shopseq-actor-data-scientist`

## 6. Non-Functional Requirements

### 6.1 NFR Inclusions

#### Reproducibility

- [x] `p1` - **ID**: `cpt-shopseq-nfr-reproducibility`

The system **MUST** produce identical datasets, models and metrics for identical seeds and settings on the same platform.

**Threshold**: Two consecutive default benchmark runs produce byte-identical metrics files.

**Rationale**: Reviewers must be able to confirm every reported number.

#### Benchmark Runtime

- [x] `p2` - **ID**: `cpt-shopseq-nfr-runtime`

The system **MUST** complete the default end-to-end benchmark quickly enough to be rerun during a review.

**Threshold**: At most 5 minutes wall-clock on a 4-core laptop CPU; a single next-event prediction for a 20-event prefix in under 10 ms.

**Rationale**: A slow benchmark discourages reproduction.

#### No Label Leakage

- [x] `p1` - **ID**: `cpt-shopseq-nfr-no-leakage`

The system **MUST** keep hidden segment labels, generator parameters and test sessions out of model training and model selection; only the oracle and the evaluation may read them.

**Threshold**: Zero code paths through which training or model selection can receive labels, true parameters or test sessions, enforced by the training interface and by an automated test.

**Rationale**: Leakage would make the reported accuracy meaningless.

#### Lightweight Installation

- [x] `p2` - **ID**: `cpt-shopseq-nfr-lightweight`

The system **MUST** install from the repository with a standard Python package install and no system-level dependencies.

**Threshold**: At most two third-party runtime dependencies (NumPy, Matplotlib); installation under 1 minute on a typical broadband connection.

**Rationale**: Reviewers should spend their time on the results, not on setup.

### 6.2 NFR Exclusions

- Availability, scalability and latency service levels for online serving: not applicable, the product is an offline library and command-line tool.
- Security and authorization: not applicable, the product processes only synthetic data and exposes no network interface.
- Accessibility and localization of a user interface: not applicable, the only interface is a command-line tool with English output.
- Privacy, personal-data handling, data retention and cross-border transfer: not applicable, every session is synthetic and contains no personal data.
- Audit logging and compliance reporting: not applicable, the product performs no business transactions; reproducibility (`cpt-shopseq-nfr-reproducibility`) provides the evidence trail reviewers need.
- Scalability to large user or data volumes: not applicable beyond the stated benchmark sizes; datasets of up to about 100,000 sessions fit in memory on a laptop.

## 7. Public Library Interfaces

### 7.1 Public API Surface

#### Python Library API

- [x] `p1` - **ID**: `cpt-shopseq-interface-python-api`

**Type**: Python package (`shopseq`)

**Stability**: experimental (0.x releases)

**Description**: Event catalog, session generator, a uniform next-event model interface implemented by every model (fit on sessions, predict next-event probabilities, segment belief, multi-step forecast), and evaluation functions.

**Breaking Change Policy**: Minor version bump while in 0.x; documented in the README changelog.

#### Command-Line Interface

- [x] `p1` - **ID**: `cpt-shopseq-interface-cli`

**Type**: CLI (`shopseq` command and `python -m shopseq`)

**Stability**: experimental (0.x releases)

**Description**: Commands to generate data, train, evaluate, run the benchmark, predict for a prefix, and run the step-by-step demonstration.

**Breaking Change Policy**: Command names and documented options change only with a minor version bump.

### 7.2 External Integration Contracts

#### Session Dataset Files

- [x] `p2` - **ID**: `cpt-shopseq-contract-session-dataset`

**Direction**: provided by library

**Protocol/Format**: JSON Lines, one session per line, events in time order, with a format version recorded alongside the ground-truth parameters.

**Compatibility**: Readers accept files of the same major format version; new optional fields may be added without a version change.

#### Benchmark Metrics File

- [x] `p2` - **ID**: `cpt-shopseq-contract-metrics-file`

**Direction**: provided by library

**Protocol/Format**: Single JSON document with all metrics, confidence intervals, and run settings.

**Compatibility**: Keys are only added, never renamed, within a major version.

## 8. Use Cases

### 8.1 Primary Use Cases

#### Reproduce the Benchmark

- [x] `p1` - **ID**: `cpt-shopseq-usecase-run-benchmark`

**Actor**: `cpt-shopseq-actor-reviewer`

**Preconditions**:
- The repository is installed in a Python 3.10+ environment.

**Main Flow**:
1. The reviewer runs the benchmark command.
2. The system generates the data splits from fixed seeds, trains all models, selects their settings on validation data, and evaluates them on the test sessions.
3. The system writes the metrics file, the report, and the figures.
4. The reviewer reads the report: accuracies with confidence intervals, paired comparisons, the ceiling, gap closure and diagnostics.

**Postconditions**:
- The report and metrics file reflect the run settings and can be regenerated identically.

**Alternative Flows**:
- **Quick mode requested**: The system runs on smaller splits and skips the learning curve, and the report states that it is a quick run.

#### Predict the Next Events of a Session

- [x] `p1` - **ID**: `cpt-shopseq-usecase-predict-next`

**Actor**: `cpt-shopseq-actor-data-scientist`

**Preconditions**:
- A trained model is available.

**Main Flow**:
1. The data scientist supplies a prefix of catalog events.
2. The system validates the prefix against the catalog.
3. The system returns the next-event probabilities, the top-3 events, the shopper-type belief, and the most likely continuation.

**Postconditions**:
- No state changes; the prediction can be repeated with the same result.

**Alternative Flows**:
- **Unknown event or empty prefix**: The system rejects the input and lists the valid event names.
- **Prefix already ends with `leave`**: The system reports that the session has ended and that the next event is `leave` with certainty.

#### Generate a Custom Dataset

- [x] `p2` - **ID**: `cpt-shopseq-usecase-generate-data`

**Actor**: `cpt-shopseq-actor-data-scientist`

**Preconditions**:
- The package is installed.

**Main Flow**:
1. The data scientist chooses split sizes and a seed.
2. The system simulates the sessions and writes the splits and the ground-truth parameters.

**Postconditions**:
- The output folder contains the three splits and the parameter file; rerunning with the same settings reproduces them.

**Alternative Flows**:
- **Invalid behaviour configuration**: The system rejects the configuration and names the segment and event whose probabilities are invalid.

## 9. Acceptance Criteria

- [x] On the default benchmark the proposed model's top-1 and top-3 accuracy exceed both required baselines, and the 95% paired confidence interval of each improvement excludes zero.
- [x] On the default benchmark the proposed model closes at least 90% of the top-1 gap between the first-order Markov baseline and the Bayes-optimal ceiling.
- [x] Every test-set accuracy and log-loss figure in the report carries a 95% confidence interval (session-level bootstrap, or Wilson intervals for per-position accuracy); learning-curve points show the spread over independent training sets instead.
- [x] One command regenerates all numbers, tables and figures in under 5 minutes, identically across two runs.
- [x] The report explains how a prediction is judged correct or incorrect and demonstrates it on real test sessions.

## 10. Dependencies

| Dependency | Description | Criticality |
|------------|-------------|-------------|
| Python 3.10+ | Language runtime | p1 |
| NumPy | Numerical arrays and random number generation | p1 |
| Matplotlib | Figures in the benchmark report | p2 |
| pytest | Automated test runner (development only) | p2 |
| Constructor Studio (`cfs`) with the SDLC kit | Requirement, design and code traceability validation (development only) | p2 |

## 11. Assumptions

- A visitor's shopper type does not change during one session, and within a type the next event depends only on the current event; this is the behaviour the simulator encodes and is a deliberate simplification of real shoppers.
- Event timestamps carry no information about the shopper type; they are produced for realism only.
- Twenty thousand test sessions (about 140,000 scored predictions) are enough for confidence intervals narrower than one percentage point.
- Reviewers run the product on a machine with Python 3.10 or newer and internet access for the one-time package installation.

**Open questions** (owner: data scientist; resolve after reviewer feedback on release 0.1):

- Should a structure-agnostic neural sequence model be added as a further reference, at the cost of a heavier installation?
- Should the simulator let a shopper's type change during a session, which would make the ceiling harder to reach?

## 12. Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| Synthetic behaviour is simpler than real shoppers | Accuracy figures do not transfer to production data | State the limitation in the report; keep the generator configurable so richer behaviour can be added. |
| The proposed model matches the simulator's structure, which flatters it | Results look better than a structure-agnostic model would achieve | Report a stronger history-aware baseline that does not assume this structure, and a learning curve showing how much data each model needs. |
| Confidence intervals cover test-set noise but not training randomness | Over-confident conclusions | Repeat training on independent training sets in the learning curve and report the spread across repeats. |
| Simulator too easy or too hard | No visible difference between models | Tune segment behaviour so that the baseline-to-ceiling gap is several percentage points, and report the gap explicitly. |
