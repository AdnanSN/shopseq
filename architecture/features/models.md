---
description: FEATURE spec for shopseq next-event models, covering the shared interface, baselines, back-off n-gram, latent-segment Markov mixture fitted by EM, Bayes-optimal oracle and multi-step forecasts.
version: 1.0
---

# Feature: Next-Event Models

- [x] `p1` - **ID**: `cpt-shopseq-featstatus-models`

<!-- toc -->

- [1. Feature Context](#1-feature-context)
  - [1.1 Overview](#11-overview)
  - [1.2 Purpose](#12-purpose)
  - [1.3 Actors](#13-actors)
  - [1.4 References](#14-references)
- [2. Actor Flows (CDSL)](#2-actor-flows-cdsl)
  - [Predict the Next Events of a Prefix](#predict-the-next-events-of-a-prefix)
- [3. Processes / Business Logic (CDSL)](#3-processes--business-logic-cdsl)
  - [Fit the Count Baselines](#fit-the-count-baselines)
  - [Back-off n-gram Prediction and Selection](#back-off-n-gram-prediction-and-selection)
  - [Fit the Latent-Segment Mixture by Expectation-Maximisation](#fit-the-latent-segment-mixture-by-expectation-maximisation)
  - [Select the Number of Shopper Types](#select-the-number-of-shopper-types)
  - [Posterior and Next-Event Prediction](#posterior-and-next-event-prediction)
  - [Multi-Step Forecast and Continuations](#multi-step-forecast-and-continuations)
- [4. States (CDSL)](#4-states-cdsl)
  - [Model Lifecycle](#model-lifecycle)
- [5. Definitions of Done](#5-definitions-of-done)
  - [Common Model Interface](#common-model-interface)
  - [Baselines and n-gram Reference](#baselines-and-n-gram-reference)
  - [Latent-Segment Mixture](#latent-segment-mixture)
  - [Bayes-Optimal Oracle](#bayes-optimal-oracle)
- [6. Acceptance Criteria](#6-acceptance-criteria)

<!-- /toc -->

## 1. Feature Context

- [x] `p1` - `cpt-shopseq-feature-models`

### 1.1 Overview

Every predictor turns a session prefix into a probability vector over the seven events through the same interface. The feature provides the most-frequent and first-order Markov baselines, a back-off n-gram reference, the proposed latent-segment Markov mixture fitted by expectation-maximisation, and the Bayes-optimal oracle built from the true parameters.

### 1.2 Purpose

Delivers the prediction capability and the comparison set the benchmark needs, following `cpt-shopseq-adr-latent-segment-mixture`.

**Requirements**: `cpt-shopseq-fr-next-event-prediction`, `cpt-shopseq-fr-model-training`, `cpt-shopseq-fr-segment-inference`, `cpt-shopseq-fr-multi-step-forecast`, `cpt-shopseq-fr-baselines`, `cpt-shopseq-nfr-no-leakage`

**Principles**: `cpt-shopseq-principle-single-model-interface`, `cpt-shopseq-principle-probabilities-first`, `cpt-shopseq-principle-labels-evaluation-only`

### 1.3 Actors

| Actor | Role in Feature |
|-------|-----------------|
| `cpt-shopseq-actor-data-scientist` | Trains models and asks for predictions for a prefix. |
| `cpt-shopseq-actor-consuming-app` | Calls the library for next-event probabilities of a live prefix. |

### 1.4 References

- **PRD**: [PRD.md](../PRD.md)
- **Design**: [DESIGN.md](../DESIGN.md)
- **Dependencies**: `cpt-shopseq-feature-generator`

## 2. Actor Flows (CDSL)

User-facing interactions that start with an actor (human or external system) and describe the end-to-end flow of a use case. Each flow has a triggering actor and shows how the system responds to actor actions.

**Use cases**: `cpt-shopseq-usecase-predict-next`

### Predict the Next Events of a Prefix

- [x] `p1` - **ID**: `cpt-shopseq-flow-models-predict-prefix`

**Actor**: `cpt-shopseq-actor-data-scientist`

**Success Scenarios**:
- The ranked next events with probabilities, the shopper-type belief, the forecasts two and three steps ahead, and the most likely continuations are printed.

**Error Scenarios**:
- Empty prefix or unknown event name: rejected with the list of valid names.
- Prefix already ending with `leave`: reported as an ended session whose next event is `leave` with certainty.

**Steps**:
1. [x] - `p1` - Data scientist runs `shopseq predict --events <names>`, or a consuming application calls `predict_proba` - `inst-request-prediction`
2. [x] - `p1` - Encode the names through the catalog; **IF** the prefix is empty or contains an unknown name **RETURN** error listing the valid names - `inst-validate-prefix`
3. [x] - `p1` - Load the saved models; **IF** none are saved, train the default models first - `inst-load-models`
4. [x] - `p1` - Algorithm: compute next-event probabilities and the top-3 events using `cpt-shopseq-algo-models-posterior-predict` - `inst-predict-next`
5. [x] - `p1` - Algorithm: compute the shopper-type belief, the forecasts two and three steps ahead and the most likely continuations using `cpt-shopseq-algo-models-forecast` - `inst-predict-extras`
6. [x] - `p1` - **RETURN** ranked events with probabilities, belief, forecasts and continuations - `inst-return-prediction`

## 3. Processes / Business Logic (CDSL)

Internal system functions and procedures that do not interact with actors directly. Examples: database layer operations, authorization logic, middleware, validation routines, library functions, background jobs. These are reusable building blocks called by Actor Flows or other processes.

### Fit the Count Baselines

- [x] `p1` - **ID**: `cpt-shopseq-algo-models-fit-baselines`

**Input**: Training event sequences (no labels)

**Output**: Fitted most-frequent, first-order Markov and n-gram count tables

**Steps**:
1. [x] - `p1` - Most-frequent: **FOR EACH** horizon up to three, count the event that occurs that many steps after every prefix (`leave` once the session has ended) and normalise - `inst-fit-most-frequent`
2. [x] - `p1` - First-order Markov: count transitions between consecutive events, add `alpha = 0.5` to every cell, normalise each row; the `leave` row stays in `leave` - `inst-fit-markov`
3. [x] - `p1` - n-gram: **FOR EACH** context length from 0 to the maximum, count the next event after every context, where a context is the last events of the prefix preceded by a session-start symbol - `inst-fit-ngram-counts`

### Back-off n-gram Prediction and Selection

- [x] `p2` - **ID**: `cpt-shopseq-algo-models-ngram-backoff`

**Input**: n-gram count tables, a prefix; for selection, validation sequences

**Output**: Next-event probabilities; for selection, the context length with the lowest validation log-loss

**Steps**:
1. [x] - `p1` - Start from the uniform distribution; **FOR EACH** context length from 0 up to the model's length, **IF** the context was seen in training, blend counts with the current estimate as `(counts + beta * estimate) / (total + beta)` with `beta = 2`, otherwise stop - `inst-backoff-blend`
2. [x] - `p1` - **FOR EACH** candidate context length from 1 to 6, fit on training sequences, compute mean validation log-loss, and **RETURN** the length with the lowest value - `inst-select-context`

### Fit the Latent-Segment Mixture by Expectation-Maximisation

- [x] `p1` - **ID**: `cpt-shopseq-algo-models-em-fit`

**Input**: Training event sequences (no labels), number of types K, restarts, smoothing `alpha = 0.5`, seeded random generator

**Output**: Type priors, start distributions and transition tables of the best restart

**Steps**:
1. [x] - `p1` - Reduce each session to sufficient statistics: its first event and its 7x7 matrix of transition counts - `inst-sufficient-stats`
2. [x] - `p1` - **FOR EACH** restart: initialise every session's type responsibilities from a flat Dirichlet draw - `inst-init-responsibilities`
3. [x] - `p1` - M-step: priors are mean responsibilities; start distributions and transition rows are responsibility-weighted counts plus `alpha`, normalised; `leave` rows stay in `leave` - `inst-m-step`
4. [x] - `p1` - E-step: each session's log-likelihood under every type, normalised in log space into responsibilities; the objective is the total log-likelihood - `inst-e-step`
5. [x] - `p1` - Repeat M-step and E-step until the relative objective change is below 1e-6 or 500 iterations; keep the restart with the highest objective and order its types by decreasing prior - `inst-converge`

### Select the Number of Shopper Types

- [x] `p1` - **ID**: `cpt-shopseq-algo-models-select-types`

**Input**: Training and validation event sequences, candidate type counts 1 to 6

**Output**: Selected mixture and the selection table (validation log-loss and standard error per K)

**Steps**:
1. [x] - `p1` - **FOR EACH** candidate K: fit the mixture with `cpt-shopseq-algo-models-em-fit` on training sequences - `inst-fit-candidates`
2. [x] - `p1` - Compute each candidate's mean next-event log-loss on validation sequences, keeping per-session sums so that differences between candidates can be paired by session - `inst-validation-loss`
3. [x] - `p1` - **RETURN** the smallest K whose validation log-loss exceeds the best by at most one standard error of the paired per-session difference - `inst-one-se-rule`

### Posterior and Next-Event Prediction

- [x] `p1` - **ID**: `cpt-shopseq-algo-models-posterior-predict`

**Input**: Type priors, start distributions, transition tables (learned, or the true parameters for the oracle), a prefix

**Output**: Posterior over types and next-event probabilities

**Steps**:
1. [x] - `p1` - **IF** the prefix ends with `leave` **RETURN** `leave` with probability one - `inst-ended-session`
2. [x] - `p1` - Log-weight of every type: log prior plus log start probability of the first event plus the log transition probabilities of every observed transition - `inst-log-weights`
3. [x] - `p1` - Normalise the log-weights into the posterior over types; **IF** every type gives the prefix zero probability **RETURN** error (prefix impossible) - `inst-posterior`
4. [x] - `p1` - **RETURN** the posterior-weighted mix of every type's transition row for the last event - `inst-mix-rows`

### Multi-Step Forecast and Continuations

- [x] `p2` - **ID**: `cpt-shopseq-algo-models-forecast`

**Input**: A fitted model, a prefix, a horizon h of 1 to 3 or a continuation length

**Output**: Distribution of the event h steps ahead; the most likely continuations with probabilities

**Steps**:
1. [x] - `p1` - Markov-type models: replace each transition table by its h-th power (with `leave` absorbing) and mix rows with the posterior - `inst-power-forecast`
2. [x] - `p1` - Other models: sum, over every possible intermediate event path, the product of next-event probabilities along the path, treating `leave` as absorbing - `inst-enumerate-forecast`
3. [x] - `p1` - Continuations: enumerate every continuation of up to the requested length that stops at `leave`, score it by the product of next-event probabilities, and **RETURN** the k most likely - `inst-top-continuations`

## 4. States (CDSL)

Optional: Include when entities have explicit lifecycle states.

### Model Lifecycle

- [x] `p2` - **ID**: `cpt-shopseq-state-models-model-lifecycle`

**States**: UNFITTED, FITTED

**Initial State**: UNFITTED (the oracle starts FITTED because it is built from the true parameters)

**Transitions**:
1. [x] - `p1` - **FROM** UNFITTED **TO** FITTED **WHEN** `fit` completes on valid sequences or parameters are loaded from a saved file - `inst-to-fitted`
2. [x] - `p1` - **FROM** UNFITTED **TO** UNFITTED **WHEN** a prediction is requested; the request is rejected with an error - `inst-reject-unfitted`

## 5. Definitions of Done

Specific implementation tasks derived from flows/algorithms above.

### Common Model Interface

- [x] `p1` - **ID**: `cpt-shopseq-dod-models-interface`

The system **MUST** provide `NextEventModel` with `fit`, `predict_proba`, `predict_session`, `predict_batch`, `forecast`, `forecast_batch`, `top_continuations`, serialisation to JSON and the lifecycle check, plus `segment_posterior` on the mixture and the oracle; training methods accept event sequences only.

**Implements**:
- `cpt-shopseq-flow-models-predict-prefix`
- `cpt-shopseq-state-models-model-lifecycle`
- `cpt-shopseq-algo-models-forecast`

**Constraints**: `cpt-shopseq-constraint-numpy-only`

**Touches**:
- Entities: `NextEventModel`
- Module: `shopseq.models.base`

### Baselines and n-gram Reference

- [x] `p1` - **ID**: `cpt-shopseq-dod-models-baselines`

The system **MUST** provide the most-frequent and first-order Markov baselines and the back-off n-gram reference with its validation-based context selection.

**Implements**:
- `cpt-shopseq-algo-models-fit-baselines`
- `cpt-shopseq-algo-models-ngram-backoff`

**Constraints**: `cpt-shopseq-constraint-numpy-only`

**Touches**:
- Module: `shopseq.models.baselines`

### Latent-Segment Mixture

- [x] `p1` - **ID**: `cpt-shopseq-dod-models-mixture`

The system **MUST** fit the latent-segment Markov mixture by expectation-maximisation with restarts, select the number of types on validation sequences, and predict through the type posterior.

**Implements**:
- `cpt-shopseq-algo-models-em-fit`
- `cpt-shopseq-algo-models-select-types`
- `cpt-shopseq-algo-models-posterior-predict`

**Constraints**: `cpt-shopseq-constraint-numpy-only`

**Touches**:
- Module: `shopseq.models.mixture`

### Bayes-Optimal Oracle

- [x] `p1` - **ID**: `cpt-shopseq-dod-models-oracle`

The system **MUST** provide an oracle that predicts with the true generator parameters through the same posterior computation, without any fitting.

**Implements**:
- `cpt-shopseq-algo-models-posterior-predict`

**Constraints**: `cpt-shopseq-constraint-numpy-only`

**Touches**:
- Entities: `GeneratorParams`
- Module: `shopseq.models.oracle`

## 6. Acceptance Criteria

- [x] Every model returns non-negative probabilities that sum to one for every non-empty prefix.
- [x] A one-type mixture predicts the same next-event probabilities as the first-order Markov baseline with the same smoothing.
- [x] The oracle's predictions match empirical next-event frequencies of a large simulated sample for fixed prefixes.
- [x] Training results are unchanged when the hidden segment labels of the training sessions are shuffled.
- [x] Forecasts for horizon one equal next-event predictions; continuation probabilities never exceed one.
