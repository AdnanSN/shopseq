---
description: FEATURE spec for the shopseq session generator, covering the event catalog, ground-truth shopper segments, seeded session simulation and dataset files.
version: 1.0
---

# Feature: Session Generator

- [x] `p1` - **ID**: `cpt-shopseq-featstatus-generator`

<!-- toc -->

- [1. Feature Context](#1-feature-context)
  - [1.1 Overview](#11-overview)
  - [1.2 Purpose](#12-purpose)
  - [1.3 Actors](#13-actors)
  - [1.4 References](#14-references)
- [2. Actor Flows (CDSL)](#2-actor-flows-cdsl)
  - [Generate a Dataset](#generate-a-dataset)
- [3. Processes / Business Logic (CDSL)](#3-processes--business-logic-cdsl)
  - [Validate Behaviour Parameters](#validate-behaviour-parameters)
  - [Sample One Session](#sample-one-session)
  - [Write the Dataset](#write-the-dataset)
  - [Read the Dataset](#read-the-dataset)
- [4. States (CDSL)](#4-states-cdsl)
  - [Visitor Session State Machine](#visitor-session-state-machine)
- [5. Definitions of Done](#5-definitions-of-done)
  - [Event Catalog](#event-catalog)
  - [Session Simulator](#session-simulator)
  - [Dataset Files](#dataset-files)
- [6. Acceptance Criteria](#6-acceptance-criteria)

<!-- /toc -->

## 1. Feature Context

- [x] `p1` - `cpt-shopseq-feature-generator`

### 1.1 Overview

Defines the seven shop-session events and simulates visitor sessions from three hidden shopper segments (browser, comparer, buyer). Sessions, their hidden labels and the ground-truth parameters are written to files that every other feature reads.

### 1.2 Purpose

Gives the product a meaningful, reproducible dataset whose data-generating process is known exactly, which is what makes the Bayes-optimal ceiling computable.

**Requirements**: `cpt-shopseq-fr-event-catalog`, `cpt-shopseq-fr-session-generator`, `cpt-shopseq-fr-dataset-export`, `cpt-shopseq-nfr-lightweight`

**Principles**: `cpt-shopseq-principle-seeded-determinism`

**Event catalog** (codes in this order; `leave` is terminal):

| Code | Event | Description |
|------|-------|-------------|
| 0 | `home` | Opens the shop's home page. |
| 1 | `search` | Submits a search query and sees the results list. |
| 2 | `view` | Opens a product detail page. |
| 3 | `add_to_cart` | Adds the product being viewed to the shopping cart. |
| 4 | `cart` | Opens the shopping cart to review its contents. |
| 5 | `checkout` | Completes checkout and places an order. |
| 6 | `leave` | Leaves the site; the session ends. |

**Default shopper segments** (ground truth, hidden from models):

| Segment | Prior | Typical behaviour |
|---------|-------|-------------------|
| browser | 0.45 | Lands on the home page and wanders from product to product; rarely adds to the cart; leaves after a few pages. |
| comparer | 0.35 | Starts with a search and alternates between results and product pages; sometimes fills a cart but usually abandons it. |
| buyer | 0.20 | Searches, views a product, adds it to the cart, opens the cart and checks out; short, goal-directed sessions. |

### 1.3 Actors

| Actor | Role in Feature |
|-------|-----------------|
| `cpt-shopseq-actor-data-scientist` | Generates datasets with chosen sizes and seeds and inspects them. |
| `cpt-shopseq-actor-reviewer` | Reads the event catalog and the generated data files. |

### 1.4 References

- **PRD**: [PRD.md](../PRD.md)
- **Design**: [DESIGN.md](../DESIGN.md)
- **Dependencies**: None

## 2. Actor Flows (CDSL)

User-facing interactions that start with an actor (human or external system) and describe the end-to-end flow of a use case. Each flow has a triggering actor and shows how the system responds to actor actions.

**Use cases**: `cpt-shopseq-usecase-generate-data`

### Generate a Dataset

- [x] `p1` - **ID**: `cpt-shopseq-flow-generator-generate-dataset`

**Actor**: `cpt-shopseq-actor-data-scientist`

**Success Scenarios**:
- The output folder contains `train.jsonl`, `valid.jsonl`, `test.jsonl` and `params.json`; rerunning with the same settings reproduces identical files.

**Error Scenarios**:
- Invalid behaviour parameters: generation stops with an error naming the segment and event.
- Non-positive split size: the command is rejected before any file is written.

**Steps**:
1. [x] - `p1` - Data scientist runs `shopseq generate` with split sizes, a seed and an output folder - `inst-run-generate`
2. [x] - `p1` - Algorithm: validate the behaviour parameters using `cpt-shopseq-algo-generator-validate-params` - `inst-validate-params`
3. [x] - `p1` - Spawn independent child seeds for the train, validation and test splits from the root seed - `inst-spawn-seeds`
4. [x] - `p1` - **FOR EACH** split: simulate its sessions using `cpt-shopseq-algo-generator-sample-session` - `inst-generate-splits`
5. [x] - `p1` - Algorithm: write the splits and the ground truth using `cpt-shopseq-algo-generator-write-dataset` - `inst-write-files`
6. [x] - `p1` - **RETURN** a summary with session counts, mean session length and file paths - `inst-return-summary`

## 3. Processes / Business Logic (CDSL)

Internal system functions and procedures that do not interact with actors directly. Examples: database layer operations, authorization logic, middleware, validation routines, library functions, background jobs. These are reusable building blocks called by Actor Flows or other processes.

### Validate Behaviour Parameters

- [x] `p1` - **ID**: `cpt-shopseq-algo-generator-validate-params`

**Input**: `GeneratorParams` (segment priors, start distributions, transition rows keyed by event names)

**Output**: Dense arrays aligned with the catalog (priors, start matrix, transition tensor with `leave` absorbing), or an error naming the offending segment and event

**Steps**:
1. [x] - `p1` - **IF** a prior is not positive or the priors do not sum to one **RETURN** error naming the segment - `inst-check-priors`
2. [x] - `p1` - **FOR EACH** segment: **IF** the start distribution names an unknown event, is not a probability vector, or allows starting with `leave` **RETURN** error naming the segment - `inst-check-start`
3. [x] - `p1` - **FOR EACH** segment and non-terminal event: **IF** the transition row is missing, names an unknown event, is not a probability vector, or gives `leave` zero probability **RETURN** error naming segment and event - `inst-check-rows`
4. [x] - `p1` - **RETURN** the dense arrays, with the `leave` row of every segment set to stay in `leave` - `inst-return-arrays`

### Sample One Session

- [x] `p1` - **ID**: `cpt-shopseq-algo-generator-sample-session`

**Input**: Dense parameter arrays, dwell-time means per event, a seeded random generator, a session start time

**Output**: Hidden segment, event codes ending in `leave`, one timestamp per event

**Steps**:
1. [x] - `p1` - Draw the hidden segment from the segment priors - `inst-draw-segment`
2. [x] - `p1` - Run the visitor session state machine `cpt-shopseq-state-generator-visitor-session`, drawing events from the segment's start distribution and transition rows until `leave`; **IF** more than 10,000 events are drawn **RETURN** error (degenerate parameters) - `inst-run-session`
3. [x] - `p1` - Draw the dwell time after each event from an exponential distribution whose mean depends only on the event type, and accumulate timestamps from the start time - `inst-draw-timestamps`
4. [x] - `p1` - **RETURN** segment, event codes and timestamps - `inst-return-session`

### Write the Dataset

- [x] `p2` - **ID**: `cpt-shopseq-algo-generator-write-dataset`

**Input**: Sessions per split, `GeneratorParams`, root seed, output folder

**Output**: Paths of the written files

**Steps**:
1. [x] - `p1` - **FOR EACH** split: write one JSON object per session (identifier, hidden segment, time-ordered events with ISO-8601 timestamps) per line of `<split>.jsonl` - `inst-write-splits`
2. [x] - `p1` - Write `params.json` with the format version, catalog, segment parameters, dwell-time means and root seed - `inst-write-params`
3. [x] - `p1` - **RETURN** the written file paths - `inst-return-paths`

### Read the Dataset

- [x] `p2` - **ID**: `cpt-shopseq-algo-generator-read-dataset`

**Input**: Dataset folder

**Output**: Sessions per split and the ground-truth `GeneratorParams`

**Steps**:
1. [x] - `p1` - Read `params.json`; **IF** its format version is not supported **RETURN** error - `inst-check-version`
2. [x] - `p1` - **FOR EACH** line of each split file: decode the session, encode event names through the catalog, and **IF** a name is unknown or the session does not end with exactly one `leave` **RETURN** error naming the session - `inst-parse-sessions`
3. [x] - `p1` - **RETURN** sessions per split and the parameters - `inst-return-dataset`

## 4. States (CDSL)

Optional: Include when entities have explicit lifecycle states.

### Visitor Session State Machine

- [x] `p2` - **ID**: `cpt-shopseq-state-generator-visitor-session`

**States**: NEW, ACTIVE, ENDED

**Initial State**: NEW

**Transitions**:
1. [x] - `p1` - **FROM** NEW **TO** ACTIVE **WHEN** the first event is drawn from the segment's start distribution - `inst-to-active`
2. [x] - `p1` - **FROM** ACTIVE **TO** ENDED **WHEN** the event drawn from the current event's transition row is `leave`; any other drawn event keeps the session ACTIVE - `inst-to-ended`

## 5. Definitions of Done

Specific implementation tasks derived from flows/algorithms above.

### Event Catalog

- [x] `p1` - **ID**: `cpt-shopseq-dod-generator-event-catalog`

The system **MUST** provide the seven-event catalog with codes, names and descriptions, and encoding and decoding functions that reject unknown names with a message listing the valid ones.

**Implements**:
- `cpt-shopseq-algo-generator-read-dataset`

**Constraints**: `cpt-shopseq-constraint-fixed-catalog`

**Touches**:
- Entities: `Event`
- Module: `shopseq.events`

### Session Simulator

- [x] `p1` - **ID**: `cpt-shopseq-dod-generator-simulator`

The system **MUST** validate behaviour parameters and simulate sessions reproducibly from a seed, with timestamps independent of the hidden segment.

**Implements**:
- `cpt-shopseq-flow-generator-generate-dataset`
- `cpt-shopseq-algo-generator-validate-params`
- `cpt-shopseq-algo-generator-sample-session`
- `cpt-shopseq-state-generator-visitor-session`

**Constraints**: `cpt-shopseq-constraint-fixed-catalog`

**Touches**:
- Entities: `SegmentProfile`, `GeneratorParams`
- Module: `shopseq.generator`

### Dataset Files

- [x] `p2` - **ID**: `cpt-shopseq-dod-generator-dataset-files`

The system **MUST** write and read the split files and the parameter file defined by `cpt-shopseq-contract-session-dataset`, keeping the hidden segment in its own field.

**Implements**:
- `cpt-shopseq-algo-generator-write-dataset`
- `cpt-shopseq-algo-generator-read-dataset`

**Constraints**: `cpt-shopseq-constraint-fixed-catalog`

**Touches**:
- Entities: `Session`
- Module: `shopseq.data`

## 6. Acceptance Criteria

- [x] Every generated session ends with exactly one `leave`, and the same seed yields identical sessions.
- [x] Empirical start and transition frequencies of a large simulated sample match the configured probabilities within sampling error.
- [x] Invalid parameters are rejected with a message naming the segment and the event.
- [x] Writing and then reading a dataset returns identical sessions and parameters.
