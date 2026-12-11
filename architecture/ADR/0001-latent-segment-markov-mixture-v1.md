---
status: accepted
date: 2026-12-11
description: Decision to predict next shop-session events with a mixture of first-order Markov chains over latent shopper segments, fitted by expectation-maximisation.
---

# ADR-0001: Predict next events with a latent-segment Markov mixture fitted by EM

**ID**: `cpt-shopseq-adr-latent-segment-mixture`

<!-- toc -->

- [Context and Problem Statement](#context-and-problem-statement)
- [Decision Drivers](#decision-drivers)
- [Considered Options](#considered-options)
- [Decision Outcome](#decision-outcome)
  - [Consequences](#consequences)
  - [Confirmation](#confirmation)
- [Pros and Cons of the Options](#pros-and-cons-of-the-options)
  - [Latent-segment Markov mixture fitted by expectation-maximisation](#latent-segment-markov-mixture-fitted-by-expectation-maximisation)
  - [Higher-order n-gram model with interpolated back-off](#higher-order-n-gram-model-with-interpolated-back-off)
  - [Recurrent neural network (GRU) next-event classifier](#recurrent-neural-network-gru-next-event-classifier)
  - [Hidden Markov model whose latent intent may change at every step](#hidden-markov-model-whose-latent-intent-may-change-at-every-step)
- [More Information](#more-information)
- [Traceability](#traceability)

<!-- /toc -->

## Context and Problem Statement

The product must predict the next event of an online-shop session from the events observed so far (`cpt-shopseq-fr-next-event-prediction`), learning only from unlabelled sessions (`cpt-shopseq-fr-model-training`). Visitors differ in intent (window shopping, comparing products, buying), and intent is never observed: the same last event, for example `view`, is followed by different actions depending on who the visitor is. Which model family should turn a session prefix into next-event probabilities so that accuracy approaches the best achievable, while staying small, fast, interpretable and installable with NumPy alone?

## Decision Drivers

* Accuracy close to the Bayes-optimal ceiling, measured by top-1 and top-3 accuracy and log-loss.
* Must learn from unlabelled sessions and must expose a belief over shopper types (`cpt-shopseq-fr-segment-inference`).
* Data efficiency: sessions are short (median about six events) over a seven-event vocabulary, and training sets may be small.
* Interpretability: reviewers should be able to read what each learned shopper type does.
* Lightweight installation (`cpt-shopseq-nfr-lightweight`) and fast, deterministic training and inference (`cpt-shopseq-nfr-runtime`, `cpt-shopseq-nfr-reproducibility`).
* Supports multi-step forecasts (`cpt-shopseq-fr-multi-step-forecast`) without simulation.

## Considered Options

* Latent-segment Markov mixture (mixture of first-order Markov chains) fitted by expectation-maximisation
* Higher-order n-gram model with interpolated back-off
* Recurrent neural network (GRU) next-event classifier
* Hidden Markov model whose latent intent may change at every step

## Decision Outcome

Chosen option: "Latent-segment Markov mixture fitted by expectation-maximisation", because it is the only option that combines persistent per-session intent with local event dynamics in a few hundred parameters, learns without labels, gives an exact posterior over shopper types for every prefix, gives exact multi-step forecasts by matrix powers, and needs nothing beyond NumPy. The number of shopper types is not assumed: it is chosen on validation sessions.

### Consequences

* Good, because the session history is summarised by a posterior over shopper types that sharpens as evidence accumulates, which is exactly the information a last-event model discards.
* Good, because each learned type is a readable transition table, and its agreement with the hidden segments can be measured.
* Good, because training is a few seconds on a laptop and a prediction is a handful of vector operations.
* Bad, because the model assumes intent is constant within a session and that, given intent, only the last event matters; behaviour that violates this (intent switching, longer-range habits) is not captured.
* Bad, because the default simulator follows the same structure, so the model is well specified on it and its benchmark result is optimistic for real data; the n-gram reference baseline and the learning curve are kept to make this visible.
* Neutral, because expectation-maximisation finds local optima; several random restarts are required and the best training likelihood is kept.

### Confirmation

The benchmark (`cpt-shopseq-fr-bayes-ceiling`, `cpt-shopseq-fr-diagnostics`) confirms the decision when the mixture closes at least 90% of the top-1 gap between the first-order Markov baseline and the Bayes-optimal ceiling, beats the n-gram reference baseline with a paired confidence interval excluding zero, and its learned types align with the hidden segments. Automated tests check that a one-type mixture reproduces the first-order Markov baseline.

## Pros and Cons of the Options

### Latent-segment Markov mixture fitted by expectation-maximisation

Each session belongs to one of K latent shopper types; each type has its own start distribution and first-order transition table. Parameters are learned by expectation-maximisation with additive smoothing; K is chosen by validation log-loss.

* Good, because it models persistent intent explicitly and infers it from the whole history.
* Good, because the parameter count grows linearly with K, so it reaches its best accuracy with little data.
* Good, because it gives interpretable types, exact posteriors, and exact multi-step forecasts.
* Bad, because it cannot represent intent that changes within a session.

### Higher-order n-gram model with interpolated back-off

Predicts from the last n events with counts smoothed toward shorter contexts.

* Good, because it makes no assumption about latent intent and is simple to implement.
* Bad, because intent revealed early in the session is lost once it leaves the context window.
* Bad, because the number of contexts grows exponentially with n, so it needs much more data to approach the ceiling.
* Neutral, because it is a useful stronger reference baseline, which is how the product uses it.

### Recurrent neural network (GRU) next-event classifier

A small recurrent network reads the prefix and outputs a softmax over events.

* Good, because it can represent arbitrary history dependence, including intent switching.
* Bad, because it adds a deep-learning framework dependency, conflicting with lightweight installation.
* Bad, because it needs more data and tuning, is harder to make bit-reproducible on CPU, and gives no explicit shopper-type belief.

### Hidden Markov model whose latent intent may change at every step

Latent intent follows its own Markov chain and emits events.

* Good, because it generalises the chosen model to intent that drifts within a session.
* Bad, because it has more parameters and weaker identifiability, so it needs more data for the same accuracy.
* Bad, because the default behaviour being modelled has no evidence of within-session switching, so the extra flexibility buys nothing measurable.

## More Information

The prototype run before this decision (20,000 training and 10,000 test sessions) gave top-1 accuracy of 48% for the most-common-event baseline, 54% for the first-order Markov baseline, 59% for a back-off n-gram with six events of context, 60.6% for the mixture, and 60.6% for the Bayes-optimal oracle. Final figures are produced by the benchmark and published in the results report.

## Traceability

- **PRD**: [PRD.md](../PRD.md)
- **DESIGN**: [DESIGN.md](../DESIGN.md)

This decision directly addresses the following requirements or design elements:

* `cpt-shopseq-fr-next-event-prediction` — the mixture's posterior-weighted transition rows are the next-event probabilities.
* `cpt-shopseq-fr-model-training` — expectation-maximisation needs no labels; the number of types is chosen on validation sessions.
* `cpt-shopseq-fr-segment-inference` — the posterior over latent types is the shopper-segment belief.
* `cpt-shopseq-fr-multi-step-forecast` — multi-step probabilities follow from powers of each type's transition table.
* `cpt-shopseq-nfr-lightweight` — implemented with NumPy only.
* `cpt-shopseq-usecase-predict-next` — determines what the prediction command returns.
