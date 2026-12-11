---
status: accepted
date: 2026-12-11
description: Decision to evaluate next-event predictions with a paired session-level bootstrap and to anchor results to a Bayes-optimal oracle computed from the true generator.
---

# ADR-0002: Evaluate with a paired session-level bootstrap anchored to a Bayes-optimal oracle

**ID**: `cpt-shopseq-adr-evaluation-protocol`

<!-- toc -->

- [Context and Problem Statement](#context-and-problem-statement)
- [Decision Drivers](#decision-drivers)
- [Considered Options](#considered-options)
- [Decision Outcome](#decision-outcome)
  - [Consequences](#consequences)
  - [Confirmation](#confirmation)
- [Pros and Cons of the Options](#pros-and-cons-of-the-options)
  - [Paired session-level percentile bootstrap plus a Bayes-optimal oracle ceiling](#paired-session-level-percentile-bootstrap-plus-a-bayes-optimal-oracle-ceiling)
  - [Event-level binomial (normal-approximation) intervals](#event-level-binomial-normal-approximation-intervals)
  - [Repeated training and testing on fresh simulated datasets, reporting mean and spread](#repeated-training-and-testing-on-fresh-simulated-datasets-reporting-mean-and-spread)
  - [McNemar's test for each pair of models](#mcnemars-test-for-each-pair-of-models)
- [More Information](#more-information)
- [Traceability](#traceability)

<!-- /toc -->

## Context and Problem Statement

The benchmark must show that the model really predicts, attach 95% confidence intervals to every metric (`cpt-shopseq-fr-confidence-intervals`), compare models on the same test sessions, and say how close the model comes to the best possible accuracy (`cpt-shopseq-fr-bayes-ceiling`). Predictions are made after every event of a session, so the roughly 140,000 scored predictions are not independent: all predictions of one session share the same hidden shopper type. How should uncertainty be estimated and what should results be compared against?

## Decision Drivers

* Valid confidence intervals despite dependence between predictions of the same session.
* Model differences must be judged on the same sessions (paired), so that shared noise cancels.
* An absolute reference point, so that accuracy is interpretable without domain knowledge.
* One method for every metric (accuracies, log-loss, differences, gap-closure ratios) without per-metric formulas.
* Deterministic, seed-controlled results (`cpt-shopseq-nfr-reproducibility`) using NumPy only.

## Considered Options

* Paired session-level percentile bootstrap plus a Bayes-optimal oracle ceiling
* Event-level binomial (normal-approximation) intervals
* Repeated training and testing on fresh simulated datasets, reporting mean and spread
* McNemar's test for each pair of models

## Decision Outcome

Chosen option: "Paired session-level percentile bootstrap plus a Bayes-optimal oracle ceiling", because it is the only option that respects within-session dependence, yields intervals for any metric and any derived ratio from one mechanism, pairs all models on identical resamples, and anchors results to the best achievable accuracy. Training variability, which the bootstrap does not cover, is measured separately by repeating training on independent training sets in the learning curve.

### Consequences

* Good, because intervals stay honest when sessions contribute many correlated predictions.
* Good, because paired resampling gives tight intervals for differences between models and for the share of the baseline-to-ceiling gap a model closes.
* Good, because the oracle turns "54% versus 60%" into "the model reaches the ceiling", which is the most informative statement available.
* Bad, because the bootstrap measures test-set sampling noise only; it says nothing about variability from retraining.
* Bad, because a Bayes-optimal oracle exists only for simulated data; on real logs the product could report baselines and intervals but not the ceiling.
* Neutral, because percentile intervals can under-cover on small samples; with 20,000 test sessions this is negligible.

### Confirmation

Automated tests check the bootstrap on cases with a known answer and check that the oracle's next-event probabilities match empirical frequencies from a large simulation. The report states the resample count, the random seed, the interval method, and both the realised and the expected oracle accuracy.

## Pros and Cons of the Options

### Paired session-level percentile bootstrap plus a Bayes-optimal oracle ceiling

Resample whole test sessions with replacement (2,000 resamples), recompute every metric for every model on each resample, and take the 2.5th and 97.5th percentiles. The oracle predicts with the true generator parameters; its expected accuracy (mean of its highest predicted probability) is the ceiling.

* Good, because the resampling unit matches the unit of dependence.
* Good, because any statistic, including ratios, gets an interval.
* Bad, because it costs a few seconds of computation per run.

### Event-level binomial (normal-approximation) intervals

Treat every prediction as an independent trial.

* Good, because it is a closed-form calculation.
* Bad, because it ignores within-session dependence and understates uncertainty.
* Bad, because it gives no intervals for differences between models or for gap closure without further assumptions.

### Repeated training and testing on fresh simulated datasets, reporting mean and spread

Regenerate train and test data with new seeds many times.

* Good, because it captures training variability as well as test variability.
* Bad, because it costs a full retraining per repetition, and is only possible because the data is simulated.
* Neutral, because the product applies this idea where it matters most: repeated training sets in the learning curve.

### McNemar's test for each pair of models

Test whether two models' top-1 errors differ, using discordant predictions.

* Good, because it is a standard paired test for classifiers.
* Bad, because it still assumes independent predictions, yields a p-value rather than an effect size with an interval, and does not cover top-3 accuracy, log-loss or gap closure.

## More Information

The oracle is Bayes-optimal for next-event prediction because the simulator draws event timestamps independently of the shopper type; the event sequence therefore carries all information about the next event. For positions at which each session contributes at most one prediction (accuracy by position), predictions are independent and binomial Wilson intervals are used instead.

## Traceability

- **PRD**: [PRD.md](../PRD.md)
- **DESIGN**: [DESIGN.md](../DESIGN.md)

This decision directly addresses the following requirements or design elements:

* `cpt-shopseq-fr-confidence-intervals` — session-level paired bootstrap for every metric and difference.
* `cpt-shopseq-fr-bayes-ceiling` — the oracle built from the true generator defines the ceiling and gap closure.
* `cpt-shopseq-fr-accuracy-metrics` — defines how scored predictions are aggregated.
* `cpt-shopseq-fr-diagnostics` — repeated training sets in the learning curve measure training variability.
* `cpt-shopseq-nfr-reproducibility` — all resampling is driven by a recorded seed.
* `cpt-shopseq-usecase-run-benchmark` — determines what the benchmark report contains.
