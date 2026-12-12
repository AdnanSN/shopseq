# shopseq: predicting the next events of an online-shop session

`shopseq` predicts what a visitor to an online shop will do next (view a product, search, add to cart, check out,
leave), given the events of their session so far. The repository contains:

- **a generator** that simulates realistic, timestamped shop sessions from three hidden shopper segments;
- **a prediction model**, a mixture of Markov chains that infers the visitor's hidden shopper type from the session so
  far, learned without labels;
- **baselines and a ceiling**: always guessing the most common event, a first-order Markov chain, a back-off n-gram,
  and a Bayes-optimal oracle that knows the generator's true parameters;
- **a benchmark** that scores every prediction as correct or incorrect, attaches a 95% confidence interval to every
  accuracy and log-loss figure, and reports how close each model gets to the best accuracy any model could reach;
- **the design documents** (PRD, ADRs, DESIGN, DECOMPOSITION, FEATURE specs) written and validated with
  [Constructor Fabric](https://github.com/constructorfabric). [CONSTRUCTOR_FABRIC.md](CONSTRUCTOR_FABRIC.md) explains how.

## Results

From [`results/REPORT.md`](results/REPORT.md) (20,000 training and 20,000 test sessions, 135,245 scored predictions,
95% session-level bootstrap intervals with 2,000 replicates):

| Model | Top-1 accuracy | Top-3 accuracy | Log-loss |
| :--- | ---: | ---: | ---: |
| Always the most common event (`view`) | 48.3% [48.0, 48.6] | 82.5% [82.2, 82.8] | 1.488 [1.482, 1.494] |
| First-order Markov chain | 54.0% [53.8, 54.3] | 87.1% [86.9, 87.3] | 1.183 [1.179, 1.187] |
| Back-off n-gram (up to 5 previous events) | 59.5% [59.2, 59.7] | 91.2% [91.0, 91.3] | 1.087 [1.082, 1.092] |
| **Latent-segment Markov mixture (proposed)** | **60.5% [60.2, 60.7]** | **91.6% [91.5, 91.8]** | **1.061 [1.057, 1.066]** |
| Bayes-optimal oracle (true generator parameters) | 60.5% [60.2, 60.7] | 91.6% [91.5, 91.8] | 1.061 [1.056, 1.065] |

- **It beats both required baselines.** The paired improvement over the Markov chain is +6.45 percentage points top-1
  [+6.18, +6.73] and +4.52 pp top-3 [+4.35, +4.70]; over the most-common-event baseline, +12.15 pp [+11.85, +12.47]
  and +9.11 pp [+8.82, +9.40]. Every interval excludes zero.
- **It reaches the ceiling.** Because the generator is known, the best achievable top-1 accuracy on these test
  prefixes can be computed exactly: 60.5%. The proposed model closes 100.0% [99.8, 100.2] of the gap between the
  Markov baseline and that ceiling. Its expected accuracy is 0.002 pp below the ceiling, and its top-1 and top-3
  accuracy are statistically indistinguishable from the oracle's (its log-loss is 0.0003 worse).
- **It learns the hidden structure without labels.** It picks K = 3 shopper types on validation data, and assigns
  90.0% of test sessions to the right segment, the same rate as the oracle.
- **The gain comes from history.** After one event every model makes the same prediction. After ten events the
  mixture leads the Markov chain by 11.2 pp [9.6, 12.8], because each event is evidence about the visitor's type.

![Top-1 accuracy by position in the session](results/figures/accuracy_by_position.png)

The report opens with three test sessions scored step by step, to show what "correct" means in practice. It also
covers accuracy by hidden segment, forecasts 2 and 3 steps ahead, segment recovery, model-selection evidence and a
learning curve, plus a section on how to read these results fairly. The model shares the generator's
structure, so reaching the ceiling here is not a claim about real data.

## Quick start

Requires Python 3.10 or newer. The only runtime dependencies are NumPy and Matplotlib.

```bash
git clone https://github.com/AdnanSN/shopseq.git
cd shopseq
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Then:

```bash
shopseq benchmark --quick          # smoke test of the whole pipeline (a few seconds)
shopseq benchmark                  # the full benchmark: rewrites results/ (under 2 minutes)
shopseq predict --events "search,view,add_to_cart"
shopseq demo                       # replay test sessions: predictions, hits and misses
python -m pytest                   # 86 tests, about 10 seconds
```

The tests cover 95% of the source lines (`coverage run --source=src/shopseq -m pytest`, then `coverage report`).

`shopseq benchmark` is deterministic: two runs with the same seed and library versions (recorded in
`results/run_info.json`) write byte-identical `metrics.json`, `REPORT.md`, figures and model files. Newer libraries
give the same numbers: a fresh clone installed with NumPy 2.5.5 and Matplotlib 3.11.2 (the committed results used
1.26.4 and 3.9.2) reproduced `metrics.json` and `REPORT.md` byte for byte. Only the figures' rendering and the last
digits of two model files (relative differences below 1e-11) changed. `predict` and `demo` use the models saved in `results/models`.

### Example: `shopseq predict`

```text
$ shopseq predict --events "search,view,view,add_to_cart"
Prefix: search > view > view > add_to_cart
Model:  Latent-segment Markov mixture (K=3 shopper types), trained on 20,000 sessions

Next event       probability
  cart            0.496  ###############
  search          0.170  #####
  view            0.170  #####
  checkout        0.087  ###
  leave           0.072  ##
  home            0.005
  add_to_cart     0.000
Top-3: cart, search, view   (first-order Markov: cart, view, search)

Shopper-type belief
  type 1 (~browser)      44% of visitors,  6.5 events, checks out in  0.2% of sessions   belief 0.045
  type 2 (~comparer)     35% of visitors, 10.6 events, checks out in  5.4% of sessions   belief 0.376
  type 3 (~buyer)        21% of visitors,  5.9 events, checks out in 71.5% of sessions   belief 0.579

2 steps ahead: checkout 0.347, leave 0.273, view 0.226
3 steps ahead: leave 0.634, view 0.153, search 0.106

Most likely continuations (up to 3 events)
  cart > checkout > leave                   0.326
  cart > leave                              0.089
  checkout > leave                          0.082
  search > view > search                    0.073
  leave                                     0.072
```

The numbers come from the models in `results/models`. Training on other data changes them.

### Working with your own data files

```bash
shopseq generate --out data --n-train 20000 --n-valid 5000 --n-test 20000 --seed 2026
shopseq train --data data --out results/models
shopseq evaluate --data data --models results/models --out results/evaluation
```

`generate` writes one JSON Lines file per split plus `params.json` (the generator's parameters and the seed).
[`data/sample/`](data/sample/) holds a small example written with
`shopseq generate --out data/sample --n-train 300 --n-valid 100 --n-test 100`. Each line is one session:

```json
{"session_id": "train-000001", "segment": "browser", "events": [{"ts": "2026-01-01T07:45:30.858Z", "event": "home"}, {"ts": "2026-01-01T07:45:42.951Z", "event": "view"}, {"ts": "2026-01-01T07:45:58.210Z", "event": "leave"}]}
```

The `segment` field is the hidden label. Models never read it; only the evaluation uses it, to slice results.

## The event domain

| Event | Meaning |
| :--- | :--- |
| `home` | Opens the shop's home page. |
| `search` | Submits a search query and sees the results list. |
| `view` | Opens a product detail page. |
| `add_to_cart` | Adds the product being viewed to the shopping cart. |
| `cart` | Opens the shopping cart to review its contents. |
| `checkout` | Completes checkout and places an order. |
| `leave` | Leaves the site; the session ends. |

Every session ends with exactly one `leave`. The generator draws a hidden segment for each session and then follows
that segment's own Markov chain. The time between events is exponential, with a mean that depends on the event type:

| Segment | Share | Behaviour |
| :--- | ---: | :--- |
| browser | 45% | Lands on the home page and wanders between products; rarely buys. |
| comparer | 35% | Searches and alternates between results and products; often abandons the cart. |
| buyer | 20% | Goal-directed: search, view, add to cart, check out. |

Because the segment is hidden, the best prediction depends on the whole session so far, not only the last event. That
gap is what the benchmark measures.

## How a prediction is judged

After every event that is followed by another, each model outputs a probability for each of the seven events.

- **Top-1 correct**: the most probable event is the one that actually happened next. **Top-3 correct**: the actual
  event is among the three most probable. Ties go to the earlier event in the catalogue.
- **Log-loss**: the average of −ln p(actual next event). It rewards calibrated probabilities.
- **Confidence intervals**: 95%, from a bootstrap that resamples whole test sessions, because predictions within a
  session are correlated. All models share the resampled sessions, so model differences get paired intervals.
  Per-position figures, where each session contributes at most one prediction, use Wilson or normal-approximation
  intervals instead.
- **Ceiling**: the oracle knows the true parameters, so for every prefix it gives the true next-event distribution.
  The best achievable expected top-1 accuracy is the mean of its largest probability. **Gap closure** places each
  model between the Markov baseline (0%) and that ceiling (100%).

The full protocol and its rationale are in [ADR-0002](architecture/ADR/0002-evaluation-protocol-v1.md).

## Repository layout

```text
src/shopseq/
  events.py        event catalogue
  generator.py     segment profiles, parameter validation, session simulator
  data.py          sessions, JSON Lines dataset files
  models/          baselines.py (most frequent, Markov, n-gram), mixture.py (EM, model selection), oracle.py
  evaluation.py    scoring, paired session bootstrap, diagnostics
  benchmark.py     end-to-end pipeline and model files
  report.py        metrics.json, figures, REPORT.md
  cli.py           the shopseq command
tests/             unit, statistical and end-to-end tests
results/           output of `shopseq benchmark`: REPORT.md, metrics.json, figures, trained models
data/sample/       a small generated dataset showing the file format
architecture/      PRD, ADRs, DESIGN, DECOMPOSITION and FEATURE specs (Constructor Fabric artifacts)
.cf-studio/        Constructor Studio configuration and the SDLC kit
```

## Design documents

| Document | What it settles |
| :--- | :--- |
| [PRD](architecture/PRD.md) | Users, goals, functional and non-functional requirements, acceptance criteria |
| [ADR-0001](architecture/ADR/0001-latent-segment-markov-mixture-v1.md) | Why a latent-segment Markov mixture, and the alternatives considered |
| [ADR-0002](architecture/ADR/0002-evaluation-protocol-v1.md) | The evaluation protocol: metrics, session bootstrap, ceiling, model selection |
| [DESIGN](architecture/DESIGN.md) | Architecture, components, data contracts, principles and constraints |
| [DECOMPOSITION](architecture/DECOMPOSITION.md) | The three features and how requirements map onto them |
| [FEATURE: generator](architecture/features/generator.md), [models](architecture/features/models.md), [benchmark](architecture/features/benchmark.md) | Step-by-step behaviour, traced into the code by `@cpt-*` markers |

## Limitations

- The data are synthetic and the proposed model has the same structure as the generator. The n-gram reference,
  which assumes no such structure, shows what a structure-agnostic model reaches: 84.3% [82.8, 85.8] of the gap.
- Visitors here never change intent mid-session, and behaviour does not drift over time. Real logs would need a
  model that allows both, and the ceiling would then have to be estimated rather than computed.
- Confidence intervals cover test-set sampling for one trained model. The learning curve shows variation across
  independent training sets separately.

## License

MIT, see [LICENSE](LICENSE). This covers the project's own code, documents and results. The Constructor Studio files
under `.cf-studio/` come from [Constructor Fabric](https://github.com/constructorfabric) and are not covered by it.
