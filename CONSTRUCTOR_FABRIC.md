# How Constructor Fabric was used

[Constructor Fabric](https://github.com/constructorfabric) provides **Constructor Studio** (the `cfs` command) and
kits of artifact templates, rules and checklists. This project uses Studio with the **SDLC kit** to carry the work from
requirements to code. Every requirement, design element and algorithm step has an ID. Each step is either traced
into the code by a marker or flagged by the validator.

## Setup

```bash
uv tool install git+https://github.com/constructorfabric/studio.git     # constructor-studio 1.8.1.dev14
cfs init --project-name shop-next-event --yes                           # installs the SDLC kit v1.2.1 into .cf-studio/
cfs generate-agents --agent claude -y                                   # skills and agents for the coding agent
```

[`.cf-studio/config/artifacts.toml`](.cf-studio/config/artifacts.toml) registers the system (`shopseq`), its artifacts
and the code tree (`src/shopseq`, Python, `#` comments). `AGENTS.md` and `CLAUDE.md` are Studio's entry points for AI
coding agents. Claude Code was the coding agent for this project.

## The artifact chain

Each layer references IDs from the layer above, and `cfs validate` checks the links in both directions.

| Artifact | What it fixed before any code existed |
| :--- | :--- |
| [PRD](architecture/PRD.md) | Users, goals and 14 functional plus 4 non-functional requirements (`cpt-shopseq-fr-*`, `cpt-shopseq-nfr-*`), use cases, interfaces, and acceptance criteria such as "close at least 90% of the gap to the ceiling". |
| [ADR-0001](architecture/ADR/0001-latent-segment-markov-mixture-v1.md) | The model choice: a latent-segment Markov mixture over a back-off n-gram, a GRU classifier and a hidden Markov model whose intent can change at every step, and the consequences, including that the benchmark flatters a model built like the generator. |
| [ADR-0002](architecture/ADR/0002-evaluation-protocol-v1.md) | The evaluation protocol: session-level paired bootstrap, the Bayes-optimal ceiling, gap closure, validation-only model selection. |
| [DESIGN](architecture/DESIGN.md) | 10 components, 4 principles (for example "segment labels are for evaluation only"), 3 constraints, data contracts. |
| [DECOMPOSITION](architecture/DECOMPOSITION.md) | Three features (generator, models, benchmark), each listing the requirements and components it covers. |
| [FEATURE specs](architecture/features/) | Flows, algorithms, state machines and definitions of done in CDSL: numbered steps, each with an `inst-*` ID. |

In total there are 95 IDs: 15 algorithms, 12 definitions of done, 10 components, 5 flows and 3 state machines, among
others.

## From specs to code

Each FEATURE step is implemented inside a marked block, so the validator can match spec and code. For example, the
models FEATURE specifies how the number of shopper types is chosen:

> 3. [x] - `p1` - **RETURN** the smallest K whose validation log-loss exceeds the best by at most one standard error
> of the paired per-session difference - `inst-one-se-rule`

and [`src/shopseq/models/mixture.py`](src/shopseq/models/mixture.py) implements that step inside the matching markers
(abridged):

```python
# @cpt-algo:cpt-shopseq-algo-models-select-types:p1
def _fit(self, train: list[np.ndarray], valid: list[np.ndarray] | None) -> None:
    ...
    # @cpt-begin:cpt-shopseq-algo-models-select-types:p1:inst-one-se-rule
    best = min(mean_loss, key=lambda types: (mean_loss[types], types))
    ...
    for types in sorted(results):
        difference = losses[types] - losses[best]
        excess = float(difference.sum() / per_session_counts.sum())
        standard_error = _ratio_standard_error(difference, per_session_counts)
        if selected is None and excess <= standard_error:
            selected = types
    ...
    # @cpt-end:cpt-shopseq-algo-models-select-types:p1:inst-one-se-rule
```

Checkboxes record status. A step's `[x]` means its code exists, and the validator enforces that both ways: code for an
unchecked step is an error, and so is a checked step without code. Status also has to agree up the chain, from FEATURE
step to feature, to DECOMPOSITION entry, to the PRD and DESIGN IDs it covers. After implementation, all 128 checkboxes in
the FEATURE specs were ticked and the status was cascaded upward. Only then did validation pass.

Final state:

| Check | Result |
| :--- | :--- |
| `cfs validate` (8 artifacts, 11 code files) | 0 errors |
| `cfs validate-code` | passes |
| `cfs spec-coverage` | 11 of 14 source files carry markers (only the package `__init__.py` and `__main__.py` files have none); 31% of source lines lie inside spec markers; thresholds met |
| `cfs map` | 40 implementation links from code to FEATURE IDs; no unresolved IDs in this project's files (the 61 that `cfs map` reports are in Studio's own bundled docs under `.cf-studio/`) |

All 36 remaining warnings come from one rule, `toc-heading-duplicate`. The DESIGN template requires four sub-headings
("Why this component exists", "Responsibility scope", "Responsibility boundaries", "Related components (by ID)")
under each of the 10 components. Making them unique broke the template's required-heading check, so they stay.

## What the gates caught

Deterministic validation found real problems, each fixed at the source:

- **PRD**: missing frontmatter description, a heading that skipped a level, and a duplicated heading.
- **DESIGN**: renaming those repeated sub-headings raised `heading-missing` errors, because required headings must
  match the template exactly. The change was reverted.
- **DECOMPOSITION**: three references to sequence diagrams carried task checkboxes, but sequences are not trackable
  tasks (`ref-task-def-no-task`). The checkboxes were removed.
- **FEATURE (benchmark)**: two sections shared the heading "Diagnostics" (`toc-heading-duplicate`). One was renamed.
- **Code**: scope markers were repeated within a file (`marker-dup-scope`, 3 errors in two files). Then 27 `code-task-unchecked`
  errors appeared because the code existed while its steps were still `[ ]`. They cleared once the status was
  updated through the chain.

## Specs kept in step with the code and the results

The specs were edited whenever implementation or results showed them to be wrong or vague, and were revalidated
each time:

- **EM tolerance.** The DESIGN first said 1e-8. On the benchmark data a tolerance of 1e-7 already took 20.5 s to fit,
  against 7.2 s at 1e-6, without changing any reported digit. The DESIGN and the models FEATURE now specify 1e-6.
- **Choosing K.** During implementation the selection rule became a *paired* one-standard-error rule: the standard
  error of the per-session log-loss difference between each candidate and the best. All candidates are scored on the
  same validation sessions, so pairing removes the shared noise. The models FEATURE now states the rule exactly.
- **No ceiling per segment.** An early report showed "always guess `view`" beating the per-segment "ceiling" on
  browser sessions. In the final report it is right 61.3% of the time there, more than the Bayes-optimal oracle's
  59.5%. Choosing sessions by their hidden label uses information no model has, so the overall ceiling does not bound
  a slice. The report now shows the oracle's accuracy per segment instead, and the benchmark FEATURE step
  `inst-by-segment` explains why.
- **Learning curve on expected accuracy.** The curve plots expected rather than 0/1 accuracy, so it reflects training
  data rather than test noise (FEATURE output updated).
- **Quick mode.** The PRD said `--quick` skips the learning curve and labels the report as a quick run. A check against
  the PRD found the code did neither, and the code was changed to match.
- **Intervals everywhere.** The PRD requires a 95% interval on every test-set accuracy figure, and the DESIGN's metrics
  contract on every metric. A review of the report against both found bare numbers: the per-position ceiling, the
  mixture's per-position lead over the Markov chain, and the segment-recovery rate. All three now carry intervals,
  and the benchmark FEATURE step `inst-by-position` says how they are computed.
- **Worked examples.** The PRD asks the report to show predictions judged correct or incorrect on real test sessions.
  The aggregate tables did not, so a step (`inst-worked-examples`) was added to the benchmark FEATURE, then
  implemented. The report now scores one short session per segment, step by step.

## What was not used, and why

Studio also installs guided authoring and review workflows as agent skills (`cf-sdlc-doc-prd`, `cf-sdlc-implement`,
the semantic reviewer agents, ...). These were not run end to end. Each workflow is a long multi-step protocol, and
for a project this size it was more practical to:

1. write each artifact directly from the kit's template, rules and example;
2. review the PRD against the kit's checklist by hand;
3. let the deterministic gates (`cfs validate`, `validate-code`, `spec-coverage`) enforce structure and traceability
   after every change.

To repeat the checks:

```bash
cfs validate
cfs validate-code
cfs spec-coverage
cfs map --out map.html    # interactive map of docs, IDs and code
```

On Windows, set `PYTHONUTF8=1` first. Otherwise `cfs` can fail to print its Unicode output to the console.
