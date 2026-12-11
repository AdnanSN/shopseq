"""Write ``metrics.json``, ``run_info.json``, the figures and ``REPORT.md``.

The report works on plain dictionaries (the metrics document), so it can be
re-rendered from a saved ``metrics.json`` without re-running anything.
Matplotlib is imported only inside the plotting functions.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .events import EVENT_NAMES

DISPLAY_NAMES: dict[str, str] = {
    "most_frequent": "Most frequent event",
    "markov": "First-order Markov",
    "ngram": "Back-off n-gram",
    "mixture": "Latent-segment mixture (proposed)",
    "oracle": "Bayes-optimal oracle",
}
SHORT_NAMES: dict[str, str] = {
    "most_frequent": "Most frequent",
    "markov": "Markov",
    "ngram": "n-gram",
    "mixture": "Mixture",
    "oracle": "Oracle",
}
# Colour follows the entity in every figure (validated categorical palette, fixed slot order).
SERIES_COLOURS: dict[str, str] = {
    "mixture": "#257de0",
    "markov": "#f47230",
    "ngram": "#00b894",
    "most_frequent": "#f2a600",
}
SERIES_MARKERS: dict[str, str] = {"mixture": "o", "markov": "s", "ngram": "^", "most_frequent": "D"}
REFERENCE_COLOUR = "#4d4d4d"
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"
FIGURE_DIR = "figures"

Progress = Callable[[str], None]


# ----------------------------------------------------------------- formatting
def rounded(value: Any, digits: int = 6) -> Any:
    """JSON-friendly copy with floats rounded, so the file is stable across runs."""
    if isinstance(value, Mapping):
        return {str(key): rounded(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(item, digits) for item in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):  # numpy scalar
        value = value.item()
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        result = round(value, digits)
        return 0.0 if result == 0 else result
    return value


def _digits(values: Sequence[float], base: int) -> int:
    """Enough decimals to show the estimate when it is tiny but not zero (up to six)."""
    estimate = abs(values[0])
    digits = base
    while 0 < estimate < 10 ** (-digits) and digits < 6:
        digits += 1
    return digits


def _fmt(value: float, digits: int, signed: bool = False) -> str:
    value = round(value, digits) + 0.0  # turns -0.0 into 0.0
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def _pct(value: float, digits: int = 1) -> str:
    return f"{100 * value:.{digits}f}%"


def _pct_ci(entry: Mapping[str, Any], digits: int = 1) -> str:
    low, high = entry["ci95"]
    return f"{100 * entry['estimate']:.{digits}f}% [{100 * low:.{digits}f}, {100 * high:.{digits}f}]"


def _pp_ci(entry: Mapping[str, Any], digits: int = 2) -> str:
    values = [100 * entry["estimate"], *(100 * bound for bound in entry["ci95"])]
    digits = _digits(values, digits)
    return f"{_fmt(values[0], digits, True)} pp [{_fmt(values[1], digits, True)}, {_fmt(values[2], digits, True)}]"


def _num_ci(entry: Mapping[str, Any], digits: int = 3, signed: bool = False) -> str:
    values = [entry["estimate"], *entry["ci95"]]
    digits = _digits(values, digits)
    return f"{_fmt(values[0], digits, signed)} [{_fmt(values[1], digits, signed)}, {_fmt(values[2], digits, signed)}]"


def _wilson(rate: float, trials: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson interval for a proportion observed over ``trials`` independent sessions."""
    if trials <= 0:
        return 0.0, 1.0
    centre = (rate + z * z / (2 * trials)) / (1 + z * z / trials)
    half = z * math.sqrt(rate * (1 - rate) / trials + z * z / (4 * trials * trials)) / (1 + z * z / trials)
    return max(0.0, centre - half), min(1.0, centre + half)


def _excludes_zero(entry: Mapping[str, Any]) -> bool:
    low, high = entry["ci95"]
    return low > 0 or high < 0


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(header) - 1)
    rule = ["---:" if a == "r" else ":---" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(rule) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


# -------------------------------------------------------------------- figures
def _style_axes(ax: Any, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=TEXT_PRIMARY, pad=10)
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY, fontsize=10)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=10)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)


def _new_figure() -> tuple[Any, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, ax = plt.subplots(figsize=(7.6, 4.4), dpi=150)
    return figure, ax


def _save(figure: Any, path: Path) -> Path:
    import matplotlib.pyplot as plt

    figure.tight_layout()
    figure.savefig(path, facecolor="white", metadata={"Software": None})
    plt.close(figure)
    return path


def _legend_below(ax: Any, ncol: int) -> None:
    handles, labels = ax.get_legend_handles_labels()
    # Series first in their fixed order, the neutral reference line last.
    order = sorted(range(len(labels)), key=lambda i: (labels[i].startswith(("Ceiling", "Best possible")), i))
    ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, fontsize=9,
              loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=ncol)


def _percent_axis(ax: Any) -> None:
    from matplotlib.ticker import PercentFormatter

    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))


def plot_by_position(metrics: Mapping[str, Any], path: Path) -> Path:
    rows = metrics["by_position"]
    x = [row["position"] for row in rows]
    figure, ax = _new_figure()
    for name in ("mixture", "markov", "ngram", "most_frequent"):
        estimates = [row["top1"][name]["estimate"] for row in rows]
        lows = [row["top1"][name]["ci95"][0] for row in rows]
        highs = [row["top1"][name]["ci95"][1] for row in rows]
        ax.fill_between(x, lows, highs, color=SERIES_COLOURS[name], alpha=0.15, linewidth=0)
        ax.plot(x, estimates, color=SERIES_COLOURS[name], marker=SERIES_MARKERS[name], markersize=5, linewidth=1.8,
                label=SHORT_NAMES[name])
    ax.plot(x, [row["ceiling"]["estimate"] for row in rows], color=REFERENCE_COLOUR, linestyle="--", linewidth=1.4,
            label="Ceiling (Bayes-optimal)")
    _style_axes(ax, "Events observed so far", "Top-1 accuracy", "Top-1 accuracy by position in the session (95% Wilson bands)")
    _percent_axis(ax)
    ax.set_xticks(x)
    _legend_below(ax, 5)
    return _save(figure, path)


def plot_horizons(metrics: Mapping[str, Any], path: Path) -> Path:
    rows = metrics["horizons"]
    x = [row["horizon"] for row in rows]
    figure, ax = _new_figure()
    for offset, name in zip((-0.06, -0.02, 0.02, 0.06), ("mixture", "markov", "ngram", "most_frequent")):
        estimates = [row["top1"][name]["estimate"] for row in rows]
        errors = [[e - row["top1"][name]["ci95"][0] for e, row in zip(estimates, rows)],
                  [row["top1"][name]["ci95"][1] - e for e, row in zip(estimates, rows)]]
        ax.errorbar([h + offset for h in x], estimates, yerr=errors, color=SERIES_COLOURS[name],
                    marker=SERIES_MARKERS[name], markersize=5, linewidth=1.8, capsize=3, elinewidth=1.2,
                    label=SHORT_NAMES[name])
    ax.plot(x, [row["ceiling_top1"]["estimate"] for row in rows], color=REFERENCE_COLOUR, linestyle="--",
            linewidth=1.4, label="Ceiling (Bayes-optimal)")
    _style_axes(ax, "Steps ahead", "Top-1 accuracy", "Forecasting further ahead: top-1 accuracy by horizon (95% intervals)")
    _percent_axis(ax)
    ax.set_xticks(x)
    _legend_below(ax, 5)
    return _save(figure, path)


def plot_identification(metrics: Mapping[str, Any], path: Path) -> Path:
    rows = metrics["segment_recovery"]["identification_by_position"]
    x = [row["position"] for row in rows]
    figure, ax = _new_figure()
    ax.fill_between(x, [row["mixture"]["ci95"][0] for row in rows], [row["mixture"]["ci95"][1] for row in rows],
                    color=SERIES_COLOURS["mixture"], alpha=0.15, linewidth=0)
    ax.plot(x, [row["mixture"]["estimate"] for row in rows], color=SERIES_COLOURS["mixture"], marker="o",
            markersize=5, linewidth=1.8, label="Mixture (learned types, no labels)")
    ax.plot(x, [row["oracle"]["estimate"] for row in rows], color=REFERENCE_COLOUR, linestyle="--", linewidth=1.4,
            label="Best possible (true parameters)")
    _style_axes(ax, "Events observed so far", "Most probable type = true segment",
                "How fast the model recognises the hidden shopper segment")
    _percent_axis(ax)
    ax.set_xticks(x)
    _legend_below(ax, 2)
    return _save(figure, path)


def plot_learning_curve(metrics: Mapping[str, Any], path: Path) -> Path:
    curve = metrics["learning_curve"]
    figure, ax = _new_figure()
    for name in ("mixture", "markov", "ngram"):
        rows = [row for row in curve["summary"] if row["model"] == name]
        x = [row["train_sessions"] for row in rows]
        ax.fill_between(x, [row["expected_top1"]["min"] for row in rows], [row["expected_top1"]["max"] for row in rows],
                        color=SERIES_COLOURS[name], alpha=0.15, linewidth=0)
        ax.plot(x, [row["expected_top1"]["mean"] for row in rows], color=SERIES_COLOURS[name],
                marker=SERIES_MARKERS[name], markersize=5, linewidth=1.8, label=SHORT_NAMES[name])
    ax.axhline(curve["ceiling_top1"], color=REFERENCE_COLOUR, linestyle="--", linewidth=1.4, label="Ceiling (Bayes-optimal)")
    ax.set_xscale("log")
    ax.set_xticks(curve["sizes"])
    ax.set_xticklabels([f"{size:,}" for size in curve["sizes"]])
    ax.minorticks_off()
    _style_axes(ax, "Training sessions (log scale)", "Expected top-1 accuracy on the test split",
                f"Learning curve: mean of {curve['repeats']} fresh training sets (band: min to max)")
    _percent_axis(ax)
    _legend_below(ax, 4)
    return _save(figure, path)


# ---------------------------------------------------------------------- report
def render_report(metrics: Mapping[str, Any]) -> str:
    """The Markdown report; every number comes from ``metrics``."""
    settings, dataset, models = metrics["settings"], metrics["dataset"], metrics["models"]
    ceiling = metrics["ceiling"]
    order = [name for name in ("most_frequent", "markov", "ngram", "mixture", "oracle") if name in models]
    train, test = dataset["train"], dataset["test"]
    segments = metrics["segment_recovery"]["confusion"]["rows_true_segments"]
    out: list[str] = []
    add = out.append

    add("# Benchmark report: predicting the next event of an online-shop session")
    add("")
    add(f"Generated by `shopseq benchmark` with seed {settings['seed']}. Every number below is read from "
        "[`metrics.json`](metrics.json); rerunning the command reproduces them exactly. Run time and library "
        "versions are in [`run_info.json`](run_info.json).")
    add("")
    if settings.get("quick_mode"):
        add("> **Quick run.** Smaller splits, fewer bootstrap replicates and no learning curve: a smoke test of the "
            "pipeline, not the benchmark result. Run `shopseq benchmark` without `--quick` for the reported numbers.")
        add("")
    add("## 1. Setup")
    add("")
    add(f"- **Data.** {settings['n_train']:,} training, {settings['n_valid']:,} validation and {settings['n_test']:,} "
        f"test sessions simulated from {len(segments)} hidden shopper segments ({', '.join(segments)}). "
        f"Test sessions have {test['mean_length']:.2f} events on average (median {test['median_length']:.0f}); "
        f"{_pct(test['conversion'])} of them contain a checkout.")
    add(f"- **What is predicted.** After every event that is followed by another one, each model gives a probability "
        f"for each of the {len(EVENT_NAMES)} events ({', '.join(f'`{name}`' for name in EVENT_NAMES)}). "
        f"That is {dataset['scored_test_predictions']:,} scored test predictions.")
    add("- **Correct or incorrect.** A prediction is correct at *top-1* when the most probable event is the one that "
        "actually happened next, and correct at *top-3* when the actual event is among the three most probable. "
        "*Log-loss* is the average of -ln p(actual event): lower is better and it punishes over-confidence.")
    add(f"- **Uncertainty.** 95% intervals come from a bootstrap that resamples whole test sessions "
        f"({settings['bootstrap']:,} replicates), because predictions inside one session are not independent. "
        "All models are resampled with the same sessions, so differences between models are paired.")
    add("- **Ceiling.** Because the generator is known, the best accuracy any model could reach on these prefixes "
        "can be computed: it is the average, over test predictions, of the largest true next-event probability.")
    add("")
    examples = metrics.get("examples") or []
    if examples:
        out.extend(_render_examples(examples))

    add("## 2. Headline results")
    add("")
    rows = []
    for name in order:
        entry = models[name]
        label = f"**{DISPLAY_NAMES[name]}**" if name == "mixture" else DISPLAY_NAMES[name]
        distance = "-" if name == "oracle" else _pp_ci(entry["distance_to_ceiling_top1"])
        rows.append([label, _pct_ci(entry["top1"]), _pct_ci(entry["top3"]), _num_ci(entry["log_loss"]), distance])
    add(_table(["Model", "Top-1 accuracy", "Top-3 accuracy", "Log-loss", "Below ceiling (top-1)"], rows))
    add("")
    add(f"**Bayes-optimal ceiling:** {_pct_ci(ceiling['top1'])} top-1 and {_pct_ci(ceiling['top3'])} top-3. "
        f"The oracle's observed top-1 accuracy on the same predictions is {_pct_ci(ceiling['oracle_observed_top1'])}; "
        "no model can beat the ceiling on average, and \"below ceiling\" compares each model's expected accuracy with it.")
    add("")
    add("Model details: " + "; ".join(f"{SHORT_NAMES[name]} = {models[name]['description']}" for name in order) + ".")
    add("")

    add("## 3. Does the proposed model beat the baselines?")
    add("")
    comparisons = metrics["comparisons"]
    labels = {
        "mixture_minus_most_frequent": "Mixture - most frequent",
        "mixture_minus_markov": "Mixture - Markov",
        "mixture_minus_ngram": "Mixture - n-gram",
        "ngram_minus_markov": "n-gram - Markov",
        "markov_minus_most_frequent": "Markov - most frequent",
        "oracle_minus_mixture": "Oracle - mixture",
    }
    rows = []
    for key, label in labels.items():
        if key not in comparisons:
            continue
        entry = comparisons[key]
        rows.append([label, _pp_ci(entry["top1"]), _pp_ci(entry["top3"]), _num_ci(entry["log_loss"], signed=True),
                     "yes" if _excludes_zero(entry["top1"]) else "no"])
    add(_table(["Paired difference", "Top-1", "Top-3", "Log-loss", "Top-1 interval excludes 0"], rows))
    add("")
    required = [comparisons["mixture_minus_most_frequent"], comparisons["mixture_minus_markov"]]
    beats = all(entry[stat]["ci95"][0] > 0 for entry in required for stat in ("top1", "top3"))
    closure = models["mixture"]["gap_closure"]["top1"]
    add("Goals from the PRD:")
    add("")
    add(f"- Beat both required baselines on top-1 and top-3, with every paired 95% interval above zero: "
        f"**{'met' if beats else 'not met'}**.")
    add(f"- Close at least 90% of the top-1 gap between the Markov baseline and the ceiling: "
        f"**{'met' if closure['estimate'] >= 0.9 else 'not met'}** ({_pct_ci(closure)}).")
    add("")

    add("## 4. How close to the ceiling?")
    add("")
    add("Gap closure = (model - Markov) / (ceiling - Markov): 0% means no better than the Markov baseline, 100% means "
        "as good as the Bayes-optimal predictor. *Observed* uses the 0/1 hits of the model, the Markov baseline and the "
        "oracle on the same predictions. *Expected* replaces every hit with the true probability that the top-ranked "
        "event happens, and uses the exact ceiling: it measures the same thing with much less noise and cannot exceed "
        "100%.")
    add("")
    rows = []
    for name in ("ngram", "mixture"):
        if "gap_closure" not in models.get(name, {}):
            continue
        gap = models[name]["gap_closure"]
        rows.append([DISPLAY_NAMES[name], _pct_ci(gap["top1"]), _pct_ci(gap["expected_top1"]), _pct_ci(gap["top3"]),
                     _pct_ci(gap["log_loss"])])
    add(_table(["Model", "Top-1 (observed)", "Top-1 (expected)", "Top-3", "Log-loss"], rows))
    add("")

    add("## 5. Where the gains come from")
    add("")
    add("### 5.1 Position in the session")
    add("")
    add(f"![Top-1 accuracy by position]({FIGURE_DIR}/accuracy_by_position.png)")
    add("")
    rows = []
    for row in metrics["by_position"]:
        rows.append([str(row["position"]), f"{row['predictions']:,}"]
                    + [_pct_ci(row["top1"][name]) for name in order if name != "oracle"]
                    + [_pct_ci(row["ceiling"])])
    add(_table(["Events seen", "Predictions"] + [SHORT_NAMES[n] for n in order if n != "oracle"] + ["Ceiling"], rows))
    add("")
    add("Top-1 accuracy with 95% Wilson intervals; each session contributes at most one prediction per position, so "
        "the predictions in a row are independent. The ceiling carries a normal-approximation 95% interval.")
    add("")
    leads = [
        f"{_pp_ci(row['lead'])} after {row['position']} event{'s' if row['position'] > 1 else ''}"
        for row in metrics["by_position"]
        if row["position"] in (1, 3, 6, 10) and "lead" in row
    ]
    add("Top-1 lead of the mixture over the Markov baseline (paired difference on the same predictions, with a "
        "normal-approximation 95% interval): " + ", ".join(leads) + ". The Markov chain only sees the "
        "last event; the mixture also uses every earlier event as evidence about the visitor's shopper type, and that "
        "evidence accumulates as the session goes on.")
    add("")

    add("### 5.2 Hidden segment")
    add("")
    rows = []
    for segment, entry in metrics["by_segment"].items():
        rows.append([segment, f"{entry['sessions']:,}"] + [_pct_ci(entry["top1"][name]) for name in order])
    add(_table(["True segment", "Sessions"] + [f"{SHORT_NAMES[n]} top-1" for n in order], rows))
    add("")
    add("Segment labels are used only here, to slice the results; no model ever sees them. There is no ceiling column: "
        "slicing by the hidden segment uses information that no model has, so the overall ceiling does not bound a "
        "slice (always guessing `view` is right unusually often for browsers, for example).")
    add("")

    add("### 5.3 Looking further ahead")
    add("")
    add(f"![Top-1 accuracy by horizon]({FIGURE_DIR}/horizons.png)")
    add("")
    rows = []
    for row in metrics["horizons"]:
        rows.append([str(row["horizon"])] + [_pct_ci(row["top1"][name]) for name in order if name != "oracle"]
                    + [_pct_ci(row["ceiling_top1"])])
    add(_table(["Steps ahead"] + [SHORT_NAMES[n] for n in order if n != "oracle"] + ["Ceiling"], rows))
    add("")
    add("For a horizon h, each model forecasts the event h steps after the prefix (`leave` repeats once the session "
        "has ended), using matrix powers for the Markov-type models and exact enumeration for the n-gram.")
    add("")

    recovery = metrics["segment_recovery"]
    add("### 5.4 Recovering the hidden segments without labels")
    add("")
    confusion = recovery["confusion"]
    mapping = recovery["type_to_segment"]
    header = ["True segment"] + [f"{column} (~{mapping[k]})" for k, column in enumerate(confusion["columns_learned_types"])]
    rows = [[segment] + [f"{count:,}" for count in counts] for segment, counts in zip(confusion["rows_true_segments"],
                                                                                       confusion["counts"])]
    add(_table(header, rows))
    add("")
    accuracy = recovery["session_accuracy"]
    sessions = sum(sum(row) for row in confusion["counts"])
    ci = {name: _wilson(accuracy[name], sessions) for name in ("mixture", "oracle")}
    add(f"Assigning each complete test session to its most probable learned type recovers the true segment for "
        f"{_pct(accuracy['mixture'])} [{100 * ci['mixture'][0]:.1f}, {100 * ci['mixture'][1]:.1f}] of sessions; with "
        f"the true parameters the best possible rate is {_pct(accuracy['oracle'])} "
        f"[{100 * ci['oracle'][0]:.1f}, {100 * ci['oracle'][1]:.1f}] (95% Wilson intervals over {sessions:,} sessions). "
        "Learned priors: "
        + ", ".join(f"{row['type']} {row['learned']:.3f} (true {row['segment']} {row['true']:.3f})" for row in recovery["priors"])
        + ".")
    if "mean_abs_error" in recovery:
        add(f"Mean absolute error of the learned probabilities against the truth: transitions "
            f"{recovery['mean_abs_error']['transitions']:.4f}, start distributions {recovery['mean_abs_error']['start']:.4f}.")
    add("")
    add(f"![Segment identification by position]({FIGURE_DIR}/segment_identification.png)")
    add("")

    add("## 6. Model selection (validation split only)")
    add("")
    selection = metrics["model_selection"]
    add(f"The number of shopper types K is chosen by validation log-loss with a one-standard-error rule: the smallest K "
        f"within one standard error (of the paired per-session difference) of the best. Selected: "
        f"**K = {selection['mixture']['selected_types']}**.")
    add("")
    rows = []
    for row in selection["mixture"]["candidates"] or []:
        rows.append([str(row["n_types"]), f"{row['valid_log_loss']:.5f}", f"{row['excess_over_best']:.5f}",
                     f"{row['standard_error']:.5f}", str(row["em_iterations"]), "yes" if row["selected"] else ""])
    add(_table(["K", "Validation log-loss", "Excess over best", "Std. error", "EM iterations", "Selected"], rows))
    add("")
    rows = [[str(row["order"]), f"{row['valid_log_loss']:.5f}", "yes" if row["selected"] else ""]
            for row in selection["ngram"]["candidates"] or []]
    add(f"The n-gram's context length is the one with the lowest validation log-loss "
        f"(selected: **{selection['ngram']['selected_order']}** events):")
    add("")
    add(_table(["Context length", "Validation log-loss", "Selected"], rows))
    add("")

    curve = metrics.get("learning_curve")
    if curve:
        add("## 7. Learning curve")
        add("")
        add(f"Each point retrains the models (including model selection) on a fresh simulated training set and scores "
            f"them on the same test split; {curve['repeats']} independent training sets per size. The curve shows "
            f"*expected* top-1 accuracy (see section 4), so differences between sizes reflect training data rather than "
            f"test-set noise; observed accuracies are in `metrics.json`.")
        add("")
        add(f"![Learning curve]({FIGURE_DIR}/learning_curve.png)")
        add("")
        rows = []
        for size in curve["sizes"]:
            cells = [f"{size:,}"]
            for name in ("markov", "ngram", "mixture"):
                entry = next(row for row in curve["summary"] if row["train_sessions"] == size and row["model"] == name)
                metric = entry["expected_top1"]
                cells.append(f"{_pct(metric['mean'])} ({_pct(metric['min'])} - {_pct(metric['max'])})")
            rows.append(cells)
        add(_table(["Training sessions", "Markov", "n-gram", "Mixture"], rows))
        add("")
        add("Cells: mean expected top-1 accuracy (minimum - maximum over the training sets).")
        add("")
        add(f"Ceiling on the test split: {_pct_ci(metrics['ceiling']['top1'])}. Spread across training sets shows the "
            "training-side uncertainty that the test-set bootstrap intervals do not cover.")
        add("")

    add("## 8. Reading these results fairly")
    add("")
    add("- The proposed model has the same structure as the generator (a mixture of Markov chains), so reaching the "
        "ceiling shows that it learns that structure from unlabelled data, not that it would be this good on any "
        "data. The structure-agnostic n-gram reference and the learning curve show what a model without that "
        "assumption reaches.")
    add("- The confidence intervals cover test-set sampling for one trained model; training variability is shown by "
        "the learning-curve spread.")
    add("- The data are synthetic. Real sessions have more event types, visitors who change intent mid-session, and "
        "drift over time; the same benchmark would then report a lower, estimated rather than exact, ceiling.")
    add("")
    add("## 9. Reproduce")
    add("")
    add("```")
    add("pip install -e .")
    add(f"shopseq benchmark --seed {settings['seed']}")
    add("```")
    add("")
    return "\n".join(out)


def _render_examples(examples: Sequence[Mapping[str, Any]]) -> list[str]:
    """Step-by-step scoring of a few real test sessions."""
    lines = ["### Worked examples: scoring real test sessions", "",
             "The first short test session of each hidden segment, scored at every step. The Markov baseline is correct "
             "when its single guess is the actual next event; the mixture is shown with its three most probable "
             "events.", ""]
    totals = {"steps": 0, "markov": 0, "top1": 0, "top3": 0}
    for example in examples:
        lines.append(f"**Session `{example['session_id']}`** (hidden segment: {example['segment']}): "
                     + " > ".join(f"`{event}`" for event in example["events"]))
        lines.append("")
        rows = []
        for step in example["steps"]:
            seen = example["events"][: step["position"]]
            shown = " > ".join(seen[-3:])
            if len(seen) > 3:
                shown = "... > " + shown
            actual, markov, top3 = step["actual"], step["markov_top1"], step["mixture_top3"]
            mixture_result = "correct (top-1)" if top3[0] == actual else ("correct (top-3)" if actual in top3 else "wrong")
            guesses = ", ".join(f"{event} {p:.2f}" for event, p in zip(top3, step["mixture_probabilities"]))
            rows.append([str(step["position"]), shown, f"`{actual}`",
                         f"{markov} ({'correct' if markov == actual else 'wrong'})", guesses, mixture_result])
            totals["steps"] += 1
            totals["markov"] += markov == actual
            totals["top1"] += top3[0] == actual
            totals["top3"] += actual in top3
        lines.append(_table(["Events seen", "Last events", "Actual next", "Markov top-1", "Mixture top-3 (probability)",
                             "Mixture"], rows, "rlllll"))
        lines.append("")
    n = totals["steps"]
    lines.append(f"Over these {n} predictions the Markov baseline is correct {totals['markov']} times; the mixture is "
                 f"correct {totals['top1']} times at top-1 and {totals['top3']} times at top-3. A handful of sessions "
                 "proves nothing on its own; the tables below score every prediction in the test split.")
    lines.append("")
    return lines


def summary_lines(metrics: Mapping[str, Any]) -> list[str]:
    """A plain-ASCII table for the console."""
    models = metrics["models"]
    lines = [f"{'Model':<36}{'Top-1':>22}{'Top-3':>22}{'Log-loss':>24}"]
    for name in ("most_frequent", "markov", "ngram", "mixture", "oracle"):
        if name in models:
            entry = models[name]
            lines.append(f"{DISPLAY_NAMES[name]:<36}{_pct_ci(entry['top1']):>22}{_pct_ci(entry['top3']):>22}"
                         f"{_num_ci(entry['log_loss']):>24}")
    ceiling = metrics["ceiling"]
    lines.append(f"Bayes-optimal ceiling: top-1 {_pct_ci(ceiling['top1'])}, top-3 {_pct_ci(ceiling['top3'])}")
    if "gap_closure" in models.get("mixture", {}):
        lines.append(f"Mixture closes {_pct_ci(models['mixture']['gap_closure']['top1'])} of the Markov-to-ceiling top-1 gap")
    return lines


# @cpt-algo:cpt-shopseq-algo-benchmark-write-report:p1
def write_report(
    metrics: Mapping[str, Any],
    run_info: Mapping[str, Any],
    out_dir: Path | str,
    progress: Progress = lambda _: None,
) -> list[Path]:
    """Write every output file; return their paths."""
    out = Path(out_dir)
    figures = out / FIGURE_DIR
    figures.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    # @cpt-begin:cpt-shopseq-algo-benchmark-write-report:p1:inst-write-metrics
    metrics_path = out / "metrics.json"
    metrics_path.write_text(json.dumps(rounded(metrics), indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    info_path = out / "run_info.json"
    info_path.write_text(json.dumps(rounded(run_info, 3), indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    paths += [metrics_path, info_path]
    # @cpt-end:cpt-shopseq-algo-benchmark-write-report:p1:inst-write-metrics
    # @cpt-begin:cpt-shopseq-algo-benchmark-write-report:p1:inst-draw-figures
    stable = json.loads(metrics_path.read_text(encoding="utf-8"))  # plot exactly what was written
    paths.append(plot_by_position(stable, figures / "accuracy_by_position.png"))
    paths.append(plot_horizons(stable, figures / "horizons.png"))
    paths.append(plot_identification(stable, figures / "segment_identification.png"))
    if stable.get("learning_curve"):
        paths.append(plot_learning_curve(stable, figures / "learning_curve.png"))
    # @cpt-end:cpt-shopseq-algo-benchmark-write-report:p1:inst-draw-figures
    # @cpt-begin:cpt-shopseq-algo-benchmark-write-report:p1:inst-render-report
    report_path = out / "REPORT.md"
    report_path.write_text(render_report(stable), encoding="utf-8", newline="\n")
    paths.append(report_path)
    progress(f"Wrote {len(paths)} files to {out}")
    return paths
    # @cpt-end:cpt-shopseq-algo-benchmark-write-report:p1:inst-render-report
