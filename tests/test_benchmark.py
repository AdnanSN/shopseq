import json

import pytest

from shopseq.benchmark import BenchmarkConfig, run_benchmark

TINY = BenchmarkConfig(
    seed=5,
    n_train=800,
    n_valid=400,
    n_test=500,
    bootstrap=200,
    segment_bootstrap=100,
    restarts=2,
    max_types=3,
    max_order=3,
    curve_sizes=(100, 400),
    curve_repeats=2,
    curve_restarts=1,
)


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tiny-run")
    result = run_benchmark(TINY, folder)
    return folder, result


def test_two_runs_write_byte_identical_results(tiny_run, tmp_path):
    folder, _ = tiny_run
    run_benchmark(TINY, tmp_path)
    for name in ("metrics.json", "REPORT.md"):
        assert (folder / name).read_bytes() == (tmp_path / name).read_bytes(), name


def test_all_outputs_are_written(tiny_run):
    folder, _ = tiny_run
    for name in ("metrics.json", "run_info.json", "REPORT.md", "models/mixture.json", "models/mixture_alignment.json",
                 "figures/accuracy_by_position.png", "figures/horizons.png", "figures/segment_identification.png",
                 "figures/learning_curve.png"):
        assert (folder / name).exists(), name


def test_every_metric_has_an_interval_around_its_estimate(tiny_run):
    folder, _ = tiny_run
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    for name, entry in metrics["models"].items():
        for stat in ("top1", "top3", "log_loss", "expected_top1", "distance_to_ceiling_top1"):
            low, high = entry[stat]["ci95"]
            assert low <= entry[stat]["estimate"] <= high, (name, stat)
    for key, entry in metrics["comparisons"].items():
        for stat in ("top1", "top3", "log_loss"):
            low, high = entry[stat]["ci95"]
            assert low <= entry[stat]["estimate"] <= high, (key, stat)
    for row in metrics["by_position"]:
        for name, entry in [*row["top1"].items(), ("ceiling", row["ceiling"])]:
            low, high = entry["ci95"]
            assert 0 <= low <= entry["estimate"] <= high <= 1, (row["position"], name)
        lead = row["lead"]
        assert lead["ci95"][0] <= lead["estimate"] <= lead["ci95"][1], row["position"]
        assert lead["estimate"] == pytest.approx(
            row["top1"]["mixture"]["estimate"] - row["top1"]["markov"]["estimate"], abs=2e-6
        )


def test_report_shows_worked_examples(tiny_run):
    folder, _ = tiny_run
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    report = (folder / "REPORT.md").read_text(encoding="utf-8")
    assert metrics["examples"]
    assert "### Worked examples" in report
    for example in metrics["examples"]:
        assert f"`{example['session_id']}`" in report


def test_comparisons_and_gap_closure_follow_their_definitions(tiny_run):
    folder, _ = tiny_run
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    models = metrics["models"]
    top1 = {name: models[name]["top1"]["estimate"] for name in models}
    difference = metrics["comparisons"]["mixture_minus_markov"]["top1"]["estimate"]
    assert difference == pytest.approx(top1["mixture"] - top1["markov"], abs=1e-5)
    closure = models["mixture"]["gap_closure"]["top1"]["estimate"]
    assert closure == pytest.approx((top1["mixture"] - top1["markov"]) / (top1["oracle"] - top1["markov"]), abs=1e-4)
    ceiling = metrics["ceiling"]["top1"]["estimate"]
    for name, entry in models.items():
        assert entry["expected_top1"]["estimate"] <= ceiling + 1e-6, name


def test_the_proposed_model_beats_both_required_baselines(tiny_run):
    _, result = tiny_run
    comparisons = result.metrics["comparisons"]
    for key in ("mixture_minus_most_frequent", "mixture_minus_markov"):
        assert comparisons[key]["top1"]["ci95"][0] > 0, key


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError, match="n_test"):
        BenchmarkConfig(n_test=0).validate()
    with pytest.raises(ValueError, match="horizons"):
        BenchmarkConfig(horizons=9).validate()


def test_quick_mode_skips_the_learning_curve_and_says_so(tmp_path):
    config = BenchmarkConfig.quick()
    assert config.quick_mode and not config.learning_curve
    result = run_benchmark(config, tmp_path)
    assert result.metrics["learning_curve"] is None
    assert "Quick run" in (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert not (tmp_path / "figures" / "learning_curve.png").exists()
