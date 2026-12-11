from shopseq.cli import main


def test_generate_train_evaluate_predict_demo(tmp_path, capsys):
    data, models, report = tmp_path / "data", tmp_path / "models", tmp_path / "evaluation"
    assert main(["generate", "--out", str(data), "--n-train", "600", "--n-valid", "300", "--n-test", "300",
                 "--seed", "3"]) == 0
    assert (data / "train.jsonl").exists() and (data / "params.json").exists()

    assert main(["train", "--data", str(data), "--out", str(models), "--restarts", "1"]) == 0
    assert (models / "mixture.json").exists()

    assert main(["evaluate", "--data", str(data), "--models", str(models), "--out", str(report),
                 "--bootstrap", "50"]) == 0
    assert (report / "REPORT.md").exists()
    capsys.readouterr()

    assert main(["predict", "--events", "search,view,add_to_cart", "--models", str(models)]) == 0
    out = capsys.readouterr().out
    assert "Next event" in out and "Shopper-type belief" in out and "continuations" in out

    assert main(["demo", "--models", str(models), "--data", str(data)]) == 0
    assert "Over these" in capsys.readouterr().out


def test_an_unknown_event_is_a_clear_error(tmp_path, capsys):
    assert main(["predict", "--events", "search,veiw", "--models", str(tmp_path)]) == 2
    assert "unknown event 'veiw'" in capsys.readouterr().err


def test_a_missing_dataset_is_a_clear_error(tmp_path, capsys):
    assert main(["train", "--data", str(tmp_path / "nowhere")]) == 2
    assert "params.json" in capsys.readouterr().err
