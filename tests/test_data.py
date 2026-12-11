import json

import pytest

from shopseq.data import read_dataset, write_dataset
from shopseq.generator import make_splits


@pytest.fixture()
def small_splits(params):
    return make_splits(params, {"train": 50, "valid": 20, "test": 30}, seed=3)


def test_write_then_read_returns_identical_sessions_and_parameters(tmp_path, params, small_splits):
    write_dataset(tmp_path, small_splits, params, seed=3)
    dataset = read_dataset(tmp_path)
    assert dataset.splits == small_splits
    assert dataset.params == params
    assert dataset.seed == 3


def test_files_are_readable_json_lines(tmp_path, params, small_splits):
    write_dataset(tmp_path, small_splits, params, seed=3)
    first = json.loads((tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert set(first) == {"session_id", "segment", "events"}
    assert first["events"][-1]["event"] == "leave"
    assert first["events"][0]["ts"].endswith("Z")


def test_unsupported_format_version_is_rejected(tmp_path, params, small_splits):
    write_dataset(tmp_path, small_splits, params, seed=3)
    path = tmp_path / "params.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["format_version"] = 99
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="format_version"):
        read_dataset(tmp_path)


def test_a_session_without_final_leave_is_rejected_by_id(tmp_path, params, small_splits):
    write_dataset(tmp_path, small_splits, params, seed=3)
    path = tmp_path / "test.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    broken = json.loads(lines[0])
    broken["events"] = broken["events"][:-1]
    lines[0] = json.dumps(broken)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError) as error:
        read_dataset(tmp_path)
    assert broken["session_id"] in str(error.value)


def test_a_missing_split_is_reported(tmp_path, params, small_splits):
    write_dataset(tmp_path, {"train": small_splits["train"]}, params, seed=3)
    dataset = read_dataset(tmp_path)
    with pytest.raises(FileNotFoundError, match="test"):
        dataset.require("test", tmp_path)
