"""Session records and dataset files.

A dataset folder holds one JSON Lines file per split (``train.jsonl``,
``valid.jsonl``, ``test.jsonl``) and ``params.json`` with the ground truth.
Models only ever receive event-code arrays from :func:`sequences`; the hidden
segment label stays in its own field and is read by the evaluation only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

import numpy as np

from .events import EVENT_NAMES, LEAVE, encode_one

if TYPE_CHECKING:  # imported lazily at run time to keep generator -> data one-way
    from .generator import GeneratorParams

FORMAT_VERSION = 1
SPLITS: tuple[str, ...] = ("train", "valid", "test")
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_ONE_MS = timedelta(milliseconds=1)


@dataclass(frozen=True)
class Session:
    """One visitor session: identifier, hidden segment, events and timestamps."""

    session_id: str
    segment: str
    events: tuple[int, ...]
    timestamps_ms: tuple[int, ...]

    @property
    def length(self) -> int:
        return len(self.events)

    @property
    def event_names(self) -> list[str]:
        return [EVENT_NAMES[code] for code in self.events]


@dataclass(frozen=True)
class Dataset:
    """Sessions per split plus the ground-truth parameters that produced them."""

    splits: dict[str, list[Session]]
    params: "GeneratorParams"
    seed: int | None

    def require(self, split: str, folder: Path | str = "") -> list[Session]:
        if split not in self.splits:
            raise FileNotFoundError(f"missing split file: {Path(folder) / (split + '.jsonl')}")
        return self.splits[split]


def sequences(sessions: Iterable[Session]) -> list[np.ndarray]:
    """Event-code arrays of the sessions: the only input models receive."""
    return [np.asarray(session.events, dtype=np.int64) for session in sessions]


def segment_labels(sessions: Iterable[Session]) -> list[str]:
    """Hidden segment names, for evaluation only."""
    return [session.segment for session in sessions]


def format_timestamp(ms: int) -> str:
    """Epoch milliseconds to an ISO-8601 UTC string such as ``2026-01-01T10:00:00.000Z``."""
    moment = _EPOCH + timedelta(milliseconds=int(ms))
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_timestamp(text: str) -> int:
    """ISO-8601 UTC string to epoch milliseconds (exact inverse of :func:`format_timestamp`)."""
    moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return (moment - _EPOCH) // _ONE_MS


def session_to_json(session: Session) -> dict[str, Any]:
    return {
        "session_id": session.session_id,
        "segment": session.segment,
        "events": [
            {"ts": format_timestamp(ms), "event": EVENT_NAMES[code]}
            for code, ms in zip(session.events, session.timestamps_ms)
        ],
    }


def session_from_json(obj: Mapping[str, Any], where: str) -> Session:
    """Decode one JSON object; raise ``ValueError`` naming the session on any problem."""
    session_id = str(obj.get("session_id", where))
    try:
        records = obj["events"]
        segment = str(obj["segment"])
        events = tuple(encode_one(str(record["event"])) for record in records)
        stamps = tuple(parse_timestamp(str(record["ts"])) for record in records)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{where}: session {session_id!r} is malformed: {exc}") from exc
    if not events or events[-1] != LEAVE or LEAVE in events[:-1]:
        raise ValueError(f"{where}: session {session_id!r} must end with exactly one 'leave'")
    if any(later < earlier for earlier, later in zip(stamps, stamps[1:])):
        raise ValueError(f"{where}: session {session_id!r} has timestamps out of order")
    return Session(session_id, segment, events, stamps)


# @cpt-algo:cpt-shopseq-algo-generator-write-dataset:p1
def write_dataset(
    folder: Path | str,
    splits: Mapping[str, Sequence[Session]],
    params: "GeneratorParams",
    seed: int | None,
) -> list[Path]:
    """Write ``<split>.jsonl`` files and ``params.json``; return the written paths."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    # @cpt-begin:cpt-shopseq-algo-generator-write-dataset:p1:inst-write-splits
    for split, sessions in splits.items():
        path = folder / f"{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for session in sessions:
                handle.write(json.dumps(session_to_json(session), separators=(",", ":")) + "\n")
        paths.append(path)
    # @cpt-end:cpt-shopseq-algo-generator-write-dataset:p1:inst-write-splits
    # @cpt-begin:cpt-shopseq-algo-generator-write-dataset:p1:inst-write-params
    document = {
        "format_version": FORMAT_VERSION,
        "seed": seed,
        "split_sizes": {split: len(sessions) for split, sessions in splits.items()},
        **params.to_dict(),
    }
    params_path = folder / "params.json"
    params_path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    paths.append(params_path)
    # @cpt-end:cpt-shopseq-algo-generator-write-dataset:p1:inst-write-params
    # @cpt-begin:cpt-shopseq-algo-generator-write-dataset:p1:inst-return-paths
    return paths
    # @cpt-end:cpt-shopseq-algo-generator-write-dataset:p1:inst-return-paths


# @cpt-dod:cpt-shopseq-dod-generator-dataset-files:p2
# @cpt-algo:cpt-shopseq-algo-generator-read-dataset:p1
def read_dataset(folder: Path | str) -> Dataset:
    """Read every split file present in ``folder`` and the ground-truth parameters."""
    from .generator import GeneratorParams

    folder = Path(folder)
    params_path = folder / "params.json"
    if not params_path.exists():
        raise FileNotFoundError(f"missing parameter file: {params_path}")
    # @cpt-begin:cpt-shopseq-algo-generator-read-dataset:p1:inst-check-version
    document = json.loads(params_path.read_text(encoding="utf-8"))
    version = document.get("format_version")
    if version != FORMAT_VERSION:
        raise ValueError(f"{params_path}: unsupported format_version {version!r}; expected {FORMAT_VERSION}")
    params = GeneratorParams.from_dict(document)
    # @cpt-end:cpt-shopseq-algo-generator-read-dataset:p1:inst-check-version
    # @cpt-begin:cpt-shopseq-algo-generator-read-dataset:p1:inst-parse-sessions
    splits: dict[str, list[Session]] = {}
    for split in SPLITS:
        path = folder / f"{split}.jsonl"
        if not path.exists():
            continue
        sessions = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if line.strip():
                    sessions.append(session_from_json(json.loads(line), f"{path.name}:{line_number}"))
        splits[split] = sessions
    # @cpt-end:cpt-shopseq-algo-generator-read-dataset:p1:inst-parse-sessions
    # @cpt-begin:cpt-shopseq-algo-generator-read-dataset:p1:inst-return-dataset
    return Dataset(splits=splits, params=params, seed=document.get("seed"))
    # @cpt-end:cpt-shopseq-algo-generator-read-dataset:p1:inst-return-dataset
