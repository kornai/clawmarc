"""Locate and load the MLDR-en vectors used by the anchor experiment.

Every model uses its fixed chunker at 512 tokens (bge 510 and e5 508: what the model takes after
special tokens and prefix; bge-m3, jina-v3, qwen3 512), no overlap, reduced with ``mean_tokw``.
These are the same settings in the chunking sweep (``cards/sweep_chunking_20261208``), the
same-topic subsets (``cards/topics_mldr_en_20261212``) and the training-article run minted for
this experiment (``cards/anchors_20261213/runs/train``), so vectors are interchangeable.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SWEEP = ROOT / "cards" / "sweep_chunking_20261208"
TOPICS = ROOT / "cards" / "topics_mldr_en_20261212"
ANCHORS = ROOT / "cards" / "anchors_20261213"
TOPIC_NAMES = (
    "everyday-life", "geo-countries", "geo-settlements", "history-modern",
    "people-leaders", "people-musicians", "science", "technology",
)
REDUCTION = "mean_tokw-71f9ff"

# model -> (run group, chunker spec, chunker label)
MODELS = {
    "bge": ("w512", "fixed:510", "fixed510-7e8c65"),
    "e5": ("w512", "fixed:508", "fixed508-9dd8fd"),
    "bge-m3": ("c512", "fixed:512", "fixed512-b7ea70"),
    "jina-v3": ("c512", "fixed:512", "fixed512-b7ea70"),
    "qwen3": ("c512", "fixed:512", "fixed512-b7ea70"),
}
TRUNCATABLE = ("bge-m3", "jina-v3", "qwen3")


@dataclass(frozen=True)
class Run:
    name: str
    dir: Path
    model: str

    @property
    def label(self) -> str:
        return f"{MODELS[self.model][2]}/{REDUCTION}"

    def docs(self) -> tuple[np.ndarray, list[str]]:
        """Document vectors (float32, L2-normalised as stored) and their ids."""
        base = self.dir / "vectors" / self.model / self.label
        matrix = np.load(base / "docs.f32.npy", allow_pickle=False)
        with (base / "docs.ids.tsv").open(newline="", encoding="utf-8") as stream:
            ids = [row["doc_id"] for row in csv.DictReader(stream, delimiter="\t")]
        assert len(ids) == len(matrix), base
        return matrix.astype(np.float32, copy=False), ids

    def queries(self) -> tuple[np.ndarray, list[str], list[str]]:
        """Query vectors (as encoded by ``mintkit eval``), qids and texts, in queries.jsonl order."""
        rows = [json.loads(line) for line in (self.dir / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
        path = self.dir / "queries" / f"{self.model}.f32.npy"
        if not path.is_file():
            raise FileNotFoundError(f"{path}: run `mintkit eval` on {self.dir} to encode its queries")
        vectors = np.load(path, allow_pickle=False)
        assert len(vectors) == len(rows), path
        return vectors.astype(np.float32, copy=False), [r["qid"] for r in rows], [r["text"] for r in rows]

    def qrels(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for line in (self.dir / "qrels.tsv").read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 3 and parts[0] != "qid" and parts[0] != "query_id" and int(parts[2]) > 0:
                out.setdefault(parts[0], set()).add(parts[1])
        return out


def _complete(parent: Path) -> Path | None:
    """The newest complete run under a group directory."""
    for manifest in sorted(parent.glob("*/manifest.json"), reverse=True):
        if json.loads(manifest.read_text())["status"] == "complete":
            return manifest.parent
    return None


def sweep_run(model: str) -> Run:
    group = MODELS[model][0]
    path = _complete(SWEEP / "runs" / "mldr-en" / model / group)
    assert path, f"no complete sweep run for {model}"
    return Run("sweep", path, model)


def topic_runs(model: str) -> list[Run]:
    group = MODELS[model][0]
    runs = []
    for topic in TOPIC_NAMES:
        path = _complete(TOPICS / "runs" / topic / model / group)
        assert path, f"no complete topic run for {topic} {model}"
        runs.append(Run(f"topic:{topic}", path, model))
    return runs


def embedded_runs(model: str) -> list[Run]:
    """The already embedded MLDR-en runs: chunking sweep sample and the eight topic subsets."""
    return [sweep_run(model), *topic_runs(model)]


def train_run(model: str) -> Run | None:
    """The run of training articles (train positives, positives mode) minted for this experiment."""
    path = _complete(ANCHORS / "runs" / "train" / model / MODELS[model][0])
    return Run("train", path, model) if path else None
