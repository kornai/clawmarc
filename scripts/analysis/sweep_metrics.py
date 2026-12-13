#!/usr/bin/env python3
"""Score every output of the chunking sweep with a wider metric set than mintkit eval records.

For each run, model output (vectors/<model>/<label>/docs.f32.npy) and the run's own
queries and judgments: nDCG@10 (graded gains, as mintkit eval), MAP over the full
ranking, P@10, R@100, Hit@1 (a relevant document at rank 1) and MRR@10. Relevance
for MAP, P@10, R@100 and Hit@1 is any positive grade. Query vectors are the ones
mintkit eval cached in <run>/queries/<model>.f32.npy, so runs not yet evaluated
are skipped. BM25 and TF-IDF (mintkit.retrieve.metrics.lexical_rankings) are scored
on the run's full text (text/<model>.jsonl, what eval's lexical baseline uses) and,
for Cranfield, also on title + body. Output: SWEEP/metrics_full.csv, or with --dim N
(Matryoshka-style truncation of the wider models, then L2 normalisation) SWEEP/metrics_full_dN.csv.

    myenv/bin/python scripts/analysis/sweep_metrics.py [--sweep DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mintkit.operations import read_run  # noqa: E402
from mintkit.retrieve.metrics import lexical_rankings  # noqa: E402
from mintkit.sources import load_source  # noqa: E402
from mintkit.sources._io import read_qrels_tsv  # noqa: E402

FIELDS = ["dataset", "model", "group", "run_id", "label", "queries", "nDCG@10", "MAP", "P@10", "R@100", "Hit@1", "MRR@10"]


def truncate(x: np.ndarray, dim: int) -> np.ndarray:
    """First DIM components of each row, L2-normalised again."""
    x = np.array(x[:, :dim], dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def ids_of(path: Path) -> list[str]:
    with path.open(encoding="utf-8", newline="") as stream:
        return [row["doc_id"] for row in csv.DictReader(stream, delimiter="\t")]


def metrics(order: np.ndarray, qids: list[str], qrels: dict, ids: list[str]) -> dict:
    """Metrics of full rankings (queries x documents, best first)."""
    position = {d: i for i, d in enumerate(ids)}
    rel = np.zeros((len(qids), len(ids)), dtype=np.float32)
    for qi, qid in enumerate(qids):
        for doc, grade in qrels.get(qid, {}).items():
            if grade > 0 and doc in position:
                rel[qi, position[doc]] = grade
    keep = (rel > 0).any(axis=1)
    rel, order = rel[keep], order[keep]
    gains = np.take_along_axis(rel, order, axis=1)
    hits = gains > 0
    nrel = hits.sum(axis=1)
    discount = 1 / np.log2(np.arange(2, 12))
    ideal = -np.sort(-rel, axis=1)[:, :10]
    ndcg = (gains[:, :10] * discount).sum(axis=1) / (ideal * discount).sum(axis=1)
    ranks = np.arange(1, hits.shape[1] + 1)
    ap = (np.cumsum(hits, axis=1) / ranks * hits).sum(axis=1) / nrel
    first = np.where(hits[:, :10].any(axis=1), 1 / (hits[:, :10].argmax(axis=1) + 1), 0)
    return {"queries": int(keep.sum()), "nDCG@10": ndcg.mean(), "MAP": ap.mean(), "P@10": hits[:, :10].mean(),
            "R@100": (hits[:, :100].sum(axis=1) / nrel).mean(), "Hit@1": hits[:, 0].mean(), "MRR@10": first.mean()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep", type=Path, default=ROOT / "cards/sweep_chunking_20261208")
    parser.add_argument("--cranfield", default="cranfield:/home/vincesz/data/cranfield")
    parser.add_argument("--dim", type=int, help="truncate wider vectors (documents and queries) to their first DIM "
                        "components and re-normalise; only models wider than DIM are scored, lexical baselines are skipped")
    args = parser.parse_args()
    rows, lexical_done = [], set()
    for dataset_dir in sorted((args.sweep / "runs").iterdir()):
        dataset = dataset_dir.name
        for run_dir in sorted(dataset_dir.glob("*/*/*/")):
            try:
                run = read_run(run_dir)
            except (ValueError, FileNotFoundError):
                print(f"skip (incomplete): {run_dir}", flush=True)
                continue
            model, group = run_dir.parent.parent.name, run_dir.parent.name
            queries = [json.loads(line) for line in (run_dir / "queries.jsonl").read_text().splitlines()]
            qids = [q["qid"] for q in queries]
            qrels = read_qrels_tsv(run_dir / "qrels.tsv")
            text = run_dir / "text" / f"{model}.jsonl"
            if args.dim is None and dataset not in lexical_done and text.is_file():
                docs = {d["doc_id"]: d["text"] for d in map(json.loads, text.open(encoding="utf-8"))}
                ids = sorted(docs)
                variants = {"full text": [docs[i] for i in ids]}
                if dataset == "cranfield":
                    titles = {d.doc_id: d.title for d in load_source(args.cranfield).iter_docs()}
                    variants["title + body"] = [f"{titles.get(i, '')} {docs[i]}" for i in ids]
                for label, texts in variants.items():
                    ranked = lexical_rankings(texts, [q["text"] for q in queries], len(ids))
                    for name, order in ranked.items():
                        rows.append({"dataset": dataset, "model": name, "group": "lexical", "label": label,
                                     **metrics(np.stack(order), qids, qrels, ids)})
                lexical_done.add(dataset)
            qpath = run_dir / "queries" / f"{model}.f32.npy"
            if not qpath.is_file():
                print(f"skip (not evaluated): {run_dir}", flush=True)
                continue
            qv = np.load(qpath)
            if args.dim is not None:
                if qv.shape[1] <= args.dim:
                    continue
                qv = truncate(qv, args.dim)
            if len(qv) != len(qids):
                print(f"skip (query cache does not match queries.jsonl): {run_dir}", flush=True)
                continue
            count = 0
            for matrix_path in sorted((run_dir / "vectors" / model).glob("**/docs.f32.npy")):
                ids = ids_of(matrix_path.parent / "docs.ids.tsv")
                docs = np.asarray(np.load(matrix_path, mmap_mode="r"), dtype=np.float32)
                if args.dim is not None:
                    docs = truncate(docs, args.dim)
                scores = qv @ docs.T
                order = np.argsort(-scores, axis=1, kind="stable")
                rows.append({"dataset": dataset, "model": model, "group": group, "run_id": run["run_id"],
                             "label": str(matrix_path.parent.relative_to(run_dir / "vectors" / model)),
                             **metrics(order, qids, qrels, ids)})
                count += 1
            print(f"{dataset} {model} {group}: {count} outputs", flush=True)
    out = args.sweep / ("metrics_full.csv" if args.dim is None else f"metrics_full_d{args.dim}.csv")
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()})
    print(f"wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
