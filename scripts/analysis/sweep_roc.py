#!/usr/bin/env python3
"""ROC curves of every output of the chunking sweep, for the results dashboard.

For each run, model output (vectors/<model>/<label>/docs.f32.npy) and the run's own
queries and judgments, and for BM25 / TF-IDF on the run's full text (and, for
Cranfield, title + body): each query's full ranking is a classifier of relevant
(any positive grade) vs. all other documents. Per query, TPR is read at a fixed grid
of false-positive rates (step ROC, linear interpolation between negatives), then
averaged over queries (vertical averaging). AUC is the mean per-query AUC (share of
relevant/non-relevant pairs in the right order); pAUC@0.01 is the area up to an FPR
of 0.01, divided by 0.01. Queries with no relevant document are left out.

Output: SWEEP/roc.json, {rows, meta}, one row per output with the TPR curve as
space-separated numbers.

    myenv/bin/python scripts/analysis/sweep_roc.py [--sweep DIR]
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

# FPR grid: dense near 0 (log-spaced), then linear to 1.
GRID = np.unique(np.round(np.concatenate([[0.0], np.logspace(-4, 0, 33), np.linspace(0, 1, 21)]), 6))
GRID_TEXT = " ".join(f"{v:g}" for v in GRID)


def ids_of(path: Path) -> list[str]:
    with path.open(encoding="utf-8", newline="") as stream:
        return [row["doc_id"] for row in csv.DictReader(stream, delimiter="\t")]


def roc(order: np.ndarray, qids: list[str], qrels: dict, ids: list[str]) -> dict | None:
    """Mean ROC curve on GRID, mean AUC and mean pAUC@0.01 of full rankings (queries x documents)."""
    position = {d: i for i, d in enumerate(ids)}
    rel = np.zeros((len(qids), len(ids)), dtype=bool)
    for qi, qid in enumerate(qids):
        for doc, grade in qrels.get(qid, {}).items():
            if grade > 0 and doc in position:
                rel[qi, position[doc]] = True
    keep = rel.any(axis=1) & ~rel.all(axis=1)
    if not keep.any():
        return None
    hits = np.take_along_axis(rel[keep], order[keep], axis=1)
    curves, aucs, paucs = [], [], []
    for h in hits:
        nrel, nneg = h.sum(), (~h).sum()
        tpr_at_neg = np.cumsum(h)[~h] / nrel          # share of relevant docs ranked above the k-th non-relevant one
        # ROC points: after passing k non-relevant docs (FPR k/nneg), TPR is the share above the (k+1)-th.
        x = np.arange(nneg + 1) / nneg
        y = np.concatenate([tpr_at_neg, [1.0]])
        curves.append(np.interp(GRID, x, y))
        aucs.append(tpr_at_neg.mean())
        k = max(1, int(np.ceil(0.01 * nneg)))
        paucs.append(tpr_at_neg[:k].mean())
    return {"queries": int(keep.sum()), "auc": float(np.mean(aucs)), "pauc01": float(np.mean(paucs)),
            "tpr": np.mean(curves, axis=0)}


def load_labels(path: Path) -> dict:
    with path.open(encoding="utf-8", newline="") as stream:
        return {(r["dataset"], r["model"], r["group"], r["label"]): r for r in csv.DictReader(stream, delimiter="\t")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep", type=Path, default=ROOT / "cards/sweep_chunking_20261208")
    parser.add_argument("--cranfield", default="cranfield:/home/vincesz/data/cranfield")
    args = parser.parse_args()
    labels = load_labels(args.sweep / "labels.tsv")
    rows, lexical_done = [], set()

    def add(base: dict, result: dict | None) -> None:
        if result is None:
            return
        rows.append({**base, "queries": result["queries"], "auc": round(result["auc"], 5),
                     "pauc01": round(result["pauc01"], 5), "fpr": GRID_TEXT,
                     "tpr": " ".join(f"{v:.4f}" for v in result["tpr"])})

    for dataset_dir in sorted((args.sweep / "runs").iterdir()):
        dataset = dataset_dir.name
        for run_dir in sorted(dataset_dir.glob("*/*/*/")):
            try:
                read_run(run_dir)
            except (ValueError, FileNotFoundError):
                continue
            model, group = run_dir.parent.parent.name, run_dir.parent.name
            queries = [json.loads(line) for line in (run_dir / "queries.jsonl").read_text().splitlines()]
            qids = [q["qid"] for q in queries]
            qrels = read_qrels_tsv(run_dir / "qrels.tsv")
            text = run_dir / "text" / f"{model}.jsonl"
            if dataset not in lexical_done and text.is_file():
                docs = {d["doc_id"]: d["text"] for d in map(json.loads, text.open(encoding="utf-8"))}
                ids = sorted(docs)
                variants = {"full text": [docs[i] for i in ids]}
                if dataset == "cranfield":
                    titles = {d.doc_id: d.title for d in load_source(args.cranfield).iter_docs()}
                    variants["title + body"] = [f"{titles.get(i, '')} {docs[i]}" for i in ids]
                for label, texts in variants.items():
                    ranked = lexical_rankings(texts, [q["text"] for q in queries], len(ids))
                    for name, order in ranked.items():
                        add({"collection": dataset, "model": name, "group": "lexical", "lexical": True,
                             "chunker": label, "reduction": "-", "overlap": "no"},
                            roc(np.stack(order), qids, qrels, ids))
                lexical_done.add(dataset)
            qpath = run_dir / "queries" / f"{model}.f32.npy"
            if not qpath.is_file():
                continue
            qv = np.load(qpath)
            if len(qv) != len(qids):
                continue
            count = 0
            for matrix_path in sorted((run_dir / "vectors" / model).glob("**/docs.f32.npy")):
                ids = ids_of(matrix_path.parent / "docs.ids.tsv")
                label = str(matrix_path.parent.relative_to(run_dir / "vectors" / model))
                info = labels.get((dataset, model, group, label))
                if info is None:
                    print(f"skip (no label): {dataset} {model} {group} {label}", flush=True)
                    continue
                chunker = info["chunker"].replace("default (fixed:<model window>)", "fixed:window")
                scores = qv @ np.asarray(np.load(matrix_path, mmap_mode="r"), dtype=np.float32).T
                order = np.argsort(-scores, axis=1, kind="stable")
                add({"collection": dataset, "model": model, "group": group, "lexical": False, "chunker": chunker,
                     "reduction": info["reduction"], "overlap": "yes" if "overlap=" in chunker else "no"},
                    roc(order, qids, qrels, ids))
                count += 1
            print(f"{dataset} {model} {group}: {count} outputs", flush=True)

    code = Path(__file__).read_text(encoding="utf-8")
    out = args.sweep / "roc.json"
    out.write_text(json.dumps({
        "rows": rows,
        "meta": [
            {"label": "sweep_roc.py", "value": code, "type": "code", "lang": "python"},
            {"label": "Input", "value": "runs/*/ (vectors, queries, qrels.tsv), labels.tsv"},
            {"label": "FPR grid", "value": " ".join(f"{v:g}" for v in GRID)},
        ],
    }), encoding="utf-8")
    print(f"wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
