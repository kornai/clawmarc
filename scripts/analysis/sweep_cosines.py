#!/usr/bin/env python3
"""Pairwise cosine similarity between the document vectors of every sweep output, for the results dashboard.

AK's paper (clawmarc_wadl, Section 5, "Model comparison") reads how spread out a model's document vectors
are from the pairwise cosines of 20 documents (190 pairs): untuned xlm-roberta-base 0.996-1.000,
mBERT (profile 2) 0.839-0.991, bge-small (profile 1) 0.592-0.959, paraphrase-multilingual-mpnet
(profile 3) 0.156-0.903, and how much two models agree by the Spearman correlation of those 190 cosines.

This script does the same for every output (model, chunker, reduction) of the given sweeps:

  cosines.json    one row per output: over all document pairs of the collection, mean, standard
                  deviation and the 0/1/5/50/95/99/100th percentiles; and, like the paper, min and max
                  over the 190 pairs of 20 documents drawn with seed 20260907 (the same documents for
                  every output of a collection).
  agreement.json  per collection, the Spearman correlation between every two models of their pairwise
                  cosines over all document pairs, for one comparable output per model: fixed chunks at
                  the model's window without overlap, mean_tokw (bge-m3, jina-v3 and qwen3 at 512).

Vectors are L2-normalised first (they already are). With --truncate N, every output wider than N also gets
a row for its first N components, L2-normalised again (dim N, truncated true), and the agreement is also
computed with those truncated vectors (width "N"; narrower models unchanged). Output in --out, as {rows, meta}.

    myenv/bin/python scripts/analysis/sweep_cosines.py --out DIR SWEEP [SWEEP ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

SAMPLE_SEED, SAMPLE_SIZE = 20260907, 20
QUANTILES = (0, 0.01, 0.05, 0.5, 0.95, 0.99, 1)
QNAMES = ("min", "p01", "p05", "median", "p95", "p99", "max")
# The comparable output per model for the agreement matrix: fixed, no overlap, mean_tokw.
AGREE_CHUNKER = {"mpnet": ("default", "fixed:126"), "bge": ("fixed:510",), "mbert": ("fixed:510",),
                 "e5": ("fixed:508",), "bge-m3": ("fixed:512",), "jina-v3": ("fixed:512",), "qwen3": ("fixed:512",)}


def load_labels(path: Path) -> dict:
    with path.open(encoding="utf-8", newline="") as stream:
        return {(r["dataset"], r["model"], r["group"], r["label"]): r for r in csv.DictReader(stream, delimiter="\t")}


def ids_of(path: Path) -> list[str]:
    with path.open(encoding="utf-8", newline="") as stream:
        return [row["doc_id"] for row in csv.DictReader(stream, delimiter="\t")]


def latest_complete(group_dir: Path) -> Path | None:
    for manifest in sorted(group_dir.glob("*/manifest.json"), reverse=True):
        if json.loads(manifest.read_text(encoding="utf-8")).get("status") == "complete":
            return manifest.parent
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sweeps", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--truncate", type=int, help="also score outputs wider than N at their first N components")
    args = parser.parse_args()
    rows, agreement = [], []
    for sweep in args.sweeps:
        labels = load_labels(sweep / "labels.tsv")
        for dataset_dir in sorted((sweep / "runs").iterdir()):
            dataset = dataset_dir.name
            sample, upper, agree = None, None, defaultdict(dict)
            for group_dir in sorted(dataset_dir.glob("*/*/")):
                model, group = group_dir.parent.name, group_dir.name
                run_dir = latest_complete(group_dir)
                if run_dir is None:
                    continue
                for matrix_path in sorted((run_dir / "vectors" / model).glob("**/docs.f32.npy")):
                    label = str(matrix_path.parent.relative_to(run_dir / "vectors" / model))
                    info = labels.get((dataset, model, group, label))
                    if info is None:
                        continue
                    ids = ids_of(matrix_path.parent / "docs.ids.tsv")
                    order = np.argsort(ids)  # same document order for every output of a collection
                    x = np.asarray(np.load(matrix_path, mmap_mode="r"), dtype=np.float32)[order]
                    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
                    n = len(x)
                    if upper is None or len(upper[0]) != n * (n - 1) // 2:
                        upper = np.triu_indices(n, 1)
                        rng = np.random.default_rng(SAMPLE_SEED)
                        sample = np.sort(rng.choice(n, size=min(SAMPLE_SIZE, n), replace=False))
                    chunker = info["chunker"].replace("default (fixed:<model window>)", "fixed:window")
                    wanted = AGREE_CHUNKER.get(model, ())
                    comparable = info["reduction"] == "mean_tokw" and (info["chunker"].split(" ")[0] in wanted
                                                                       or info["chunker"] in wanted)
                    variants = [(x, False)]
                    if args.truncate and x.shape[1] > args.truncate:
                        t = x[:, :args.truncate].copy()
                        variants.append((t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12), True))
                    for v, truncated in variants:
                        cos = (v @ v.T)[upper]
                        small = (v[sample] @ v[sample].T)[np.triu_indices(len(sample), 1)]
                        q = np.quantile(cos, QUANTILES)
                        rows.append({
                            "collection": dataset, "model": model, "group": group, "chunker": chunker,
                            "reduction": info["reduction"], "overlap": "yes" if "overlap=" in chunker else "no",
                            "documents": n, "pairs": int(len(cos)), "dim": int(v.shape[1]), "truncated": truncated,
                            "mean": round(float(cos.mean()), 5), "std": round(float(cos.std()), 5),
                            **{name: round(float(val), 5) for name, val in zip(QNAMES, q)},
                            "sample20_min": round(float(small.min()), 5), "sample20_max": round(float(small.max()), 5),
                        })
                        if comparable:
                            ranks = rankdata(cos).astype(np.float32)
                            if not truncated:
                                agree["full"][model] = ranks
                            if args.truncate and (truncated or len(variants) == 1):
                                agree[str(args.truncate)][model] = ranks
                print(f"{sweep.name} {dataset} {model} {group}", flush=True)
            for width, ranks in agree.items():
                models = [m for m in AGREE_CHUNKER if m in ranks]
                for i, a in enumerate(models):
                    for b in models[i + 1:]:
                        rho = float(np.corrcoef(ranks[a], ranks[b])[0, 1])
                        agreement.append({"collection": dataset, "width": width, "model_a": a, "model_b": b,
                                          "spearman": round(rho, 4)})
    code = Path(__file__).read_text(encoding="utf-8")
    meta = [{"label": "sweep_cosines.py", "value": code, "type": "code", "lang": "python"},
            {"label": "Input", "value": " ".join(str(s) for s in args.sweeps) + " (runs/*/vectors, labels.tsv)"}]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cosines.json").write_text(json.dumps({"rows": rows, "meta": meta}), encoding="utf-8")
    (args.out / "agreement.json").write_text(json.dumps({"rows": agreement, "meta": meta}), encoding="utf-8")
    print(f"wrote {len(rows)} outputs and {len(agreement)} model pairs to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
