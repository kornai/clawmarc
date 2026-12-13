#!/usr/bin/env python3
"""Data files for the results dashboard's same-topic MLDR-en section.

Reads the topic sweep (cards/topics_mldr_en_20261212) and, for reference, the chunking sweep's mldr-en
runs, and writes to --out:

  topic_samples.json   one row per topic: name, level, corpus articles, test / dev queries, documents
  topic_metrics.json   every topic output and BM25 / TF-IDF (scripts/analysis/sweep_metrics.py, metrics_full.csv),
                       plus the chunking sweep's mldr-en sample (4,000 random documents, 800 test
                       queries) with the same chunkers, as collection "mldr-en"
  topic_controls.json  per topic and output: topic and control metrics (scripts/topic_subsets/topic_controls.py) and
                       the share of queries whose relevant article ranks lower / higher in the topic
                       collection than in its control
  roc.json             the chunking sweep's roc.json with the topic sweep's ROC rows added
  d768.json            every output of bge-m3, jina-v3 and qwen3 in both sweeps scored with its vectors truncated
                       to 768 components and L2-normalised again (metrics_full_d768.csv)

Rows of topic_metrics and topic_controls carry width "full" (each model's own width) or "768" (the
1,024-dimensional models truncated to 768, from metrics_full_d768.csv and controls_d768/).

    myenv/bin/python scripts/topic_subsets/topic_dashboard_data.py --out DIR
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOPICS = ROOT / "cards/topics_mldr_en_20261212"
CHUNKING = ROOT / "cards/sweep_chunking_20261208"
METRICS = {"nDCG@10": "ndcg10", "MAP": "map", "P@10": "p10", "R@10": "r10", "R@100": "r100", "Hit@1": "hit1", "MRR@10": "mrr10"}
# The chunking sweep's outputs that match the topic sweep's chunkers (fixed, no overlap).
SAME_CHUNKERS = {"default (fixed:<model window>)", "fixed:510", "fixed:508", "fixed:512", "fixed:8190", "fixed:8192"}


def read_tsv(path: Path, delimiter: str = "\t") -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def output_name(model: str, group: str, reduction: str) -> str:
    """Short row name: the model, plus 512 / 8k for the long-context models and the truncation."""
    if model in ("bm25", "tfidf"):
        return {"bm25": "BM25", "tfidf": "TF-IDF"}[model]
    if group == "c512":
        return f"{model} · 512"
    if group == "c8k":
        return f"{model} · 8k" + (", first chunk" if reduction.startswith("first") else "")
    return model


def metric_rows(sweep: Path, collection_of, width: str = "full", all_chunkers: bool = False) -> list[dict]:
    labels = {(r["dataset"], r["model"], r["group"], r["label"]): r for r in read_tsv(sweep / "labels.tsv")}
    rows = []
    name = "metrics_full.csv" if width == "full" else f"metrics_full_d{width}.csv"
    for r in read_tsv(sweep / name, ","):
        collection = collection_of(r["dataset"])
        if collection is None:
            continue
        lexical = r["group"] == "lexical"
        if lexical:
            if r["label"] != "full text":
                continue
            chunker, reduction = "full text", "-"
        else:
            info = labels[(r["dataset"], r["model"], r["group"], r["label"])]
            if not all_chunkers and (info["chunker"] not in SAME_CHUNKERS or info["reduction"] not in ("mean_tokw", "first")):
                continue
            chunker = info["chunker"].replace("default (fixed:<model window>)", "fixed:126")
            reduction = info["reduction"]
        rows.append({"collection": collection, "model": r["model"], "group": r["group"], "lexical": lexical, "width": width,
                     "overlap": "yes" if "overlap=" in chunker else "no",
                     "output": output_name(r["model"], r["group"], reduction), "chunker": chunker,
                     "reduction": reduction, "queries": int(r["queries"]),
                     **{key: round(float(r[name]), 4) for name, key in METRICS.items() if name in r}})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = [{"label": "topic_dashboard_data.py", "value": Path(__file__).read_text(encoding="utf-8"),
             "type": "code", "lang": "python"}]

    def write(name: str, rows: list[dict], source: str) -> None:
        (args.out / name).write_text(json.dumps({"rows": rows, "meta": meta + [{"label": "Input", "value": source}]}),
                                     encoding="utf-8")
        print(f"{name}: {len(rows)} rows")

    samples = []
    for r in read_tsv(TOPICS / "samples/topics.tsv"):
        summary = json.loads((TOPICS / "samples" / r["slug"] / "summary.json").read_text(encoding="utf-8"))
        samples.append({"collection": r["slug"], "topic": r["topic"], "level": 1 if summary["column"] == "main_topic" else 2,
                        "articles": int(r["topic_articles"]), "test": int(r["test"]), "dev": int(r["dev"]),
                        "queries": int(r["queries"]), "documents": int(r["documents"])})
    write("topic_samples.json", samples, "cards/topics_mldr_en_20261212/samples (topics.tsv, */summary.json)")
    slugs = {s["collection"] for s in samples}

    rows = metric_rows(TOPICS, lambda d: d if d in slugs else None)
    rows += metric_rows(CHUNKING, lambda d: "mldr-en" if d == "mldr-en" else None)
    rows += metric_rows(TOPICS, lambda d: d if d in slugs else None, "768")
    rows += metric_rows(CHUNKING, lambda d: "mldr-en" if d == "mldr-en" else None, "768")
    write("topic_metrics.json", rows, "metrics_full.csv and labels.tsv of cards/topics_mldr_en_20261212 "
          "and (collection mldr-en) cards/sweep_chunking_20261208")

    labels = {(r["dataset"], r["model"], r["group"], r["label"]): r for r in read_tsv(TOPICS / "labels.tsv")}
    merged = {}
    for folder, width in (("controls", "full"), ("controls_d768", "768")):
        merged.update(control_rows(TOPICS / folder, width, labels))
    write("topic_controls.json", list(merged.values()), "cards/topics_mldr_en_20261212/controls and controls_d768 "
          "(retrieval.csv, ranks.tsv), labels.tsv")

    d768 = metric_rows(CHUNKING, lambda d: d, "768", all_chunkers=True)
    d768 += metric_rows(TOPICS, lambda d: d if d in slugs else None, "768", all_chunkers=True)
    write("d768.json", d768, "metrics_full_d768.csv and labels.tsv of cards/sweep_chunking_20261208 and "
          "cards/topics_mldr_en_20261212")

    roc = json.loads((CHUNKING / "roc.json").read_text(encoding="utf-8"))
    extra = json.loads((TOPICS / "roc.json").read_text(encoding="utf-8"))
    roc["rows"] += extra["rows"]
    roc["meta"] = [m if m["label"] != "Input" else {"label": "Input", "value": m["value"] + "; topic collections from "
                   "cards/topics_mldr_en_20261212 (the same script, --sweep), merged by topic_dashboard_data.py"}
                   for m in roc["meta"]]
    (args.out / "roc.json").write_text(json.dumps(roc), encoding="utf-8")
    print(f"roc.json: {len(roc['rows'])} rows")
    return 0


def control_rows(folder: Path, width: str, labels: dict) -> dict:
    counts = defaultdict(lambda: [0, 0, 0])
    for r in read_tsv(folder / "ranks.tsv"):
        a, b = int(r["rank_topic"]), int(r["rank_control"])
        c = counts[(r["dataset"], r["model"], r["group"], r["label"], r["method"])]
        c[0] += a > b
        c[1] += a < b
        c[2] += 1
    merged = {}
    for r in read_tsv(folder / "retrieval.csv", ","):
        key = (r["dataset"], r["model"], r["group"], r["label"], r["method"])
        if key not in merged:
            if r["method"] == "dense":
                info = labels[(r["dataset"], r["model"], r["group"], r["label"])]
                model, group, reduction = r["model"], r["group"], info["reduction"]
                chunker = info["chunker"].replace("default (fixed:<model window>)", "fixed:126")
            else:
                model, group, reduction, chunker = r["method"], "lexical", "-", "full text"
            worse, better, n = counts[key]
            merged[key] = {"collection": r["dataset"], "model": model, "group": group, "lexical": r["method"] != "dense", "width": width,
                           "output": output_name(model, group, reduction), "chunker": chunker, "reduction": reduction,
                           "documents": int(r["documents"]), "queries": int(r["queries"]),
                           "lower": round(worse / n, 4), "higher": round(better / n, 4)}
        for name, key2 in METRICS.items():
            if name in r:
                merged[key][f"{key2}_{r['collection']}"] = round(float(r[name]), 4)
    return {(width, *key): row for key, row in merged.items()}


if __name__ == "__main__":
    sys.exit(main())
