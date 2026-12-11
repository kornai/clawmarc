"""Fix the document samples of the chunking sweep once, so every model mints the same documents.

Writes, per collection, under OUT/<name>/:

  ids.txt        the sampled document ids, one per line (input to ``mint --sample ids:FILE``)
  queries.jsonl  the queries the cards are evaluated with ({"qid", "text"})
  qrels.tsv      qid, doc_id, grade for the sampled documents
  summary.json   counts and how the sample was drawn

Collections:

  mldr-en, mldr-de, mldr-ar  every query of the MLDR split with its positive documents,
                             topped up with random corpus documents to the requested size
  newreuters                 AK's NewReuters5000 sample, rebuilt with src/run_ir_experiments.py
                             (same reservoir sampler and seed). AK's 100 title queries are saved
                             as ak_queries.jsonl (story id and topic codes only: RCV1 text may
                             not be redistributed, so the headlines are read from the local
                             corpus when needed); mintkit evaluates RCV1 with its own topic
                             queries.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from mintkit.sources import load_source, select


def write_sample(out: Path, ids: list[str], queries, qrels: dict[str, dict[str, int]], summary: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    kept = set(ids)
    (out / "ids.txt").write_text("".join(f"{doc_id}\n" for doc_id in ids), encoding="utf-8")
    with (out / "queries.jsonl").open("w", encoding="utf-8") as handle:
        for query in queries:
            handle.write(json.dumps({"qid": query.qid, "text": query.text}, ensure_ascii=False) + "\n")
    rows = [(qid, doc_id, grade) for qid, judged in qrels.items() for doc_id, grade in judged.items() if doc_id in kept]
    (out / "qrels.tsv").write_text("".join(f"{q}\t{d}\t{g}\n" for q, d, g in sorted(rows)), encoding="utf-8")
    summary = {**summary, "documents": len(ids), "queries": len(queries),
               "judged_relevant_in_sample": sum(1 for *_, g in rows if g > 0)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"{out.name}: {json.dumps(summary)}")


def mldr(out: Path, language: str, size: int, split: str, seed: int) -> None:
    if (out / "ids.txt").exists():
        print(f"{out.name}: exists, skipped")
        return
    source = load_source(f"mldr:{language}", mode="corpus")
    queries, qrels = source.queries(split), source.qrels(split)
    judged = [q for q in queries if any(g > 0 for g in qrels.get(q.qid, {}).values())]
    positives = {d for q in judged for d, g in qrels[q.qid].items() if g > 0}
    distractors = size - len(positives)
    if distractors < 0:
        raise SystemExit(f"mldr:{language} {split} has {len(positives)} positives, more than the sample size {size}")
    spec = f"qrels:{len(judged)}+{distractors}"
    selection = select(source, spec, split=split, seed=seed)
    ids = [doc.doc_id for doc in selection.iter_docs()]
    write_sample(out, ids, selection.queries, selection.qrels,
                 {"source": f"mldr:{language}", "split": split, "sample": spec, "seed": seed,
                  "positives": len(positives), "distractors": distractors})


def newreuters(out: Path, root: Path, size: int, queries: int, seed: int) -> None:
    if (out / "ids.txt").exists():
        print(f"{out.name}: exists, skipped")
        return
    spec = importlib.util.spec_from_file_location("ak_ir", Path(__file__).resolve().parents[1] / "src/run_ir_experiments.py")
    ak = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ak)
    # Exactly AK's selection (run_ir_experiments.main): reservoir sample, then title queries
    # among documents whose topic occurs at least 3 times in the sample.
    docs = ak.parse_newreuters(root, size, seed)
    from collections import Counter
    import random
    counts = Counter(t for d in docs for t in d["topics"])
    eligible = [d for d in docs if any(counts[t] >= 3 for t in d["topics"])]
    ak_queries = random.Random(seed).sample(eligible, min(queries, len(eligible)))

    source = load_source(f"newreuters:{root}")
    split = "topics"
    ids = [d["id"] for d in docs]
    selection = select(source, "all", split=split, seed=seed)
    kept = set(ids)
    qrels = {qid: {d: g for d, g in judged.items() if d in kept} for qid, judged in selection.qrels.items()}
    qrels = {qid: judged for qid, judged in qrels.items() if judged}
    topic_queries = [q for q in selection.queries if q.qid in qrels]
    write_sample(out, ids, topic_queries, qrels,
                 {"source": f"newreuters:{root}", "split": split, "seed": seed,
                  "sample": "AK NewReuters5000 (src/run_ir_experiments.py parse_newreuters)",
                  "note": "topic queries before mintkit's --topic-min/max-docs filters; the run's queries.jsonl is final"})
    with (out / "ak_queries.jsonl").open("w", encoding="utf-8") as handle:
        for d in ak_queries:
            # no headline text: RCV1 may not be redistributed (the repository is public)
            handle.write(json.dumps({"qid": d["id"], "topics": d["topics"]}, ensure_ascii=False) + "\n")

    # Check against the paper: AK's BM25 proxy-MAP on this sample was 0.442.
    bm = ak.bm25_matrix([d["text"] for d in docs], [d["title"] for d in ak_queries])
    check = ak.proxy_metrics(bm, ak_queries, docs)
    print(f"newreuters: AK BM25 proxy-MAP {check['proxy_MAP']:.3f} (paper: 0.442)")
    summary = json.loads((out / "summary.json").read_text())
    summary["ak_bm25_proxy_map"] = check["proxy_MAP"]
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mldr", nargs="+", default=["en:4000", "de:2000", "ar:2000"], metavar="LANG:SIZE")
    parser.add_argument("--mldr-split", default="test")
    parser.add_argument("--reuters", type=Path, help="RCV1 directory with the daily zips (skipped if not given)")
    parser.add_argument("--seed", type=int, default=20260910)
    args = parser.parse_args()
    for item in args.mldr:
        language, _, size = item.partition(":")
        mldr(args.out / f"mldr-{language}", language, int(size), args.mldr_split, args.seed)
    if args.reuters:
        newreuters(args.out / "newreuters", args.reuters, 5000, 100, args.seed)


if __name__ == "__main__":
    sys.exit(main())
