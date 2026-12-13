"""Fix the document samples of the same-topic MLDR-en sweep (plan: Blackboard/CLAUDE_mldr_topic_subsets_plan_20261212.md).

For each of 8 topics (5 subtopics, 3 main topics, from data/mldr/topics/en_topics.tsv) it keeps every
MLDR-en test and dev query whose relevant article belongs to the topic, and a document sample of
SIZE articles: those relevant articles plus a seeded random draw of the topic's other articles.
Train queries are never used (several of the evaluated models were trained on MLDR train).

Writes, per topic, under OUT/<slug>/ (same files as scripts/chunking_sweep/sweep_samples.py):

  ids.txt        the sampled document ids, relevant articles first (input to ``mint --sample ids:FILE``)
  queries.jsonl  the topic's queries ({"qid", "text", "split"})
  qrels.tsv      qid, doc_id, grade
  summary.json   counts and how the sample was drawn

and OUT/topics.tsv, one row per topic. Existing samples are kept, so the script can be rerun.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from mintkit.sources import load_source

ROOT = Path(__file__).resolve().parents[2]
TOPICS_TSV = ROOT / "data/mldr/topics/en_topics.tsv"

# slug -> (column of en_topics.tsv, value, display name)
TOPICS = {
    "geo-settlements": ("topic", "2::5::geography::human_settlements", "geography › human settlements"),
    "geo-countries": ("topic", "2::2::geography::continents_and_regions_countries", "geography › continents and regions, countries"),
    "people-leaders": ("topic", "0::0::people::leaders_and_politicians", "people › leaders and politicians"),
    "people-musicians": ("topic", "0::5::people::musicians", "people › musicians"),
    "history-modern": ("topic", "1::6::history::modern_history", "history › modern history"),
    "everyday-life": ("main_topic", "everyday_life", "everyday life"),
    "technology": ("main_topic", "technology", "technology"),
    "science": ("main_topic", "science", "science"),
}
SPLITS = ("test", "dev")


def topic_members(column: str, value: str) -> list[str]:
    """The ids of the corpus articles of one topic, in en_topics.tsv order."""
    with TOPICS_TSV.open(encoding="utf-8", newline="") as stream:
        return [row["doc_id"] for row in csv.DictReader(stream, delimiter="\t") if row[column] == value]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--size", type=int, default=2000, help="documents per topic (default 2000)")
    parser.add_argument("--min-queries", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--topics", nargs="+", choices=list(TOPICS), default=list(TOPICS))
    args = parser.parse_args()

    source = load_source("mldr:en", split="+".join(SPLITS))
    queries = {}  # qid -> (split, text, relevant doc)
    for split in SPLITS:
        qrels = source.qrels(split)
        for query in source.queries(split):
            (doc_id,) = [d for d, grade in qrels[query.qid].items() if grade > 0]  # MLDR: one relevant article each
            queries[query.qid] = (split, query.text, doc_id)
    by_doc = {doc_id: qid for qid, (_, _, doc_id) in queries.items()}

    rows = []
    for slug in args.topics:
        column, value, name = TOPICS[slug]
        out = args.out / slug
        if (out / "summary.json").exists():
            print(f"{slug}: exists, kept")
            rows.append(json.loads((out / "summary.json").read_text(encoding="utf-8")))
            continue
        members = topic_members(column, value)
        if not members:
            raise SystemExit(f"{slug}: no articles with {column} = {value}")
        positives = [doc_id for doc_id in members if doc_id in by_doc]
        topic_qids = [by_doc[doc_id] for doc_id in positives]
        if len(topic_qids) < args.min_queries:
            raise SystemExit(f"{slug}: only {len(topic_qids)} test and dev queries (< {args.min_queries})")
        others = [doc_id for doc_id in members if doc_id not in by_doc]
        count = args.size - len(positives)
        if count > len(others):
            raise SystemExit(f"{slug}: only {len(others)} other articles for {count} random documents")
        # Seeded per topic, so adding or dropping a topic does not change the others.
        distractors = random.Random(f"{args.seed}:{slug}").sample(others, count)

        out.mkdir(parents=True, exist_ok=True)
        ids = positives + distractors
        (out / "ids.txt").write_text("".join(f"{doc_id}\n" for doc_id in ids), encoding="utf-8")
        with (out / "queries.jsonl").open("w", encoding="utf-8") as stream:
            for qid in topic_qids:
                split, text, _ = queries[qid]
                stream.write(json.dumps({"qid": qid, "text": text, "split": split}, ensure_ascii=False) + "\n")
        (out / "qrels.tsv").write_text(
            "".join(f"{qid}\t{queries[qid][2]}\t1\n" for qid in sorted(topic_qids)), encoding="utf-8")
        splits = [queries[qid][0] for qid in topic_qids]
        summary = {
            "slug": slug, "topic": name, "column": column, "value": value, "source": "mldr:en",
            "split": "+".join(SPLITS), "seed": args.seed, "topic_articles": len(members),
            "queries": len(topic_qids), "test": splits.count("test"), "dev": splits.count("dev"),
            "positives": len(positives), "distractors": len(distractors), "documents": len(ids),
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"{slug}: {json.dumps(summary)}")
        rows.append(summary)

    fields = ["slug", "topic", "topic_articles", "test", "dev", "queries", "documents"]
    with (args.out / "topics.tsv").open("w", encoding="utf-8") as stream:
        stream.write("\t".join(fields) + "\n")
        for row in rows:
            stream.write("\t".join(str(row[field]) for field in fields) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
