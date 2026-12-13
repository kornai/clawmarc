"""Document and query sets for the anchor (Fisher–Rao) compression experiment on MLDR-en.

Reads the MLDR-en split files and the already embedded MLDR-en runs (chunking sweep sample and
the eight same-topic subsets) and writes, under ``OUT/sets/``:

* ``train_articles.txt``: train positives that are *not* in the 200k corpus (their text exists
  only in ``train.jsonl.gz``), the documents to embed as a training-only corpus that is never
  indexed. Also ``train_articles_embedded.txt``: train positives that are already embedded.
* ``embed_ids.txt``: the ids to mint in positives mode (``train_articles.txt`` plus the already
  embedded train positives, so that one run carries the queries of every usable train query).
* ``excluded.txt``: test and dev positives (never in the training pool).
* ``pool_embedded.txt``: already embedded documents that are allowed in training, i.e. not a
  test or dev positive.
* ``summary.json``: the counts.

Usage: anchor_data.py OUT
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "anchors"))
from anchor_runs import embedded_runs  # noqa: E402

MLDR = ROOT / "data" / "mldr" / "mldr-v1.0-en"


def split_positives(split: str) -> dict[str, list[str]]:
    """Map each query of an MLDR-en split to its positive doc ids (text not kept)."""
    out = {}
    with gzip.open(MLDR / f"{split}.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            out[str(row["query_id"])] = [str(p["docid"]) for p in row["positive_passages"]]
    return out


def corpus_ids(cache: Path) -> set[str]:
    """Doc ids of the MLDR-en corpus, cached as a text file (reading the corpus takes minutes)."""
    if cache.is_file():
        return set(cache.read_text().split())
    ids = []
    with gzip.open(MLDR / "corpus.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            # docid is the first key; avoid parsing the full text
            start = line.index('"docid"')
            value = line[line.index('"', start + 7 + 1) + 1:]
            ids.append(value[:value.index('"')])
    cache.write_text("\n".join(ids) + "\n")
    return set(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    sets = args.out / "sets"
    sets.mkdir(parents=True, exist_ok=True)

    corpus = corpus_ids(sets / "corpus_ids.txt")
    train, dev, test = (split_positives(s) for s in ("train", "dev", "test"))
    train_pos = {d for ds in train.values() for d in ds}
    excluded = {d for ds in (*dev.values(), *test.values()) for d in ds}

    embedded: set[str] = set()
    for run in embedded_runs("bge"):  # every model was minted on the same id lists
        embedded |= set((run.dir / "docs.tsv").read_text().split("\n")[1:]) - {""}
    embedded = {line.split("\t")[0] for line in embedded}

    out_of_corpus = sorted(train_pos - corpus)
    train_embedded = sorted(train_pos & embedded)
    pool_embedded = sorted(embedded - excluded)
    assert not (train_pos & excluded), "a train positive is also a test/dev positive"

    write = lambda name, ids: (sets / name).write_text("".join(f"{i}\n" for i in ids))  # noqa: E731
    write("train_articles.txt", out_of_corpus)
    write("train_articles_embedded.txt", train_embedded)
    write("embed_ids.txt", sorted(set(out_of_corpus) | set(train_embedded)))
    write("excluded.txt", sorted(excluded))
    write("dev_qids.txt", sorted(dev))
    write("pool_embedded.txt", pool_embedded)
    summary = {
        "corpus_docs": len(corpus), "train_queries": len(train), "train_positives": len(train_pos),
        "train_positives_in_corpus": len(train_pos & corpus), "train_positives_out_of_corpus": len(out_of_corpus),
        "train_positives_embedded": len(train_embedded), "dev_queries": len(dev), "test_queries": len(test),
        "test_dev_positives": len(excluded), "embedded_docs": len(embedded),
        "embedded_test_dev_positives": len(embedded & excluded), "pool_embedded": len(pool_embedded),
        "embed_ids": len(set(out_of_corpus) | set(train_embedded)),
    }
    (sets / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
