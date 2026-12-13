"""Assign every English MLDR corpus article to a Wikipedia topic with the word-frequency topic models.

    python scripts/topic_subsets/mldr_topics.py download
    python scripts/topic_subsets/mldr_topics.py lemmatize --words 2500 --procs 7
    python scripts/topic_subsets/mldr_topics.py classify
    python scripts/topic_subsets/mldr_topics.py all            # the three in order; resumable
    until python scripts/topic_subsets/mldr_topics.py all; do sleep 5; done   # restart after a stalled batch

Topic models: ~/project/topic_models/en_topic_models.json (89 subtopics, word -> P(w|T), built from
spaCy en_core_web_sm lemmas of Wikipedia vital articles, stopwords and non-alphabetic tokens dropped)
and en_general_freqs_normalized.json (P(w|G)). Scoring follows VizslaDocumentClassifier.classify in
~/project/jetson_document_classifier_test.ipynb:

    score(T) = sum over lemmas w of count(w) * log(alpha * P(w|G) + (1 - alpha) * P(w|T))

with alpha = 0.05, P(w|G) = 1e-8 for words missing from the general model and P(w|T) = 0 for words
missing from the topic. Lemmas are taken the same way (lowercased lemma_, is_alpha, not is_stop),
but only from the first --words whitespace-separated words of each article, with the parser and
NER switched off (they do not change lemmas).

Outputs in data/mldr/topics/:
  lemmas/shard_NNNNN.jsonl.gz  per-article lemma counts, --shard articles per shard (resumable)
  en_topics.tsv                doc_id, lemmas, topic, score, runner_up, runner_up_score,
                               margin (score gap per lemma), third, main_topic, main_runner_up
  en_topic_scores.npy          float32 [articles x 89] scores, rows in en_topics.tsv order
  en_topic_names.json          the 89 topic keys, column order of the scores
  en_topic_summary.tsv         per topic: articles, articles as runner-up, test and dev queries
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MLDR = ROOT / "data" / "mldr" / "mldr-v1.0-en"
OUT = ROOT / "data" / "mldr" / "topics"
MODELS = Path.home() / "project" / "topic_models"
ALPHA = 0.05
UNKNOWN = 1e-8


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def download() -> None:
    from huggingface_hub import hf_hub_download
    for name in ("corpus", "test", "dev"):
        if (MLDR / f"{name}.jsonl.gz").is_file():
            continue
        log(f"downloading {name}.jsonl.gz …")
        hf_hub_download(repo_id="Shitao/MLDR", repo_type="dataset", filename=f"mldr-v1.0-en/{name}.jsonl.gz",
                        local_dir=MLDR.parent)
    log("downloads present")


def corpus_rows():
    with gzip.open(MLDR / "corpus.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            yield str(row["docid"]), row["text"]


_NLP = None
MAX_CHARS = 60_000   # cap per article after the word cut, against pathological "words"


def _init_worker() -> None:
    global _NLP
    import spacy
    _NLP = spacy.load("en_core_web_sm", disable=["ner", "parser"])
    _NLP.max_length = 2 * MAX_CHARS


def _lemmatize_batch(batch: list[tuple[int, str, str]]) -> list[tuple[int, dict]]:
    out = []
    for i, doc_id, text in batch:
        try:
            doc = _NLP(text)
            counts = Counter(t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop)
            out.append((i, {"doc_id": doc_id, "tokens": len(doc), "counts": counts}))
        except Exception as exc:  # keep the article, with no lemmas, rather than stop the run
            out.append((i, {"doc_id": doc_id, "tokens": 0, "counts": {}, "error": repr(exc)[:200]}))
    return out


def lemmatize(words: int, procs: int, shard: int, batch: int, timeout: int) -> None:
    """Own process pool (spawned workers, ordered imap) instead of spaCy's n_process, which deadlocked
    once after 75k articles. A batch that takes longer than `timeout` seconds stops the run with exit
    code 3; finished shards stay, so a restart resumes."""
    import multiprocessing as mp
    lem_dir = OUT / "lemmas"
    lem_dir.mkdir(parents=True, exist_ok=True)
    done = {int(p.name.split("_")[1].split(".")[0]) for p in lem_dir.glob("shard_*.jsonl.gz")}
    log(f"{len(done)} shards already done")

    def batches():
        cur = []
        for i, (doc_id, text) in enumerate(corpus_rows()):
            if i // shard in done:
                continue
            cur.append((i, doc_id, " ".join(text.split()[:words])[:MAX_CHARS]))
            if len(cur) == batch:
                yield cur
                cur = []
        if cur:
            yield cur

    def flush(idx, rows):
        tmp = lem_dir / f"shard_{idx:05d}.jsonl.gz.tmp"
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, lem_dir / f"shard_{idx:05d}.jsonl.gz")

    buf, cur, t0, n, errors = [], None, time.time(), 0, 0
    with mp.get_context("spawn").Pool(procs, initializer=_init_worker) as pool:
        it = pool.imap(_lemmatize_batch, batches())
        while True:
            try:
                results = it.next(timeout=timeout)
            except StopIteration:
                break
            except mp.TimeoutError:
                log(f"no result for {timeout}s; stopping (rerun resumes after shard {cur})")
                pool.terminate()
                sys.exit(3)
            for i, row in results:
                idx = i // shard
                if cur is not None and idx != cur:
                    flush(cur, buf)
                    buf = []
                    log(f"shard {cur} written; {n:,} articles this run, {n / (time.time() - t0):.1f}/s, "
                        f"{errors} errors")
                cur = idx
                errors += "error" in row
                buf.append(row)
                n += 1
    if buf:
        flush(cur, buf)
    log(f"lemmatized {n:,} articles in {(time.time() - t0) / 3600:.2f} h, {errors} errors")


def query_counts() -> dict[str, dict[str, int]]:
    """doc_id -> {split: number of queries whose positive it is} for the local test and dev splits."""
    out: dict[str, dict[str, int]] = {}
    for split in ("test", "dev"):
        path = MLDR / f"{split}.jsonl.gz"
        if not path.is_file():
            continue
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                for p in row["positive_passages"]:
                    c = out.setdefault(str(p["docid"]), {})
                    c[split] = c.get(split, 0) + 1
    return out


def classify() -> None:
    from scipy import sparse
    topics = json.loads((MODELS / "en_topic_models.json").read_text())
    general = json.loads((MODELS / "en_general_freqs_normalized.json").read_text())
    names = list(topics)
    vocab = sorted(set().union(*topics.values()))
    index = {w: j for j, w in enumerate(vocab)}
    pg = np.array([general.get(w, UNKNOWN) for w in vocab], dtype=np.float64)
    table = np.empty((len(vocab), len(names)), dtype=np.float64)
    for k, name in enumerate(names):
        pt = np.zeros(len(vocab))
        for w, p in topics[name].items():
            pt[index[w]] = p
        table[:, k] = np.log(ALPHA * pg + (1 - ALPHA) * pt)
    log(f"{len(names)} topics, {len(vocab):,} topic words")

    ids, ntok, nlem, rows, cols, vals, const = [], [], [], [], [], [], []
    shards = sorted((OUT / "lemmas").glob("shard_*.jsonl.gz"))
    for path in shards:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                i = len(ids)
                ids.append(r["doc_id"])
                ntok.append(r["tokens"])
                nlem.append(sum(r["counts"].values()))
                c0 = 0.0
                for w, c in r["counts"].items():
                    j = index.get(w)
                    if j is None:   # same additive term for every topic: ALPHA * P(w|G)
                        c0 += c * math.log(ALPHA * general.get(w, UNKNOWN))
                    else:
                        rows.append(i); cols.append(j); vals.append(c)
                const.append(c0)
    log(f"{len(ids):,} articles from {len(shards)} shards")
    X = sparse.csr_matrix((np.array(vals, dtype=np.float64), (rows, cols)), shape=(len(ids), len(vocab)))
    S = X @ table + np.array(const)[:, None]

    order = np.argsort(-S, axis=1)[:, :3]
    top = np.take_along_axis(S, order, axis=1)
    main = [n.split("::")[2] for n in names]
    nl = np.maximum(np.array(nlem), 1)
    margin = (top[:, 0] - top[:, 1]) / nl

    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "en_topic_scores.npy", S.astype(np.float32))
    (OUT / "en_topic_names.json").write_text(json.dumps(names, indent=1) + "\n")
    with open(OUT / "en_topics.tsv", "w") as f:
        f.write("doc_id\ttokens\tlemmas\ttopic\tscore\trunner_up\trunner_up_score\tmargin\tthird\tmain_topic\tmain_runner_up\n")
        for i, d in enumerate(ids):
            a, b, c = order[i]
            # main runner-up: the best-scoring topic under a different main topic
            other = next(k for k in np.argsort(-S[i]) if main[k] != main[a])
            f.write(f"{d}\t{ntok[i]}\t{nlem[i]}\t{names[a]}\t{top[i, 0]:.2f}\t{names[b]}\t{top[i, 1]:.2f}\t"
                    f"{margin[i]:.5f}\t{names[c]}\t{main[a]}\t{main[other]}\n")

    qc = query_counts()
    best = Counter(names[order[i, 0]] for i in range(len(ids)))
    second = Counter(names[order[i, 1]] for i in range(len(ids)))
    qt, qd = Counter(), Counter()
    for i, d in enumerate(ids):
        t = names[order[i, 0]]
        qt[t] += qc.get(d, {}).get("test", 0)
        qd[t] += qc.get(d, {}).get("dev", 0)
    with open(OUT / "en_topic_summary.tsv", "w") as f:
        f.write("topic\tarticles\trunner_up_of\ttest_queries\tdev_queries\n")
        for name in names:
            f.write(f"{name}\t{best[name]}\t{second[name]}\t{qt[name]}\t{qd[name]}\n")
    log(f"wrote {OUT}/en_topics.tsv, en_topic_scores.npy, en_topic_summary.tsv")
    for name, n in best.most_common(15):
        log(f"  {n:7,}  {name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["download", "lemmatize", "classify", "all"])
    ap.add_argument("--words", type=int, default=2500, help="whitespace words per article to lemmatize")
    ap.add_argument("--procs", type=int, default=7)
    ap.add_argument("--shard", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=32, help="articles per worker task")
    ap.add_argument("--timeout", type=int, default=600, help="seconds to wait for one batch before stopping")
    a = ap.parse_args()
    if a.step in ("download", "all"):
        download()
    if a.step in ("lemmatize", "all"):
        lemmatize(a.words, a.procs, a.shard, a.batch, a.timeout)
    if a.step in ("classify", "all"):
        classify()


if __name__ == "__main__":
    sys.exit(main())
