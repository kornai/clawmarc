"""Are same-topic MLDR subsets harder? BM25 and e5 on the original queries, topic vs random distractors.

    python scripts/topic_subsets/mldr_topic_subsets.py --topics 2::5 2::2 0::0 1::6 --n 4000

For each topic (prefix of its key in data/mldr/topics/en_topic_names.json, e.g. "2::5"):
  queries  the en test and dev queries whose (single) relevant article is in the topic
  topic    corpus = those relevant articles + random other articles of the same topic, --n in all
  random   corpus = the same relevant articles + random articles of the whole corpus, --n in all
           (one shared random pool, so the control differs between topics only in its positives)
  full     BM25 only: the whole topic
Same queries and relevant articles in topic and random, so a difference comes from the distractors.

BM25: synth_lib's document BM25 (k1 1.2, b 0.75, same tokens()). e5: intfloat/multilingual-e5-base,
the sweep's fixed:508 setup (508-token windows of e5's tokenizer, "passage: " prefix, a document scores
as its best window; checked against the sweep's stored vectors with --check). Chunk vectors are cached
in data/mldr/topics/e5_chunks/ so topics share them.

Output: data/mldr/topics/subsets/summary.tsv (and per-query ranks in ranks.tsv).
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "synthetic_queries"))
from synth_lib import tokens  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MLDR = ROOT / "data" / "mldr" / "mldr-v1.0-en"
TOP = ROOT / "data" / "mldr" / "topics"
CACHE = TOP / "e5_chunks"
OUT = TOP / "subsets"
WINDOW = 508


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------- data ----------

def load_topics():
    import csv
    with open(TOP / "en_topics.tsv") as f:
        return {r["doc_id"]: r["topic"] for r in csv.DictReader(f, delimiter="\t")}


def load_queries():
    qs = []
    for split in ("test", "dev"):
        with gzip.open(MLDR / f"{split}.jsonl.gz", "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                pos = [str(p["docid"]) for p in r["positive_passages"]]
                qs.append({"qid": str(r["query_id"]), "split": split, "text": r["query"], "pos": pos})
    return qs


def load_texts(ids: set[str]) -> dict[str, str]:
    out = {}
    with gzip.open(MLDR / "corpus.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["docid"] in ids:
                out[r["docid"]] = r["text"]
    return out


# ---------- BM25 ----------

class BM25:
    def __init__(self, texts: dict[str, str], k1=1.2, b=0.75):
        from collections import Counter
        import math
        self.ids = list(texts)
        self.post = defaultdict(list)
        lens = []
        for i, d in enumerate(self.ids):
            tf = Counter(tokens(texts[d]))
            lens.append(sum(tf.values()))
            for w, c in tf.items():
                self.post[w].append((i, c))
        n = len(self.ids)
        self.idf = {w: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for w, p in self.post.items()}
        avg = sum(lens) / n
        self.norm = np.array([k1 * (1 - b + b * l / avg) for l in lens])
        self.k1 = k1

    def rank_of(self, query: str, doc: str) -> int:
        s = np.zeros(len(self.ids))
        for w in set(tokens(query)):
            if w in self.idf:
                idx, tf = zip(*self.post[w])
                tf = np.array(tf, dtype=float)
                s[list(idx)] += self.idf[w] * tf * (self.k1 + 1) / (tf + self.norm[list(idx)])
        target = s[self.ids.index(doc)] if doc in self._pos else None
        return int((s > target).sum()) + 1 if target is not None and target > 0 else 10 ** 6

    def prepare(self, docs):
        self._pos = set(docs)


# ---------- e5 ----------

class E5:
    def __init__(self, device="cuda"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer("intfloat/multilingual-e5-base", device=device)
        self.model.max_seq_length = 512
        if device.startswith("cuda"):
            self.model.half()
        self.tok = self.model.tokenizer
        CACHE.mkdir(parents=True, exist_ok=True)
        self.vecs: dict[str, np.ndarray] = {}
        for p in sorted(CACHE.glob("part_*.npz")):
            z = np.load(p, allow_pickle=True)
            for d, v in zip(z["ids"], z["vecs"]):
                self.vecs[str(d)] = v

    def windows(self, text: str) -> list[str]:
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        return [self.tok.decode(ids[i:i + WINDOW]) for i in range(0, max(len(ids), 1), WINDOW)]

    def ensure(self, texts: dict[str, str], batch=64):
        todo = [d for d in texts if d not in self.vecs]
        if not todo:
            return
        log(f"e5: encoding {len(todo):,} documents")
        t0, new = time.time(), {}
        for k in range(0, len(todo), 500):
            part = todo[k:k + 500]
            chunks, owner = [], []
            for d in part:
                for w in self.windows(texts[d]):
                    chunks.append("passage: " + w)
                    owner.append(d)
            V = self.model.encode(chunks, batch_size=batch, normalize_embeddings=True, convert_to_numpy=True)
            V = V.astype(np.float16)
            by = defaultdict(list)
            for d, v in zip(owner, V):
                by[d].append(v)
            for d in part:
                new[d] = np.stack(by[d])
            log(f"  {k + len(part):,}/{len(todo):,} documents, {len(chunks)} chunks in this part, "
                f"{(k + len(part)) / (time.time() - t0):.1f} docs/s")
        n = len(list(CACHE.glob("part_*.npz")))
        np.savez(CACHE / f"part_{n:04d}.npz", ids=np.array(list(new), dtype=object),
                 vecs=np.array(list(new.values()), dtype=object), allow_pickle=True)
        self.vecs.update(new)

    def ranker(self, docs: list[str]):
        rows, owner = [], []
        for i, d in enumerate(docs):
            rows.append(self.vecs[d].astype(np.float32))
            owner.extend([i] * len(self.vecs[d]))
        M, owner = np.concatenate(rows), np.array(owner)
        index = {d: i for i, d in enumerate(docs)}

        def rank_of(qvec, doc):
            sims = M @ qvec
            best = np.full(len(docs), -np.inf)
            np.maximum.at(best, owner, sims)
            return int((best > best[index[doc]]).sum()) + 1
        return rank_of

    def queries(self, texts):
        return self.model.encode(["query: " + t for t in texts], normalize_embeddings=True,
                                 convert_to_numpy=True).astype(np.float32)


def check(e5: E5):
    """Compare our chunk vectors with the sweep's stored fixed:508 vectors on a few sample documents."""
    from synth_lib import chunk_dir, read_chunks, read_texts, run_dir
    run = run_dir("mldr-en", "e5")
    cdir = chunk_dir(run, "e5", "fixed:508")
    chunks, V = read_chunks(cdir), np.load(cdir / "chunks.f32.npy", mmap_mode="r")
    texts = read_texts(run / "text" / "e5.jsonl")
    sims = []
    for d in list(chunks)[:20]:
        ours = e5.model.encode(["passage: " + w for w in e5.windows(texts[d])], normalize_embeddings=True)
        theirs = np.array([V[c["row"]] for c in chunks[d]])
        if len(ours) != len(theirs):
            log(f"  {d}: {len(ours)} windows here vs {len(theirs)} in the sweep")
        k = min(len(ours), len(theirs))
        sims.extend((ours[:k] * theirs[:k]).sum(1))
    log(f"check: cosine with the sweep's vectors over {len(sims)} chunks: min {min(sims):.4f}, "
        f"mean {np.mean(sims):.4f}")


# ---------- metrics ----------

def metrics(ranks):
    r = np.array(ranks)
    return {"queries": len(r), "hit1": (r == 1).mean(), "hit10": (r <= 10).mean(),
            "mrr10": np.where(r <= 10, 1 / r, 0).mean(),
            "ndcg10": np.where(r <= 10, 1 / np.log2(r + 1), 0).mean(), "median_rank": float(np.median(r))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topics", nargs="+", default=["2::5", "2::2", "0::0", "1::6"])
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-e5", action="store_true")
    ap.add_argument("--no-full", action="store_true", help="skip BM25 on the whole topic")
    ap.add_argument("--check", action="store_true", help="compare e5 vectors with the sweep's, then stop")
    a = ap.parse_args()

    e5 = None if a.no_e5 else E5(a.device)
    if a.check:
        check(e5)
        return

    topic_of = load_topics()
    names = json.loads((TOP / "en_topic_names.json").read_text())
    keys = [next(n for n in names if n.startswith(p + "::")) for p in a.topics]
    queries = [q for q in load_queries() if len(q["pos"]) == 1 and q["pos"][0] in topic_of]
    rng = random.Random(a.seed)
    all_ids = sorted(topic_of)
    pool = rng.sample(all_ids, 3 * a.n)

    sets = {}
    for key in keys:
        qs = [q for q in queries if topic_of[q["pos"][0]] == key]
        pos = sorted({q["pos"][0] for q in qs})
        members = sorted(d for d, t in topic_of.items() if t == key)
        rest = [d for d in members if d not in set(pos)]
        topic_docs = pos + random.Random(f"{a.seed}:{key}").sample(rest, min(len(rest), a.n - len(pos)))
        rand_docs = pos + [d for d in pool if d not in set(pos)][:a.n - len(pos)]
        sets[key] = {"queries": qs, "topic": topic_docs, "random": rand_docs, "full": members}
        share = sum(topic_of[d] == key for d in rand_docs) / len(rand_docs)
        log(f"{key}: {len(qs)} queries, topic subset {len(topic_docs):,}, random {len(rand_docs):,} "
            f"({share:.0%} of it in the topic), whole topic {len(members):,}")

    need = set()
    for s in sets.values():
        need |= set(s["topic"]) | set(s["random"]) | (set() if a.no_full else set(s["full"]))
    log(f"reading {len(need):,} documents from the corpus")
    texts = load_texts(need)

    OUT.mkdir(parents=True, exist_ok=True)
    rows, rank_rows = [], []
    for key, s in sets.items():
        conds = ["topic", "random"] + ([] if a.no_full else ["full"])
        qv = None
        if e5 is not None:
            e5.ensure({d: texts[d] for d in set(s["topic"]) | set(s["random"])})
            qv = e5.queries([q["text"] for q in s["queries"]])
        for cond in conds:
            docs = s[cond]
            bm = BM25({d: texts[d] for d in docs})
            bm.prepare(docs)
            br = [bm.rank_of(q["text"], q["pos"][0]) for q in s["queries"]]
            rows.append({"topic": key, "corpus": cond, "docs": len(docs), "retriever": "bm25", **metrics(br)})
            er = None
            if e5 is not None and cond != "full":
                rk = e5.ranker(docs)
                er = [rk(qv[i], q["pos"][0]) for i, q in enumerate(s["queries"])]
                rows.append({"topic": key, "corpus": cond, "docs": len(docs), "retriever": "e5", **metrics(er)})
            for i, q in enumerate(s["queries"]):
                rank_rows.append({"topic": key, "corpus": cond, "qid": q["qid"], "split": q["split"],
                                  "doc_id": q["pos"][0], "bm25": br[i], "e5": er[i] if er else ""})
            log(f"  {key} {cond}: " + "; ".join(f"{r['retriever']} hit1 {r['hit1']:.2f} ndcg10 {r['ndcg10']:.3f}"
                                               for r in rows if r["topic"] == key and r["corpus"] == cond))

    import csv
    with open(OUT / "summary.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(OUT / "ranks.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rank_rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rank_rows)
    log(f"wrote {OUT}/summary.tsv and ranks.tsv")


if __name__ == "__main__":
    main()
