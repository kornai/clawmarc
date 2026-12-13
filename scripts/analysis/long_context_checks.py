#!/usr/bin/env python3
"""512-token vs 8k-token chunks (mean_tokw) for jina-v3, qwen3 and bge-m3: checks on existing vectors.

1. Precision: documents that are one chunk in both settings (none in MLDR-en; the shortest
   article is ~800 tokens) and query vectors (identical in both runs: eval encodes them).
   The direct fp32 re-encode check is described in Blackboard/CLAUDE_long_context_512_vs_8k_20261213.md.
2. Gap by positive-document length.
3. Gap by position of the source paragraph (BM25 paragraph locator, as in
   notebooks/mldr_query_passage.ipynb).

Datasets: chunking sweep mldr-en (800 test queries) and the 8 MLDR-en topic subsets.
Settings compared: fixed512 no overlap / mean_tokw vs fixed8190/8192 no overlap / mean_tokw.

    myenv/bin/python scripts/analysis/long_context_checks.py cards/long_context_20261213
"""
import csv, json, math, re, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
C512, RED = "fixed512-b7ea70", "mean_tokw-71f9ff"
C8KS = {"jina-v3": "fixed8192-deef17", "qwen3": "fixed8192-deef17", "bge-m3": "fixed8190-8fc0d7"}  # no overlap
MODELS = ["jina-v3", "qwen3", "bge-m3"]


def datasets():
    yield "sweep", ROOT / "cards/sweep_chunking_20261208/runs/mldr-en"
    for d in sorted((ROOT / "cards/topics_mldr_en_20261212/runs").iterdir()):
        yield d.name, d


def run(base, model, group):
    found = sorted((base / model / group).glob("*/"))
    found = [f for f in found if (f / "manifest.json").is_file()]
    return found[0]


def vectors(r, model, chunker):
    d = r / "vectors" / model / chunker / RED
    ids = [row["doc_id"] for row in csv.DictReader(open(d / "docs.ids.tsv"), delimiter="\t")]
    return ids, np.asarray(np.load(d / "docs.f32.npy"), dtype=np.float32)


def chunk_index(r, model, chunker):
    d = r / "chunks" / model / chunker / "independent"
    doc_ids = [json.loads(l)["doc_id"] for l in open(d / "documents.jsonl")]
    out = {}
    for row in csv.DictReader(open(d / "chunks.index.tsv"), delimiter="\t"):
        out.setdefault(doc_ids[int(row["doc_ordinal"])], []).append((int(row["char_start"]), int(row["char_end"]), int(row["tokens"])))
    return out


def paragraphs(doc):
    blocks = [(m.start(), m.end()) for m in re.finditer(r"[^\n]*\S[^\n]*", doc)]
    blocks = [(s + len(doc[s:e]) - len(doc[s:e].lstrip()), s + len(doc[s:e].rstrip())) for s, e in blocks]
    out, pending = [], None
    for start, end in blocks:
        words = len(doc[start:end].split())
        if pending is not None:
            start, pending = pending, None
        if words < 8 and not doc[start:end].rstrip().endswith((".", "!", "?")):
            pending = start
            continue
        out.append((start, end))
    if pending is not None:
        out.append((pending, len(doc.rstrip())))
    return out or [(0, len(doc))]


TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
tok = lambda s: TOKEN.findall(s.casefold())


def locate(text, queries, rel, k1=1.2, b=0.75):
    """BM25 over the paragraphs of each query's relevant document; IDF over all paragraphs."""
    paras = {d: paragraphs(t) for d, t in text.items()}
    df, lens = Counter(), []
    ptoks = {}
    for d, spans in paras.items():
        ptoks[d] = [tok(text[d][s:e]) for s, e in spans]
        for t in ptoks[d]:
            df.update(set(t)); lens.append(len(t))
    n, avg = len(lens), float(np.mean(lens))
    idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
    out = {}
    for q in queries:
        d = rel.get(q["qid"])
        if d is None:
            continue
        qt = [w for w in set(tok(q["text"])) if w in idf]
        sc = []
        for t in ptoks[d]:
            tf = Counter(t)
            sc.append(sum(idf[w] * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg)) for w in qt if tf[w]))
        sc = np.array(sc); o = np.argsort(-sc)
        second = sc[o[1]] if len(sc) > 1 else 0.0
        s, e = paras[d][o[0]]
        out[q["qid"]] = {"rel_pos": s / max(1, len(text[d])), "char_start": s,
                         "margin": sc[o[0]] / second if second > 0 else np.inf}
    return out


rows, prec = [], []
for name, base in datasets():
    for model in MODELS:
        r5, r8 = run(base, model, "c512"), run(base, model, "c8k")
        queries = [json.loads(l) for l in open(r5 / "queries.jsonl")]
        q8 = [json.loads(l) for l in open(r8 / "queries.jsonl")]
        assert [q["qid"] for q in queries] == [q["qid"] for q in q8]
        rel = {}
        for row in csv.DictReader(open(r5 / "qrels.tsv"), delimiter="\t"):
            if int(row["relevance"]) > 0:
                rel[row["qid"]] = row["doc_id"]
        Q5 = np.load(r5 / "queries" / f"{model}.f32.npy").astype(np.float32)
        Q8 = np.load(r8 / "queries" / f"{model}.f32.npy").astype(np.float32)
        ids5, D5 = vectors(r5, model, C512)
        ids8, D8 = vectors(r8, model, C8KS[model])
        assert ids5 == ids8
        ch5, ch8 = chunk_index(r5, model, C512), chunk_index(r8, model, C8KS[model])
        ntok = {d: sum(c[2] for c in v) for d, v in ch8.items()}
        # check 1: precision
        single = [i for i, d in enumerate(ids5) if len(ch5[d]) == 1 and len(ch8[d]) == 1 and ch5[d][0][:2] == ch8[d][0][:2]]
        cos_d = (D5[single] * D8[single]).sum(1) / np.linalg.norm(D5[single], axis=1) / np.linalg.norm(D8[single], axis=1)
        cos_q = (Q5 * Q8).sum(1) / np.linalg.norm(Q5, axis=1) / np.linalg.norm(Q8, axis=1)
        tok_all = np.array([ntok[d] for d in ids5])
        rng = np.random.default_rng(0); smp = rng.choice(len(ids5), min(500, len(ids5)), replace=False)
        pair = lambda D: (D[smp] @ D[smp].T)[np.triu_indices(len(smp), 1)].mean()
        lencorr = lambda D: np.corrcoef((Q5 @ D.T).mean(0), np.log(tok_all))[0, 1]
        div = (D5 * D8).sum(1) / np.linalg.norm(D5, axis=1) / np.linalg.norm(D8, axis=1)
        prec.append({"dataset": name, "model": model, "single_docs": len(single),
                     "pair_cos_512": pair(D5), "pair_cos_8k": pair(D8),
                     "lencorr_512": lencorr(D5), "lencorr_8k": lencorr(D8),
                     "div_cos_le2k": np.median(div[tok_all <= 2048]), "div_cos_2k4k": np.median(div[(tok_all > 2048) & (tok_all <= 4096)]),
                     "div_cos_4k8k": np.median(div[(tok_all > 4096) & (tok_all <= 8192)]), "div_cos_gt8k": np.median(div[tok_all > 8192]),
                     "doc_cos_min": cos_d.min() if len(single) else np.nan, "doc_cos_mean": cos_d.mean() if len(single) else np.nan,
                     "query_cos_min": cos_q.min(), "query_cos_mean": cos_q.mean()})
        # mixed precision ranking: 512 docs with 8k (bf16) queries, to bound the precision effect on rankings
        pos = {d: i for i, d in enumerate(ids5)}
        S5, S8, Smix = Q5 @ D5.T, Q8 @ D8.T, Q8 @ D5.T
        text = {json.loads(l)["doc_id"]: json.loads(l)["text"] for l in open(r5 / "text" / f"{model}.jsonl")} if model == MODELS[0] else text
        loc = locate(text, queries, rel) if model == MODELS[0] else loc
        for qi, q in enumerate(queries):
            d = rel.get(q["qid"])
            if d is None:
                continue
            j = pos[d]
            rk = lambda S: int((S[qi] > S[qi, j]).sum()) + 1
            first = ch5[d][0]
            L = loc[q["qid"]]
            rows.append({"dataset": name, "model": model, "qid": q["qid"], "doc": d, "tokens": ntok[d],
                         "chunks8k": len(ch8[d]), "rank512": rk(S5), "rank8k": rk(S8), "rank_mixq": rk(Smix),
                         "rel_pos": L["rel_pos"], "margin": L["margin"], "in_first512": L["char_start"] < first[1]})
        print(name, model, "done", file=sys.stderr, flush=True)

df = pd.DataFrame(rows)
for k in ("512", "8k", "_mixq"):
    r = df[f"rank{k}"]
    df[f"ndcg{k}"] = np.where(r <= 10, 1 / np.log2(r + 1), 0.0)
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
df.round(4).to_csv(out / "long_context_per_query.csv", index=False)
pd.DataFrame(prec).round(4).to_csv(out / "long_context_runs.csv", index=False)
print("wrote", len(df), "rows")
