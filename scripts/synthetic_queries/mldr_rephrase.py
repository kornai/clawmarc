"""Rephrase original MLDR queries to avoid the words they share with their relevant document,
and compare BM25 and e5 before and after. No judge: a cheap check of how lexical MLDR is.

    python scripts/synthetic_queries/mldr_rephrase.py --lang en --n 30
    python scripts/synthetic_queries/mldr_rephrase.py --lang de --n 10 --model gemini:gemini-2.5-flash
    python scripts/synthetic_queries/mldr_rephrase.py --lang en --n 30 --passes 2

With --passes 2, a second rewrite targets the content words the first one still shares with the
document (shown the original question too, so the meaning stays anchored); queries whose first
rewrite shares none keep it.

Queries are the first --n of the sweep sample in a seeded random order. The avoid list given to
the model is the query's content words (rare words, in at most 20% of documents) that occur in
the relevant document. Output: cards/sweep_chunking_20261208/samples/mldr-<lang>/rephrased/
rephrased.jsonl (one row per query, before and after) and summary.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_lib import (LANG_NAMES, LLM, SWEEP, Collection, DenseE5, overlap_stats, prompt, read_jsonl,  # noqa: E402
                       read_texts, run_dir, tokens, write_jsonl)

SCHEMA_Q = {"type": "OBJECT", "properties": {"query": {"type": "STRING"}}, "required": ["query"]}


def measure(coll, dense, query, doc):
    ov = overlap_stats(coll, query, doc, None)            # span None: overlap with the whole document
    row = {"content_words": ov["content_words"], "content_in_doc": ov["content_in_source"],
           "content_overlap": ov["content_overlap"], "bm25_rank": ov["bm25_rank"], "max_quote": ov["max_quote"]}
    if dense is not None:
        order, _ = dense.ranking(query)
        row["e5_rank"] = order.index(doc) + 1 if doc in order else None
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--model", default="gemini:gemini-2.5-flash")
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--passes", type=int, default=1, choices=[1, 2])
    a = ap.parse_args()

    ds = f"mldr-{a.lang}"
    sample = SWEEP / "samples" / ds
    ids = set(sample.joinpath("ids.txt").read_text().split())
    texts = {d: t for d, t in read_texts(run_dir(ds, "e5") / "text" / "e5.jsonl").items() if d in ids}
    relevant = {}
    for line in sample.joinpath("qrels.tsv").read_text().splitlines():
        q, d, g = line.split("\t")[:3]
        if int(g) > 0:
            relevant[q] = d
    queries = [q for q in read_jsonl(sample / "queries.jsonl") if q["qid"] in relevant]
    random.Random(a.seed).shuffle(queries)
    queries = queries[:a.n]

    print(f"indexing {len(texts):,} documents …", flush=True)
    coll = Collection(texts)
    dense = None if a.no_dense else DenseE5(ds)
    llm = LLM(a.model, temperature=0.7, thinking="none")
    pid, tpl = prompt("gen_rephrase_original")
    pid2, tpl2 = prompt("gen_rephrase_second")

    rows = []
    for q in queries:
        doc = relevant[q["qid"]]
        before = measure(coll, dense, q["text"], doc)
        avoid = before["content_in_doc"]
        out = llm(tpl.substitute(query=q["text"], lang_name=LANG_NAMES[a.lang], avoid=", ".join(avoid) or "(none)"),
                  SCHEMA_Q)
        new = " ".join(str(out.get("query", "")).split())
        row = {"qid": q["qid"], "doc_id": doc, "original": q["text"], "rephrased": new,
               "before": before, "after": measure(coll, dense, new, doc)}
        if a.passes == 2:
            shared = row["after"]["content_in_doc"]
            if shared:
                out2 = llm(tpl2.substitute(original=q["text"], query=new, lang_name=LANG_NAMES[a.lang],
                                           avoid=", ".join(shared)), SCHEMA_Q)
                new2 = " ".join(str(out2.get("query", "")).split())
            else:
                new2 = new
            row |= {"rephrased2": new2, "second_pass": bool(shared), "after2": measure(coll, dense, new2, doc)}
        rows.append(row)
    out_dir = sample / "rephrased"
    write_jsonl(out_dir / "rephrased.jsonl", rows)

    def stats(key):
        ranks = [r[key]["bm25_rank"] or 10 ** 6 for r in rows]
        res = {"content_overlap": round(sum(r[key]["content_overlap"] for r in rows) / len(rows), 3),
               "bm25_hit1": round(sum(x == 1 for x in ranks) / len(rows), 3),
               "bm25_hit10": round(sum(x <= 10 for x in ranks) / len(rows), 3),
               "bm25_mrr": round(sum(1 / x for x in ranks) / len(rows), 3)}
        if dense is not None:
            e = [r[key]["e5_rank"] or 10 ** 6 for r in rows]
            res |= {"e5_hit1": round(sum(x == 1 for x in e) / len(rows), 3),
                    "e5_hit10": round(sum(x <= 10 for x in e) / len(rows), 3),
                    "e5_mrr": round(sum(1 / x for x in e) / len(rows), 3)}
        return res

    summary = {"dataset": ds, "queries": len(rows), "model": a.model, "prompt": pid,
               "before": stats("before"), "after": stats("after"), "usage": dict(llm.usage)}
    if a.passes == 2:
        summary |= {"prompt_second": pid2, "second_pass_queries": sum(r["second_pass"] for r in rows),
                    "after2": stats("after2")}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
