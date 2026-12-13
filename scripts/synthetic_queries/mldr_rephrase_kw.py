"""Rephrase original MLDR queries without the relevant document's most specific words, with a judge.

    python scripts/synthetic_queries/mldr_rephrase_kw.py --lang en --n 30
    python scripts/synthetic_queries/mldr_rephrase_kw.py --lang de --n 10

For each query (the same seeded sample as mldr_rephrase.py):
1. Forbidden words: the relevant document's --k key words: tf x log(relative frequency in the
   document / relative frequency over the whole sample), at least 3 characters or a number.
2. Rewrite (generator) without any forbidden word.
3. Accept if: no forbidden word in the rewrite, and the judge passes it. Judging is two calls: a
   blind reader sees only the rewrite and guesses what each description names; the judge then sees
   original, rewrite and guesses and decides guessable (the replaced names were guessed right; riddles
   are fine if guessed), same meaning, and no added information. Otherwise retry with the reasons as feedback, up to --attempts in all; the
   last attempt is kept as rejected. BM25 and e5 ranks are measured, not used for selection.

Output: cards/sweep_chunking_20261208/samples/mldr-<lang>/rephrased/kw.jsonl and summary_kw.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_lib import (LANG_NAMES, LLM, SWEEP, Collection, DenseE5,  # noqa: E402
                       overlap_stats, prompt, read_jsonl, read_texts, run_dir, tokens, write_jsonl)

SCHEMA_Q = {"type": "OBJECT", "properties": {"query": {"type": "STRING"}}, "required": ["query"]}
SCHEMA_SAME = {"type": "OBJECT", "properties": {"replaced": {"type": "ARRAY", "items": {
                   "type": "OBJECT", "properties": {"term": {"type": "STRING"}, "guess": {"type": "STRING"},
                                                    "correct": {"type": "BOOLEAN"}},
                   "required": ["term", "guess", "correct"]}},
               "same_meaning": {"type": "BOOLEAN"},
                                                "adds_information": {"type": "BOOLEAN"},
                                                "natural": {"type": "BOOLEAN"}, "reason": {"type": "STRING"}},
               "required": ["replaced", "same_meaning", "adds_information", "natural", "reason"]}
SCHEMA_GUESS = {"type": "OBJECT", "properties": {"guesses": {"type": "ARRAY", "items": {
    "type": "OBJECT", "properties": {"description": {"type": "STRING"}, "guess": {"type": "STRING"}},
    "required": ["description", "guess"]}}}, "required": ["guesses"]}


def corpus_counts(coll: Collection) -> tuple[dict[str, int], int]:
    """Total occurrences of every word in the sample, and the sample's token count."""
    counts = {w: sum(c for _, c in p) for w, p in coll.postings.items()}
    return counts, sum(counts.values())


MIN_RATIO = 2.0      # a key word is at least this much more frequent in the document than overall
MAX_DOC_SHARE = 0.5  # and occurs in at most this share of the documents (drops function words)


def specific_words(coll: Collection, background: tuple[dict[str, int], int], doc: str, k: int) -> list[str]:
    """The document's k key words: tf x log(relative frequency in the document / in the whole sample).

    Only words at least MIN_RATIO times more frequent here than overall and in at most MAX_DOC_SHARE
    of the documents; words under 3 characters are skipped unless numbers."""
    counts, total = background
    tf = Counter(tokens(coll.texts[doc]))
    n_doc, n_docs = sum(tf.values()), len(coll.ids)
    scored = []
    for w, c in tf.items():
        if (len(w) < 3 and not w.isdigit()) or len(coll.postings[w]) > MAX_DOC_SHARE * n_docs:
            continue
        ratio = (c / n_doc) / (counts[w] / total)
        if ratio >= MIN_RATIO:
            scored.append((c * math.log(ratio), w))
    return [w for _, w in sorted(scored, reverse=True)[:k]]


def measure(coll, dense, query, doc):
    ov = overlap_stats(coll, query, doc, None)
    order, _ = dense.ranking(query)
    return {"content_overlap": ov["content_overlap"], "content_in_doc": ov["content_in_source"],
            "bm25_rank": ov["bm25_rank"], "e5_rank": order.index(doc) + 1 if doc in order else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--k", type=int, default=15, help="forbidden words per document")
    ap.add_argument("--gen-model", default="gemini:gemini-2.5-flash")
    ap.add_argument("--judge-model", default="gemini:gemini-2.5-flash")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261212)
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
    random.Random(a.seed).shuffle(queries)        # same order as mldr_rephrase.py
    queries = queries[:a.n]

    print(f"indexing {len(texts):,} documents …", flush=True)
    coll = Collection(texts)
    background = corpus_counts(coll)
    dense = DenseE5(ds)
    gen = LLM(a.gen_model, temperature=0.7, thinking="none")
    judge = LLM(a.judge_model, temperature=0.0, thinking="none")
    gid, gtpl = prompt("gen_rephrase_kw")
    jid, jtpl = prompt("judge_same_meaning")
    uid, utpl = prompt("guess_referents")

    rows = []
    for q in queries:
        doc = relevant[q["qid"]]
        forbidden = specific_words(coll, background, doc, a.k)
        before = measure(coll, dense, q["text"], doc)
        attempts, feedback = [], ""
        for i in range(a.attempts):
            out = gen(gtpl.substitute(query=q["text"], lang_name=LANG_NAMES[a.lang], forbidden=", ".join(forbidden),
                                      feedback=f"\nA previous attempt was rejected: {feedback}\n" if feedback else ""),
                      SCHEMA_Q, seed=i)
            new = " ".join(str(out.get("query", "")).split())
            used = sorted(set(tokens(new)) & set(forbidden))
            guesses = judge(utpl.substitute(rewrite=new), SCHEMA_GUESS).get("guesses", [])
            listed = "\n".join(f'- "{g.get("description", "")}" -> {g.get("guess", "")}' for g in guesses) or "(none)"
            verdict = judge(jtpl.substitute(original=q["text"], rewrite=new, guesses=listed), SCHEMA_SAME)
            m = measure(coll, dense, new, doc)
            fails = []
            if used:
                fails.append(("forbidden", f"it uses forbidden words: {', '.join(used)}"))
            missed = [r.get("term", "") for r in verdict.get("replaced", []) if not r.get("correct")]
            verdict["guessable"] = not missed
            if missed:
                fails.append(("guessable", "a reader could not tell what these descriptions refer to: "
                                           + ", ".join(missed) + "; make those descriptions more specific"))
            if not verdict.get("same_meaning"):
                fails.append(("meaning", f"it does not ask the same thing ({verdict.get('reason', '')})"))
            if verdict.get("adds_information"):
                fails.append(("adds", f"it adds information ({verdict.get('reason', '')})"))
            attempts.append({"query": new, "used_forbidden": used, "guesses": guesses, "judge": verdict, "after": m,
                             "fails": [c for c, _ in fails]})
            if not fails:
                break
            feedback = "; ".join(msg for _, msg in fails)
        last = attempts[-1]
        rows.append({"qid": q["qid"], "doc_id": doc, "original": q["text"], "forbidden": forbidden,
                     "before": before, "attempts": attempts,
                     "kept": not last["fails"], "rephrased": last["query"], "after": last["after"],
                     "reason": last["fails"][0] if last["fails"] else None})
        print(f"  {q['qid']}: {'kept' if rows[-1]['kept'] else 'rejected: ' + rows[-1]['reason']} after "
              f"{len(attempts)} attempt(s)", flush=True)

    out_dir = sample / "rephrased"
    write_jsonl(out_dir / "kw.jsonl", rows)

    def stats(sub, key):
        if not sub:
            return {}
        b = [r[key]["bm25_rank"] or 10 ** 6 for r in sub]
        e = [r[key]["e5_rank"] or 10 ** 6 for r in sub]
        return {"queries": len(sub),
                "content_overlap": round(sum(r[key]["content_overlap"] for r in sub) / len(sub), 3),
                "bm25_hit1": round(sum(x == 1 for x in b) / len(sub), 3),
                "bm25_hit10": round(sum(x <= 10 for x in b) / len(sub), 3),
                "bm25_mrr": round(sum(1 / x for x in b) / len(sub), 3),
                "e5_hit1": round(sum(x == 1 for x in e) / len(sub), 3),
                "e5_hit10": round(sum(x <= 10 for x in e) / len(sub), 3),
                "e5_mrr": round(sum(1 / x for x in e) / len(sub), 3)}

    kept = [r for r in rows if r["kept"]]
    summary = {"dataset": ds, "queries": len(rows), "kept": len(kept),
               "rejected": dict(Counter(r["reason"] for r in rows if not r["kept"])),
               "attempts": dict(Counter(len(r["attempts"]) for r in rows)),
               "natural_kept": sum(r["attempts"][-1]["judge"].get("natural", False) for r in kept),
               "generator": a.gen_model, "judge": a.judge_model, "prompts": [gid, uid, jid], "k": a.k,
               "kept_original": stats(kept, "before"), "kept_rewrite": stats(kept, "after"),
               "all_original": stats(rows, "before"), "all_last_attempt": stats(rows, "after"),
               "usage": {"generator": dict(gen.usage), "judge": dict(judge.usage)}}
    (out_dir / "summary_kw.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
