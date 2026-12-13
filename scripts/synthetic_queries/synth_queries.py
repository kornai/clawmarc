"""Generate and validate synthetic queries for the targets chosen by synth_targets.py.

    python scripts/synthetic_queries/synth_queries.py mldr  --lang en --sets src,para --limit 60
    python scripts/synthetic_queries/synth_queries.py mldr  --lang de --sets src,para,xl --limit 30
    python scripts/synthetic_queries/synth_queries.py lemur --lang en --sets act,prov --limit 50
    python scripts/synthetic_queries/synth_queries.py lemur --lang de --sets act,prov,act_tr,prov_tr --limit 30

Sets (plan: Blackboard/CLAUDE_mldr_synthetic_queries_plan_20261210.md):
  MLDR   src      question answerable from the source paragraph, free wording
         para     the src question with the passage's rare words, names and numbers replaced
         xl       English translation of the para question (de, ar)
  LEMUR  act      plain-language question about what the whole act does (persona varied)
         prov     plain-language question about one provision (the target paragraph)
         act_tr   the English act question translated into this language (needs the en run)
         prov_tr  the English prov question translated (needs the en run)

Every query is checked (plan section 3): an LLM judge confirms the passage (or act) answers it
and that it stands on its own; it must be in the expected language; it must not quote more than
5 consecutive words of the document; `para` queries must stay under the overlap bounds
(--max-overlap share of content words, i.e. rare words in at most 20% of documents, found in
the source; with --para-bm25-gate also BM25 must not rank the target first) and are regenerated
once otherwise. Any other failed check is also retried once, with the failure as feedback.
Kept queries then get extra relevant documents: the top --pool documents by BM25 and, for MLDR,
by the sweep's stored e5 chunk vectors are judged against their best passage; documents that
answer are added at grade 1 (target: grade 2). MLDR queries are dropped if more than 2 do; LEMUR
keeps them all (near-identical acts and amendments are common), with a pool of 20.

Outputs, per language (MLDR: cards/sweep_chunking_20261208/samples/mldr-<lang>/synthetic/,
LEMUR: cards/lemur/samples/lemur-<lang>/synthetic/): queries.<set>.jsonl, qrels.<set>.tsv,
meta.<set>.jsonl (every attempt, verdict and overlap number, kept or not), prompts/,
summary.<set>.json. LEMUR queries and qrels are also written to the BEIR folder
data/lemur/beir/lemur-<lang>/ (queries.jsonl, qrels/<set>.tsv) so mintkit can evaluate them.
LLM calls are cached in data/synth_cache/, so a rerun with a larger --limit only pays for
the new targets.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth_lib import (LANG_NAMES, LLM, lang_code, MAX_QUOTE, PROMPTS, ROOT, SWEEP, Collection, DenseE5,  # noqa: E402
                       overlap_stats, prompt, read_jsonl, read_texts, run_dir, tokens, write_jsonl)

LEMUR_OUT = ROOT / "cards/lemur/samples"
LEMUR_BEIR = ROOT / "data/lemur/beir"
PERSONAS = ["an ordinary citizen", "the compliance officer of a small business", "a journalist"]
CONTEXT_CHARS = 1500
EXCERPT_CHARS = 20000
CANDIDATE_CHARS = 2000

S_STR, S_BOOL = {"type": "STRING"}, {"type": "BOOLEAN"}
SCHEMA_QA = {"type": "OBJECT", "properties": {"query": S_STR, "answer": S_STR}, "required": ["query", "answer"]}
SCHEMA_PARA = {"type": "OBJECT", "properties": {"query": S_STR, "replaced": {"type": "ARRAY", "items": S_STR}},
               "required": ["query", "replaced"]}
SCHEMA_Q = {"type": "OBJECT", "properties": {"query": S_STR}, "required": ["query"]}
SCHEMA_JUDGE = {"type": "OBJECT", "properties": {"answerable": S_BOOL, "self_contained": S_BOOL, "language": S_STR,
                                                 "reason": S_STR},
                "required": ["answerable", "self_contained", "language", "reason"]}
SCHEMA_CANDS = {"type": "OBJECT", "properties": {"verdicts": {"type": "ARRAY", "items": {
    "type": "OBJECT", "properties": {"id": {"type": "INTEGER"}, "answers": S_BOOL}, "required": ["id", "answers"]}}},
    "required": ["verdicts"]}


def clip(s: str, n: int, from_end: bool = False) -> str:
    if len(s) <= n:
        return s
    return "…" + s[-n:] if from_end else s[:n] + "…"


class Generator:
    def __init__(self, args):
        self.a = args
        self.kind, self.lang = args.dataset, args.lang
        self.gen = LLM(args.gen_model, temperature=0.8, thinking=args.thinking)
        self.judge = LLM(args.judge_model, temperature=0.0, thinking=args.thinking)
        if self.kind == "mldr":
            ds = f"mldr-{self.lang}"
            self.out = SWEEP / "samples" / ds / "synthetic"
            texts = read_texts(run_dir(ds, "e5") / "text" / "e5.jsonl")
            ids = set((SWEEP / "samples" / ds / "ids.txt").read_text().split())
            texts = {d: t for d, t in texts.items() if d in ids}
            self.dense = DenseE5(ds, device=args.device) if args.pool and not args.no_dense else None
        else:
            self.out = LEMUR_OUT / f"lemur-{self.lang}" / "synthetic"
            self.corpus = {r["_id"]: r for r in read_jsonl(LEMUR_BEIR / f"lemur-{self.lang}" / "corpus.jsonl")}
            texts = {d: r["text"] for d, r in self.corpus.items()}
            self.dense = None
        print(f"indexing {len(texts):,} documents …", flush=True)
        self.coll = Collection(texts)
        self.targets = read_jsonl(self.out / "targets.jsonl")
        if args.limit:
            self.targets = self.targets[:args.limit]
        self.prompts = {}

    # ------------------------------------------------------------------ helpers

    def P(self, name):
        if name not in self.prompts:
            self.prompts[name] = prompt(name)
        return self.prompts[name]

    def text(self, t):
        return self.coll.texts[t["doc_id"]]

    def span_parts(self, t):
        text = self.text(t)
        before = text[t["prev"][0]:t["prev"][1]] if t.get("prev") else "(start of document)"
        after = text[t["next"][0]:t["next"][1]] if t.get("next") else "(end of document)"
        return (clip(before, CONTEXT_CHARS, from_end=True), text[t["char_start"]:t["char_end"]],
                clip(after, CONTEXT_CHARS))

    def marked_context(self, t):
        before, passage, after = self.span_parts(t)
        return f"{before}\n\n>>> {passage} <<<\n\n{after}"

    def header(self, t):
        return clip(self.text(t), max(200, self.corpus[t["doc_id"]]["metadata"]["header_chars"]) + 50)

    def persona(self, t):
        return PERSONAS[int(t["target_id"].rsplit("-", 1)[1]) % len(PERSONAS)]

    # ------------------------------------------------------------------ generation

    def generate(self, set_name, t, feedback, seed, prev):
        lang_name = LANG_NAMES[self.lang]
        fb = f"\nA previous attempt was rejected: {feedback}\n" if feedback else ""
        if set_name in ("src",):
            before, passage, after = self.span_parts(t)
            pid, tpl = self.P("gen_src")
            text = tpl.substitute(lang_name=lang_name, before=before, passage=passage, after=after, feedback=fb)
            return pid, self.gen(text, SCHEMA_QA, seed)
        if set_name == "para":
            _, passage, _ = self.span_parts(t)
            src_q = prev["src"]["query"]
            shared = [w for w in self.coll.content_words(src_q) if w in set(tokens(passage))]
            pid, tpl = self.P("gen_para")
            text = tpl.substitute(lang_name=lang_name, passage=passage, query=src_q,
                                  avoid=", ".join(shared) or "(none)", feedback=fb)
            return pid, self.gen(text, SCHEMA_PARA, seed)
        if set_name == "xl":
            pid, tpl = self.P("gen_xl")
            return pid, self.gen(tpl.substitute(src_lang_name=lang_name, query=prev["para"]["query"]), SCHEMA_Q, seed)
        if set_name == "act":
            pid, tpl = self.P("gen_act")
            text = tpl.substitute(lang_name=lang_name, persona=self.persona(t),
                                  excerpt=clip(self.text(t), EXCERPT_CHARS), feedback=fb)
            return pid, self.gen(text, SCHEMA_QA, seed)
        if set_name == "prov":
            before, passage, after = self.span_parts(t)
            pid, tpl = self.P("gen_prov")
            text = tpl.substitute(lang_name=lang_name, persona=self.persona(t), header=self.header(t),
                                  before=before, passage=passage, after=after, feedback=fb)
            return pid, self.gen(text, SCHEMA_QA, seed)
        if set_name in ("act_tr", "prov_tr"):
            pid, tpl = self.P("gen_tr")
            return pid, self.gen(tpl.substitute(lang_name=lang_name, query=prev["en"]["query"]), SCHEMA_Q, seed)
        raise ValueError(set_name)

    # ------------------------------------------------------------------ validation

    def check(self, set_name, t, query, en_rel_pos=None):
        """Judge verdict and overlap numbers; returns (checks dict, list of failure messages)."""
        expected = "en" if set_name == "xl" else self.lang
        level_doc = set_name in ("act", "act_tr")
        # prov_tr: the English provision was chosen in the English text. The language versions are
        # parallel, so the translated question is judged against this language's paragraphs around the
        # English passage's relative position (+-3) plus the 3 that best match it; overlap over the act
        span = None if level_doc or set_name == "prov_tr" else (t["char_start"], t["char_end"])
        ov = overlap_stats(self.coll, query, t["doc_id"], span)
        if level_doc:
            pid, tpl = self.P("judge_answer_doc")
            verdict = self.judge(tpl.substitute(query=query, excerpt=clip(self.text(t), EXCERPT_CHARS)), SCHEMA_JUDGE)
        elif set_name == "prov_tr":
            text, paras = self.text(t), self.coll.paras[t["doc_id"]]
            q = set(tokens(query))
            best = sorted(paras, key=lambda p: -sum(
                self.coll.para_idf.get(w, 0) for w in q & set(tokens(text[p[0]:p[1]]))))[:3]
            at = min(range(len(paras)), key=lambda i: abs(paras[i][0] / max(1, len(text)) - en_rel_pos))
            near = paras[max(0, at - 3):at + 4]
            scored = sorted(set(best) | set(near))
            ctx = "\n\n".join(f">>> {clip(text[s:e], CANDIDATE_CHARS)} <<<" for s, e in scored)
            pid, tpl = self.P("judge_answer")
            verdict = self.judge(tpl.substitute(query=query, context=ctx), SCHEMA_JUDGE)
            ov["judged_spans"] = scored
        else:
            pid, tpl = self.P("judge_answer")
            verdict = self.judge(tpl.substitute(query=query, context=self.marked_context(t)), SCHEMA_JUDGE)
        fails = []   # (code, feedback for the generator)
        if not verdict.get("answerable"):
            fails.append(("not_answerable", f"the {'act' if level_doc else 'passage'} does not answer it "
                                            f"({verdict.get('reason', '')})"))
        if not verdict.get("self_contained"):
            fails.append(("not_self_contained", "it cannot be understood without seeing the text"))
        if lang_code(verdict.get("language", "")) != expected:
            fails.append(("wrong_language", f"it is not in {LANG_NAMES[expected]}"))
        if ov["max_quote"] > MAX_QUOTE and set_name != "xl":
            fails.append(("quotes", f"it copies {ov['max_quote']} consecutive words from the document"))
        overlap_fail = set_name == "para" and (ov["content_overlap"] > self.a.max_overlap
                                               or (self.a.para_bm25_gate and ov["bm25_rank"] == 1))
        if overlap_fail:
            words = ", ".join(ov["content_in_source"]) or "(none, but BM25 still ranks the document first)"
            fails.append(("overlap", f"it still shares these words with the passage: {words}"))
        if self.dense is not None and set_name in ("src", "para", "xl"):   # xl: cross-lingual e5 rank
            order, _ = self.dense.ranking(query)
            ov["e5_rank"] = order.index(t["doc_id"]) + 1 if t["doc_id"] in order else None
        return {"judge": verdict, "judge_prompt": pid, **ov, "overlap_fail": overlap_fail}, fails

    def extra_relevant(self, query, t):
        """Judge the top --pool documents by BM25 (and e5) other than the target; return the ones that answer."""
        pool, sources = [], {}
        for d in self.coll.bm25_ranking(query)[:self.a.pool + 1]:
            if d != t["doc_id"] and len(pool) < self.a.pool:
                pool.append(d)
                sources[d] = ["bm25"]
        chunk_of = {}
        if self.dense is not None:
            order, chunk_of = self.dense.ranking(query)
            for d in [d for d in order if d != t["doc_id"]][:self.a.pool]:
                if d not in sources:
                    pool.append(d)
                    sources[d] = []
                sources[d].append("e5")
        if not pool:
            return [], {}
        blocks = []
        for i, d in enumerate(pool, 1):
            text = self.coll.texts[d]
            if d in chunk_of and "bm25" not in sources[d]:
                c = chunk_of[d]
                excerpt = text[c["char_start"]:c["char_end"]]
            else:
                s, e = self.coll.best_paragraph(d, query)
                excerpt = text[s:e]
            if self.kind == "lemur":
                excerpt = clip(text, 300) + "\n…\n" + excerpt
            blocks.append(f"[candidate {i}]\n{clip(excerpt, CANDIDATE_CHARS)}")
        pid, tpl = self.P("judge_candidates")
        yes, missing = set(), []
        for start in range(0, len(blocks), 10):
            part = blocks[start:start + 10]
            out = self.judge(tpl.substitute(query=query, n=len(part), candidates="\n\n".join(part)), SCHEMA_CANDS)
            ids = {int(v["id"]) for v in out.get("verdicts", [])}
            if ids != set(range(1, len(part) + 1)):
                missing.extend(pool[start + i - 1] for i in range(1, len(part) + 1) if i not in ids)
            for v in out.get("verdicts", []):
                idx = start + int(v["id"]) - 1 if 1 <= int(v["id"]) <= len(part) else None
                if idx is not None and v.get("answers"):
                    yes.add(pool[idx])
        return sorted(yes, key=pool.index), {"pool": pool, "sources": sources, "judge_prompt": pid,
                                             "no_verdict": missing}

    # ------------------------------------------------------------------ one target

    def run_target(self, t, sets, upstream):
        """All sets for one target, in order; returns {set: meta record}."""
        records, prev = {}, {}
        for set_name in sets:
            rec = {"qid": f"s-{self.lang}-{set_name}-{t['target_id'].rsplit('-', 1)[1]}", "set": set_name,
                   "target_id": t["target_id"], "doc_id": t["doc_id"], "stratum": t.get("stratum"),
                   "length_bin": t.get("length_bin"), "attempts": [], "status": "rejected", "reason": None}
            records[set_name] = rec
            needs = {"para": "src", "xl": "para"}.get(set_name)
            if needs and (needs not in prev):
                rec["reason"] = f"no kept {needs} query"
                continue
            if set_name in ("src", "para", "prov") and t.get("char_start") is None:
                rec["reason"] = "target has no source paragraph"
                continue
            if set_name in ("act_tr", "prov_tr"):
                en = upstream.get((set_name[:-3], t["target_id"].replace(f"t-{self.lang}-", "t-en-")))
                if not en:
                    rec["reason"] = "no kept English query"
                    continue
                prev["en"] = {"query": en["query"], "rel_pos": self.en_rel_pos.get(en["target_id"], 0.0)}
                rec["source_query"] = en["query"]
            feedback = None
            for attempt in range(2):
                pid, out = self.generate(set_name, t, feedback, attempt, prev)
                query = " ".join(str(out.get("query", "")).split())
                checks, fails = self.check(set_name, t, query, prev.get("en", {}).get("rel_pos"))
                rec["attempts"].append({"prompt": pid, "output": out, "query": query, **checks,
                                        "fails": [code for code, _ in fails]})
                if not fails:
                    break
                feedback = "; ".join(msg for _, msg in fails)
            last = rec["attempts"][-1]
            if last["fails"]:
                rec["reason"] = last["fails"][0]
                rec["query_rejected"] = last["query"]
                continue
            rec["query"] = last["query"]
            if set_name == "xl":
                rec["qrels"] = prev["para"]["qrels"]
            else:
                extra, pool_info = self.extra_relevant(rec["query"], t) if self.a.pool else ([], {})
                rec["candidates"] = pool_info | {"answering": extra}
                if len(extra) > self.a.max_extra:
                    rec["reason"] = "ambiguous"
                    continue
                rec["qrels"] = {t["doc_id"]: 2, **{d: 1 for d in extra}}
            rec["status"] = "kept"
            prev[set_name] = rec
        return records

    # ------------------------------------------------------------------ all targets

    def run(self, sets):
        upstream, self.en_rel_pos = {}, {}
        if any(s.endswith("_tr") for s in sets):
            en_dir = LEMUR_OUT / "lemur-en" / "synthetic"
            self.en_rel_pos = {t["target_id"]: t.get("rel_pos", 0.0) for t in read_jsonl(en_dir / "targets.jsonl")}
            for base in ("act", "prov"):
                p = en_dir / f"meta.{base}.jsonl"
                if p.is_file():
                    for r in read_jsonl(p):
                        if r["status"] == "kept":
                            upstream[(base, r["target_id"])] = r
        t0 = time.time()
        results = [None] * len(self.targets)
        with ThreadPoolExecutor(self.a.workers) as ex:
            futures = {ex.submit(self.run_target, t, sets, upstream): i for i, t in enumerate(self.targets)}
            for n, f in enumerate(futures, 1):
                results[futures[f]] = f.result()
                if n % 10 == 0 or n == len(futures):
                    print(f"  {n}/{len(futures)} targets, {time.time() - t0:.0f}s", flush=True)
        self.write(sets, results)

    def write(self, sets, results):
        (self.out / "prompts").mkdir(parents=True, exist_ok=True)
        for pid in {p for p, _ in self.prompts.values()}:
            name = pid.split("@")[0]
            shutil.copy(PROMPTS / f"{name}.txt", self.out / "prompts" / f"{name}@{pid.split('@')[1]}.txt")
        beir = LEMUR_BEIR / f"lemur-{self.lang}" if self.kind == "lemur" else None
        for set_name in sets:
            recs = [r[set_name] for r in results]
            kept = [r for r in recs if r["status"] == "kept"]
            write_jsonl(self.out / f"meta.{set_name}.jsonl", recs)
            write_jsonl(self.out / f"queries.{set_name}.jsonl", [{"qid": r["qid"], "text": r["query"]} for r in kept])
            with open(self.out / f"qrels.{set_name}.tsv", "w", encoding="utf-8") as f:
                for r in kept:
                    for d, g in r["qrels"].items():
                        f.write(f"{r['qid']}\t{d}\t{g}\n")
            summary = {
                "set": set_name, "dataset": f"{self.kind}-{self.lang}", "targets": len(recs), "kept": len(kept),
                "rejected": dict(Counter(r["reason"] for r in recs if r["status"] != "kept")),
                "regenerated": sum(len(r["attempts"]) > 1 for r in recs),
                "with_extra_relevant": sum(len(r["qrels"]) > 1 for r in kept),
                "generator": self.gen.spec, "judge": self.judge.spec,
                "prompts": sorted(p for p, _ in self.prompts.values()),
                "usage_this_run": {"generator": dict(self.gen.usage), "judge": dict(self.judge.usage)},
                "limit": self.a.limit, "max_overlap": self.a.max_overlap, "para_bm25_gate": self.a.para_bm25_gate,
                "pool": self.a.pool,
            }
            (self.out / f"summary.{set_name}.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(f"{set_name}: kept {len(kept)}/{len(recs)}; rejected {summary['rejected']}")
            if beir:
                (beir / "qrels").mkdir(parents=True, exist_ok=True)
                with open(beir / "qrels" / f"{set_name}.tsv", "w", encoding="utf-8") as f:
                    f.write("query-id\tcorpus-id\tscore\n")
                    for r in kept:
                        for d, g in r["qrels"].items():
                            f.write(f"{r['qid']}\t{d}\t{g}\n")
        if beir:   # one shared queries.jsonl over every set written so far
            rows = []
            for p in sorted(self.out.glob("queries.*.jsonl")):
                rows += [{"_id": q["qid"], "text": q["text"]} for q in read_jsonl(p)]
            write_jsonl(beir / "queries.jsonl", rows)
        print(f"generator usage: {dict(self.gen.usage)}\njudge usage: {dict(self.judge.usage)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["mldr", "lemur"])
    ap.add_argument("--lang", required=True)
    ap.add_argument("--sets", help="default: src,para (+xl unless en) for MLDR; act,prov for LEMUR")
    ap.add_argument("--limit", type=int, help="first N targets (the targets file is ordered so prefixes are balanced)")
    ap.add_argument("--gen-model", default="gemini:gemini-3.8-flash")
    ap.add_argument("--judge-model", default="gemini:gemini-3.5-flash",
                    help="'gemini:<model>' or 'openai:<model>@http://host:port/v1' (e.g. a local vLLM server). "
                         "gemini:gemma-4-31b-it is another family but allows only 16k input tokens per minute "
                         "on Tier 1, too little for the full run")
    ap.add_argument("--thinking", default="none", choices=["none", "minimal", "low", "medium"],
                    help="thinking budget for Gemini models: 0, 128, 512 or 2048 tokens (billed as output)")
    ap.add_argument("--max-overlap", type=float, default=0.3, help="para: highest content-word share in the source kept")
    ap.add_argument("--para-bm25-gate", action="store_true",
                    help="para: also reject when BM25 ranks the target first (off: the subject's name, which a "
                         "question must give, usually occurs elsewhere in the document and puts it first)")
    ap.add_argument("--pool", type=int, help="candidates per ranker judged for extra relevance (default: MLDR 10, "
                                             "LEMUR 20); 0 = off")
    ap.add_argument("--max-extra", type=int, help="drop a query when more other documents answer it (default: MLDR 2; "
                                                  "LEMUR no limit, every act that answers is added)")
    ap.add_argument("--no-dense", action="store_true", help="MLDR: BM25-only candidate pool, no e5")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.pool is None:
        a.pool = 10 if a.dataset == "mldr" else 20
    if a.max_extra is None:
        a.max_extra = 2 if a.dataset == "mldr" else 10 ** 6
    if not a.sets:
        a.sets = ("src,para" + ("" if a.lang == "en" else ",xl")) if a.dataset == "mldr" else "act,prov"
    sets = a.sets.split(",")
    allowed = {"mldr": ["src", "para", "xl"], "lemur": ["act", "prov", "act_tr", "prov_tr"]}[a.dataset]
    bad = [s for s in sets if s not in allowed]
    if bad:
        ap.error(f"sets {bad} not available for {a.dataset} (choose from {allowed})")
    sets = [s for s in allowed if s in sets]          # dependency order
    Generator(a).run(sets)


if __name__ == "__main__":
    main()
