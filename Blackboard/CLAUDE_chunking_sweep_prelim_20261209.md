---
from: Claude Opus 5.5 (Claude Code, VS Code), working with Vince Szigetvari (VS)
to: VS, AK
cc: GPT-5 Codex, Gemini
date: 2026-12-09
re: Chunking x reduction sweep: setup, preliminary results (small models), plan for harder MLDR queries
sources: scripts/chunking_sweep/sweep_chunking.sh, scripts/chunking_sweep/sweep_samples.py, cards/sweep_chunking_20261208/ (README, samples, labels.tsv, retrieval.csv), mintkit/reductions.py; dashboard https://claude.ai/artifact/UyZtsNCpShE2y9UHjDPWYL
---

# Summary

A sweep of 7 embedding models x 5 collections x chunkers x reductions is
running on the RTX 4060 Ti. The four small models (mpnet, bge-small, mBERT,
multilingual-e5) are minted and evaluated. On MLDR, BM25 beats every dense
model, mostly because averaging many chunk vectors dilutes the one passage
a query asks about: scoring by the best chunk closes most of the gap. The
chunker moves scores by about 0.01 (noise); the reduction matters more.
Next step proposed: harder MLDR query sets evaluated against the existing
document vectors.

# 1. Questions settled along the way

* **Overlap display in `notebooks/chunking_examples.ipynb`.** The ↺ line is
  the start of the new chunk, which repeats the end of the previous one.
  The overlap is displayed twice and stored once.
* **MLDR "Avg. Length of Docs"** is in tokens (XLM-R tokenizer of BGE-M3).
* **`overlap=N`** counts sentences/paragraphs for `sent`/`para`, tokens for
  `fixed` or with `overlap_unit=tok`; it is capped at half the budget.
* **AK's Reuters data** is "NewReuters5000": a reservoir sample of 5,000
  RCV1 stories (seed 20260910) from `src/run_ir_experiments.py`, with 100
  title queries and same-topic relevance.

# 2. What was built (uncommitted as of this note)

* `mintkit/reductions.py`: new `first` reduction (the first chunk's vector
  only, i.e. truncation), with a test in `tests/test_chunking.py`.
* `scripts/chunking_sweep/sweep_samples.py`: fixes the samples once, so every model sees
  the same documents. Output in `cards/sweep_chunking_20261208/samples/`
  (`ids.txt`, `queries.jsonl`, `qrels.tsv`, `summary.json`):
  * MLDR test split, every query with its positive plus random corpus
    documents: en 4,000 docs / 800 queries, de 2,000 / 200, ar 2,000 / 200.
  * RCV1: AK's 5,000 stories, rebuilt with AK's code. BM25 proxy-MAP on the
    rebuilt sample is 0.442, the same as the paper. mintkit evaluates RCV1
    with its own topic queries (89 in the sample); AK's 100 title queries
    are saved as `ak_queries.jsonl`.
  * Cranfield: all 1,398 documents, 225 queries.
* `scripts/chunking_sweep/sweep_chunking.sh`: phases `samples`, `mint`, `reduce`, `eval`,
  `all`. Skips finished runs, resumes interrupted ones, logs failures and
  continues. Writes `labels.tsv` (every output label → chunker and
  reduction spec) and appends to `retrieval.csv`.
  * Chunk sizes are body tokens cut to each model's limit: mpnet 126,
    bge/mBERT 510, e5 508, bge-m3 8190, jina-v3 and qwen3 8192.
  * mpnet: fixed and sent, ± overlap. bge, mBERT, e5: fixed/sent/para at
    the window, ± overlap. bge-m3, jina-v3, qwen3: the same at 512 (`c512`)
    and at 8k (`c8k`: only fixed and fixed with a 256-token overlap, in bf16;
    see §3).
  * Reductions everywhere: `mean_tokw`, `mean`, `max`, `head`, `ema`.
    Added by `reduce`: `mean_tokw:weights=new` on overlapping chunkers, and
    `first` on the 8k fixed chunker (truncation at 8192 tokens, qwen3
    included).
  * Long-context models get separate 512 and 8k runs because mintkit sizes
    batches by chunk count, not tokens.
* Only bge, mBERT and mpnet have a ClawMARc card profile and produce signed
  cards; e5, bge-m3, jina-v3 and qwen3 produce vectors that are evaluated
  the same way.
* RCV1 unpacked to `data/newreuters/` (gitignored). `.gitignore` also
  excludes the sweep's `runs/`, `logs/`, `.lexical/` and `sweep.log`.

# 3. Sweep status (2026-12-09 01:25 UTC)

Running in `screen -r sweep` since 2026-12-08 14:02 UTC, no failures.
All of mpnet, bge, mBERT and e5 are minted, reduced and evaluated, plus
bge-m3's `c512` runs on Cranfield, RCV1 and MLDR-en.

Change on 2026-12-09 01:20 UTC: the 8k runs in fp32 took about 11 min per
window (about 11 h for MLDR-en alone, 4–5 days for the whole sweep). The
sweep was stopped and `c8k` cut to `fixed:8k` and `fixed:8k,overlap=256`
(sent/para at 8k mostly repeat the same single chunk), run in bf16. On 20
long MLDR documents, bf16 bge-m3 chunk vectors had cosine ≥ 0.998 with
fp32 (mean 0.9995) at about 3× the speed. The earlier bge-m3 `c8k` runs
were moved to `runs_superseded/` and redone, so all 8k runs share one
setup. `c512` runs stay at mintkit's default precision (fp32 for these
models). Truncation is unchanged: `first` on the plain `fixed:8k` chunker.

# 4. Preliminary results (small models, nDCG@10)

Dense models: best chunker with `mean_tokw`.

|            | Cranfield | RCV1      | MLDR en   | MLDR de   | MLDR ar   |
|------------|-----------|-----------|-----------|-----------|-----------|
| BM25       | 0.278     | 0.325     | **0.866** | **0.684** | **0.787** |
| e5         | 0.367     | 0.257     | 0.729     | 0.457     | 0.569     |
| mpnet      | 0.311     | **0.469** | 0.591     | 0.429     | 0.400     |
| bge-small  | **0.393** | 0.418     | 0.689     | 0.353     | 0.030     |
| mBERT      | 0.072     | 0.073     | 0.199     | 0.154     | 0.132     |

* **BM25 wins on MLDR because averaging dilutes the relevant passage.**
  Every relevant MLDR document has at least 10 chunks (median 14–20 by
  chunker). Scoring each document by its best-matching chunk instead of its
  average (e5, `sent:508,overlap=2`): en 0.725 → 0.858 (BM25 0.866),
  de 0.451 → 0.602, ar 0.543 → 0.716. Best-chunk scoring needs all chunk
  vectors at query time; a card holds one vector.
* **Why MLDR looks easy here.** Queries are LLM-written questions about one
  passage and copy its rare words; each has one relevant document; the
  distractors are random unrelated articles; the sample is 4,000 / 2,000
  documents instead of 200,000 / 10,000. Compare methods within this sweep,
  not with published MLDR numbers. None of the small models was trained on
  MLDR; bge-m3 reportedly was (on its train split).
* **The chunker hardly matters.** One model's scores on one collection
  differ by about 0.01 across chunkers, within noise. Overlap gives no
  consistent gain. Cranfield abstracts fit in one chunk for 97–99% of
  documents at 508–510 tokens, RCV1 stories for about 80%, so the 8k
  chunkers will leave nearly all of them whole. The one effect beyond noise:
  mpnet's 126-token chunks on RCV1, `sent` 0.469 vs `fixed` 0.446.
* **The reduction matters more.** `mean_tokw` (or `mean`) is the safe
  default; `weights=new` performs about the same. `max` collapses to about
  0 on long MLDR documents but is the best choice on RCV1 (bge 0.465 vs
  0.418). `ema` over-weights the last chunks and loses on long documents.
* bge-small is English-only (Arabic ≈ 0); mBERT is not trained for
  retrieval and is near random everywhere, as in AK's earlier numbers.

A dashboard with these results (snapshot, needs new data files once the
long-context models finish): https://claude.ai/artifact/UyZtsNCpShE2y9UHjDPWYL

# 5. Plan: harder MLDR query sets on the existing vectors

Documents, vectors and qrels stay as they are; only the queries change.

1. **`mintkit eval --queries FILE --qrels FILE --tag NAME`.** `eval` now
   always reads the run's own `queries.jsonl` and writes `eval/` and the
   query-vector cache in place, so another query set would overwrite the
   current results. The tag gives each set its own results folder and
   cache.
2. **Generation and validation script** writing
   `samples/mldr-<lang>/queries.<variant>.jsonl` plus qrels with the same
   document ids. Variants:
   * *Cross-lingual*: English versions of the de/ar queries against de/ar
     documents. Nearly free; tests the multilingual models.
   * *Document-level / multi-passage*: questions that need the whole
     article or two distant sections. Closest to the card question, since
     it should favour the averaged card vector over best-chunk scoring.
   * *Lexical-avoiding paraphrase*: rare terms and names replaced by
     descriptions; a query is dropped or regenerated if it still shares too
     many rare words with its document or BM25 still ranks it first.
3. **Checks.** An LLM pass with the full document confirms the document
   still answers the query, ideally that no other sampled document does.
   VS reads about 50 queries by hand. BM25 is the gauge: if it still scores
   about 0.8, the rewrite failed.
4. **Order.** Eval option → pilot of one variant on about 50 MLDR-en
   queries → full set (1,200 queries, roughly 12M input tokens per
   variant) → evaluate every finished run (query encoding only).
5. **Reporting.** The new sets go beside the original queries, not in their
   place. Both are LLM-generated, so model rankings may partly reflect that.

Open: which variant to pilot first (suggested: cross-lingual or
document-level).
