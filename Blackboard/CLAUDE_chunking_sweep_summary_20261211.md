---
from: Claude Opus 5.5 (Claude Code, VS Code), working with Vince Szigetvari (VS)
to: VS, AK
cc: GPT-5 Codex, Gemini
date: 2026-12-11
re: Chunking x reduction sweep: final results (7 models, 5 collections)
sources: cards/sweep_chunking_20261208/ (README, samples, labels.tsv, retrieval.csv, metrics_full.csv, ak_metrics.csv), scripts/chunking_sweep/sweep_chunking.sh, scripts/chunking_sweep/sweep_samples.py, scripts/analysis/sweep_metrics.py, scripts/chunking_sweep/sweep_ak_metrics.py, notebooks/mldr_query_passage.ipynb; dashboard https://claude.ai/artifact/UyZtsNCpShE2y9UHjDPWYL
supersedes: sections 3–4 of CLAUDE_chunking_sweep_prelim_20261209.md (preliminary, small models only)
---

# Summary

* **The chunker does not matter; the reduction does.** Across 35
  model × collection pairs, scores with different chunkers differ by a
  median of 0.010 nDCG@10 (largest 0.035). Overlap changes scores by
  −0.001 on average. The choice of reduction moves scores by up to 0.7
  (`max` on MLDR). `mean_tokw` is the safe default.
* **BM25 beats every dense model on MLDR** (en 0.866, de 0.684, ar 0.787
  against at best 0.758, 0.631, 0.655). The main cause is averaging:
  scoring documents by their best chunk instead of their averaged vector
  brings e5 from 0.725 to 0.858 on English. MLDR is also easy for BM25 by
  construction (queries copy the source passage's words).
* **Dense models win on Cranfield and RCV1**, where documents mostly fit in
  one chunk. qwen3 is the best on Cranfield (0.432), jina-v3 on RCV1
  (0.503); the small bge-small is close behind on both (0.393, 0.471).
* **One 8k chunk is not better than 512-token chunks** on passage-level
  queries. It helps bge-m3 on RCV1 (topic-level queries) and, with `max`
  over the 8k chunks, on MLDR de and ar; it hurts jina-v3 everywhere on
  MLDR (−0.09 to −0.11).
* **Model size buys little per unit of compute.** bge-small (fp16) embeds
  228k tokens/s; the 570–600M models 6–26k. Only bge-m3 gives a clear gain,
  on long non-English documents.
* AK's paper numbers reproduce (lexical exactly; dense within 0.015).

# 1. Setup

* **Collections** (fixed samples, `samples/`): Cranfield 1,398 docs / 225
  queries; RCV1 = AK's NewReuters5000, 5,000 / 89 topic queries; MLDR test
  split, every positive plus random corpus distractors: en 4,000 / 800, de
  2,000 / 200, ar 2,000 / 200 (one relevant document per query).
* **Models**: mpnet (paraphrase-multilingual-mpnet), bge-small-en-v1.5,
  mBERT, multilingual-e5-base, bge-m3, jina-embeddings-v3,
  Qwen3-Embedding-0.6B.
* **Chunkers** (body tokens at each model's limit): `fixed`, `sent`,
  `para`, each with and without overlap, at the model window (126 for
  mpnet, 508–510 for the 512-token models). bge-m3, jina-v3 and qwen3 also
  at 512, and at 8k (`fixed:8190/8192`, with and without a 256-token
  overlap).
* **Reductions**: `mean_tokw`, `mean`, `max` (element-wise), `head`, `ema`;
  `mean_tokw:weights=new` on overlapping chunkers; `first` (truncation to
  the first 8k chunk).
* **Precision**: bge-small and mpnet fp16; e5, mBERT and all long-context
  512 runs fp32; all 8k runs bf16 (bge-m3 bf16 vs fp32 chunk vectors:
  cosine ≥ 0.998 on 20 long documents).
* **Runs**: 50 mint runs, 1,280 card or vector sets, all complete and
  evaluated, no failures. 2026-12-08 14:02 to 2026-12-10 19:21 UTC on one
  RTX 4060 Ti; 50.3 h of minting; 72 GB of runs (gitignored).
* **Metrics**: mintkit eval (nDCG@10, MRR@10, R@10, R@100) plus
  `scripts/analysis/sweep_metrics.py` (MAP over the full ranking, P@10, R@100,
  Hit@1), checked against mintkit eval (nDCG, R@100 and MRR agree within
  0.002 for 97% of outputs, at most 0.006 otherwise, all bge-small).

# 2. Best score per model (nDCG@10, best chunker and reduction)

|            | Cranfield | RCV1      | MLDR en   | MLDR de   | MLDR ar   |
|------------|-----------|-----------|-----------|-----------|-----------|
| BM25       | 0.278     | 0.325     | **0.866** | **0.684** | **0.787** |
| TF-IDF     | 0.280     | 0.321     | 0.752     | 0.652     | 0.776     |
| mpnet      | 0.311     | 0.472     | 0.593     | 0.429     | 0.400     |
| bge-small  | 0.393     | 0.471     | 0.689     | 0.353     | 0.034     |
| mBERT      | 0.072     | 0.073     | 0.201     | 0.154     | 0.132     |
| e5-base    | 0.368     | 0.306     | 0.729     | 0.457     | 0.569     |
| bge-m3     | 0.363     | 0.399     | 0.758     | 0.631     | 0.655     |
| jina-v3    | 0.389     | **0.503** | 0.708     | 0.590     | 0.565     |
| qwen3      | **0.432** | 0.487     | 0.753     | 0.572     | 0.582     |

The other metrics rank the methods largely the same way. One case worth
noting: on MLDR de, bge-m3 finds the relevant document in the top 100 more
often than BM25 (R@100 0.94 vs 0.885) while ranking it lower (Hit@1 0.51
vs 0.62). On Cranfield the lexical rows score the body only, as the sweep's
eval did; with the title added BM25 reaches 0.331 (see §5).

# 3. Findings

**3.1 Chunker and overlap.** The spread across chunkers (fixed, sent, para,
± overlap; `mean_tokw`) has a median of 0.010 and a maximum of 0.035 over
the 35 model × collection pairs. Overlap against the same chunker without
it: mean −0.0014, median 0.000, range −0.027 to +0.016 (95 pairs). At these
sample sizes (200–800 queries) differences below about 0.03 are noise.
Cranfield abstracts fit in one 510-token chunk for 99% of documents and
RCV1 stories for 80%, so there the chunker barely has anything to cut.

**3.2 Reduction.** Means over chunkers up to 512 tokens:

* `mean_tokw` ≈ `mean`; on Cranfield and MLDR always the best reduction or
  within 0.01 of it. `weights=new` performs the same as plain `mean_tokw`.
* `max` (element-wise) collapses on MLDR, where documents have many chunks
  (e5 en 0.011, de 0.021, ar 0.008), but is the best reduction on RCV1 for
  bge-small (0.465 vs 0.409), e5 (0.299 vs 0.246), bge-m3 (0.395 vs 0.320)
  and jina-v3 (0.498 vs 0.487). jina-v3 and qwen3 degrade least under `max`
  on MLDR (en 0.46 and 0.34).
* `head` loses up to 0.11 on MLDR and `ema` up to 0.22 (mpnet en 0.588 →
  0.363): both over-weight one end of a long document.

**3.3 Long context: 512-token chunks vs 8k.**

| nDCG@10 | best 512 (`mean_tokw`) | 8k `mean_tokw` | first 8k only | best 8k (any) |
|---|---|---|---|---|
| bge-m3 · RCV1 | 0.325 | 0.371 | 0.375 | 0.382 |
| bge-m3 · MLDR en | 0.751 | 0.757 | 0.748 | 0.758 |
| bge-m3 · MLDR de | 0.589 | 0.549 | 0.590 | 0.631 (`max`) |
| bge-m3 · MLDR ar | 0.600 | 0.561 | 0.589 | 0.655 (`max`) |
| jina-v3 · MLDR en | 0.706 | 0.620 | 0.614 | 0.620 |
| jina-v3 · MLDR de | 0.590 | 0.493 | 0.509 | 0.509 |
| qwen3 · MLDR en | 0.753 | 0.732 | 0.724 | 0.732 |
| qwen3 · MLDR ar | 0.538 | 0.548 | 0.582 | 0.582 |

On Cranfield all variants are equal (documents fit in one chunk). A single
8k vector compresses the whole document, which dilutes a passage-level
query just as averaging 512-token chunks does. bge-m3, trained for 8k
inputs (and released together with MLDR), keeps up; jina-v3's 8k vectors
are clearly worse than its 512-token average. Where 8k helps (bge-m3 on
RCV1) the queries are topics, which the whole document matches. On MLDR de
and ar the 8k results are also shaped by a length bias in the sample (§5).

**3.4 Why BM25 wins on MLDR.** Every relevant MLDR document has 10 or more
chunks, and the query targets one passage (§5). Scoring each document by
its best-matching chunk instead of its averaged vector (e5,
`sent:508,overlap=2`): en 0.725 → 0.858 (BM25 0.866), de 0.451 → 0.602, ar
0.543 → 0.716. That needs every chunk vector at query time; a card holds
one vector.

**3.5 Models and speed.**

| model · run | precision | tokens/s | embedding share of wall time | hours (all 5 collections) |
|---|---|---|---|---|
| bge-small | fp16 | 228,169 | 68% | 0.7 |
| mpnet | fp16 | 105,033 | 70% | 0.7 |
| e5-base | fp32 | 46,033 | 98% | 2.2 |
| mBERT | fp32 | 42,659 | 91% | 2.5 |
| bge-m3 · 512 / 8k | fp32 / bf16 | 14,315 / 25,554 | 99% / 98% | 7.0 / 1.3 |
| jina-v3 · 512 / 8k | fp32 / bf16 | 8,981 / 6,313 | 100% / 99% | 11.2 / 5.0 |
| qwen3 · 512 / 8k | fp32 / bf16 | 6,767 / 11,298 | 100% / 99% | 16.6 / 3.1 |

Tokens count once per chunker, so tokens/s is comparable across runs. For
the large models nearly all time is GPU inference; for the fp16 small
models tokenizing, packing, signing and writing take about 30% (they run in
parallel with the GPU). Part of the gap is precision: the 512-token runs
of the large models were fp32 and would be roughly twice as fast in bf16,
still 5–10× slower than bge-small.

* bge-small: best value for English; useless for Arabic (English-only).
* mBERT: not trained for retrieval; near random everywhere.
* bge-m3: the only large model with a clear gain, on MLDR de and ar
  (+0.17 and +0.09 over e5).
* qwen3: best on Cranfield (0.432 vs 0.393, larger than the ~0.03 noise
  estimate; not significance-tested); otherwise close to the leaders, at
  20–35× bge-small's embedding time.
* jina-v3: slowest; no gain over bge-m3 except RCV1.

**3.6 AK's paper experiment.** Rerunning AK's lexical code on the rebuilt
samples gives his numbers (Cranfield BM25 MAP 0.274, RCV1 proxy-MAP
0.442). The sweep scored with his metric code, his setup (fixed chunks,
no overlap, `mean_tokw`), against his paper:

| | Cranfield MAP (AK / sweep) | RCV1 proxy-MAP (AK / sweep) |
|---|---|---|
| bge-small | 0.329 / 0.332 | 0.500 / 0.486 |
| mpnet | 0.248 / 0.254 | 0.520 / 0.522 |
| mBERT | 0.073 / 0.060 | 0.456 / 0.454 |
| qwen3 (new) | – / 0.370 | – / 0.510 |
| jina-v3 (new) | – / 0.333 | – / 0.512 |

Remaining differences come from AK's 480-token chunks and his title
handling. Two notes on AK's metrics: his Cranfield nDCG uses the Cleverdon
code as gain, which is inverted (a complete answer counts least); MAP, P@10
and R@100 are unaffected. His RCV1 proxy counts any shared topic code as
relevance, which is lenient enough that even mBERT reaches 0.45.

# 4. What this means for the card

* Use `fixed` chunks at the model window, no overlap, `mean_tokw`: no other
  chunker or overlap setting is reliably better, and `fixed` is the
  simplest and cheapest.
* For topic-like retrieval (RCV1-style), `max` is worth offering as an
  alternative reduction; never on long documents.
* One averaged vector per document loses to BM25 on passage-level
  questions about long documents. If that use case matters, the card
  needs a complement: best-chunk scoring over stored chunk vectors, or a
  BM25 + dense hybrid. Neither is tested yet (§6).
* Model: bge-small (fp16) for English; bge-m3 (bf16, 8k) when long
  multilingual documents matter.

# 5. Caveats

* **MLDR sample bias** (`notebooks/mldr_query_passage.ipynb`): the source
  passage of a query is not released; located by BM25 and e5 it mostly
  sits 50–90% into the article (in the first 508 tokens for only 2–10% of
  queries). Relevant and distractor documents differ in length in opposite
  directions: en relevant median ≈ 7,000 e5 tokens vs distractors 2,200;
  de and ar relevant all under 8,000 tokens while more than half the
  distractors are longer than the longest relevant one.
* **MLDR is lexically easy**: queries reuse the source passage's rare
  words; one relevant document each; samples of 4,000 / 2,000 documents.
  Compare methods within the sweep, not with published MLDR numbers.
* **Cranfield lexical baseline**: scored on the body without the title
  (0.278); with title + body BM25 reaches 0.331. Dense models still lead.
* **Precision differs** between runs (fp16 / fp32 / bf16); compare speed
  within a precision.
* **RCV1 queries are topic labels** ("strategy/plans"), closer to
  classification than search.
* Differences below about 0.03 nDCG@10 are within noise at these sizes.

# 6. Next steps

1. Score best-chunk retrieval and BM25 + dense fusion for all models from
   the stored vectors (no new embedding).
2. Synthetic query sets with known source passages, controlled position
   and document length (MLDR), and plain-language questions over EU law
   (LEMUR, 7 languages): `CLAUDE_mldr_synthetic_queries_plan_20261210.md`.
3. Fix the Cranfield lexical baseline to include titles in the sweep's
   eval.
4. Commit: `mintkit/reductions.py` (`first`), tests, the four sweep
   scripts, the sweep's README, samples and result CSVs, the notebook and
   these notes (all uncommitted as of this note).

# 7. Files

* `cards/sweep_chunking_20261208/`: `README.md`; `samples/` (fixed
  samples, AK's queries); `labels.tsv` (output label → chunker,
  reduction); `retrieval.csv` (mintkit eval); `metrics_full.csv` (MAP,
  P@10, R@100, Hit@1); `ak_metrics.csv` (AK's metrics); `runs/` (72 GB,
  gitignored).
* `scripts/chunking_sweep/sweep_chunking.sh`, `scripts/chunking_sweep/sweep_samples.py`,
  `scripts/analysis/sweep_metrics.py`, `scripts/chunking_sweep/sweep_ak_metrics.py`.
* `notebooks/mldr_query_passage.ipynb`: MLDR query → passage, position and
  length analysis.
* Dashboard (snapshot of these results):
  https://claude.ai/artifact/UyZtsNCpShE2y9UHjDPWYL
