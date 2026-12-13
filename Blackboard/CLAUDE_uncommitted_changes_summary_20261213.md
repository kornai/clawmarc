---
from: Claude Opus 5.5 (Claude Code, VS Code), working with Vince Szigetvari (VS)
to: VS, AK
cc: Sakher Alkhateeb
date: 2026-12-13
re: Summary of the uncommitted work on vincesz-fred since 028c8cd (2026-12-11 to 2026-12-13)
sources: git status / git diff on vincesz-fred; results dashboard https://claude.ai/artifact/UyZtsNCpShE2y9UHjDPWYL
---

# Summary

Since the last commit (`028c8cd`), four pieces of work have been added but not committed:

1. **Same-topic MLDR-en subsets.** A new sweep, with controls that reuse existing vectors.
2. **Synthetic and rephrased queries.** Pilots only; not yet done.
3. **Pairwise cosine analysis and a 768-truncation re-run.** Both cover the two sweeps.
4. **Housekeeping.** `scripts/` reorganised into per-experiment folders, README and mintkit README
   updated, and joined MLDR splits added to mintkit.

All results are on the dashboard linked above.

Before committing, `.gitignore` needs rules for `cards/topics_*/runs/` and `cards/topics_*/.lexical/`.
`cards/topics_mldr_en_20261212/` is 12 GB, almost all of it run vectors. The existing rules match
only `cards/sweep_*/`.

# 1. Same-topic MLDR-en subsets (done)

Plan and status: `Blackboard/CLAUDE_mldr_topic_subsets_plan_20261212.md`. Scripts:
`scripts/topic_subsets/`. Output: `cards/topics_mldr_en_20261212/`.

**Why.** On the random MLDR-en sample, a relevant article competes only with random Wikipedia
articles, so a query is easy to place. Same-topic distractors test whether a model can rank the
relevant article above similar ones.

**Topic assignment.** Every article of the 200,000-article MLDR-en corpus was assigned a Wikipedia
topic with the word-frequency topic models (`mldr_topics.py`).

**Collections.** Eight topics: human settlements, countries, leaders and politicians, musicians and
modern history (all level 2), plus everyday life, technology and science (level 1). Each collection
keeps every test and dev query whose relevant article is in the topic, which gives 56–110 queries
per topic and 686 in all. It then adds random same-topic articles up to 2,000 documents. Train
queries are left out, because several of the models were trained on MLDR train.

**Runs.** Every model ran with plain fixed chunks at its window and `mean_tokw`. The long-context
models ran at 512 and 8k, plus the first 8k chunk only. All 80 runs finished on 2026-12-13.

**Controls.** Each control keeps the same queries and relevant articles but uses random distractors.
Nothing was re-embedded:
- the relevant articles' vectors come from the topic run;
- the distractors are the chunking sweep's 3,200 random MLDR-en articles of the same model and
  chunker, leaving out the 21–39 per topic that also appear in the topic sample.

The control's scoring matches `mintkit eval` (for example, e5 MRR@10 0.6992 both ways).

**Results.**
- Same-topic distractors cost about 5–9 points of Hit@1.
- For dense models, 36% of queries rank their article lower than in the control and 10% higher.
  For BM25 it is 18% lower and 5% higher.
- BM25 is still the best method.
- The main topics drop the most: science about 13 points, technology 10, everyday life 9. Countries
  drops only 3.

**mintkit change.** `mintkit/sources/mldr.py` accepts joined splits such as `--split test+dev` in
corpus mode; a query ID that appears in two splits is an error. Tests are in
`tests/test_mintkit_sources.py`, and the full suite passes.

# 2. Synthetic queries (started, not done)

Plans: `Blackboard/CLAUDE_mldr_synthetic_queries_plan_20261210.md` (MLDR) and
`Blackboard/CLAUDE_lemur_synthetic_queries_plan_20261212.md` (LEMUR). Scripts:
`scripts/synthetic_queries/`. Notebook: `notebooks/synthetic_queries.ipynb`.

## Why

The MLDR results cannot say why a model wins or loses, because four effects are mixed together in
the original queries:

- **Unknown source passage.** We don't know which passage a query was written from, so
  passage-level evaluation is impossible.
- **Position skew.** That passage usually sits 50–90% of the way into the article. Only 2–10% of
  queries come from the first chunk, so truncation and position effects can't be measured.
- **Shared wording.** Queries copy the passage's rare words: about half to two thirds of a query's
  rare words occur in its source paragraph. This favours BM25 (0.87 nDCG@10 on en) and says little
  about semantic matching.
- **Length bias.** On en, relevant articles are much longer than the distractors. On de and ar they
  are shorter.

Synthetic queries fix this by writing each query from a passage we choose, in a document we choose,
stratified by position (head, body, tail) and by document length. The choice is recorded with the
query. The new queries target documents already in the samples, so only query encoding is needed
and nothing is re-minted.

LEMUR (EU environmental law, 7 parallel languages) adds everyday questions against legal text. These
should keep BM25 and TF-IDF from winning on shared wording alone. The revised LEMUR plan asks for
questions that single out one act among its nearest neighbours.

## What exists so far

- **Targets.** Chosen deterministically for MLDR: 600 en, 300 de and 300 ar
  (`samples/mldr-*/synthetic/targets.jsonl`). LEMUR en and de corpora are prepared.
- **MLDR pilot.** 12 en and 6 each de and ar targets, sets `src` (free question from the passage),
  `para` (rare words replaced) and `xl` (translation).
- **LEMUR pilot.** 9 acts in en and de, sets `act`, `prov` and their translations. Four of the 9
  English act questions were also answered by other acts, which led to the revised LEMUR plan.
- **Rephrasing experiments.** `mldr_rephrase.py` and `mldr_rephrase_kw.py` check how lexical MLDR
  is: 30 en and 10 each de and ar queries, rewritten without their shared words. Removing the shared
  words hurts BM25 most. On en, BM25 Hit@1 falls from 0.90 to 0.37 and e5 Hit@1 from 0.80 to 0.43.
  e5 drops too, so the original queries also help the dense model through shared words.

## What is not done

- The full generation run (about 1,200 MLDR targets × 2 sets, plus `xl` and `doc`, and the LEMUR set).
- Validation of the pilot (human read, acceptance thresholds).
- Evaluation of the new query sets against the sweep's vectors (`sweep_metrics.py --query-set`).

## Gemini API cost, and a local LLM next

The pilots used the Gemini API: gemini-3.8-flash generating and gemini-3.5-flash judging, and
gemini-2.5-flash for the rephrasing. The full plan is on the order of 25–35M input tokens with
regenerations, and judging sees the source plus up to 10 candidate chunks per query. That is not
cheap at API prices.

The full runs will therefore use a **local LLM**. `synth_lib.py`'s client already speaks to any
OpenAI-compatible endpoint (for example vLLM), so only the endpoint and model change. The plan's
open point stays: use different model families for the generator and the judge, and neither should
be a model whose embeddings are evaluated.

# 3. Pairwise cosines and the 768 truncation (done)

## Pairwise cosines

Scripts: `scripts/analysis/sweep_cosines.py`. Output: `cards/cosines_20261213/`.

**What was computed.** For every output of both sweeps:
- cosine statistics over all document pairs;
- AK's measure from the paper (min and max over 20 documents);
- Spearman agreement between models.

**Why AK's ranges are narrower.** The cause is the documents, not the pipeline:
- AK's own code reproduces the sweep's document vectors: cosine ≥ 0.98 on 20 MLDR-en documents.
- His archived vectors reproduce his published ranges exactly.
- His 20 documents are long research PDFs from one archive: one genre, with shared reference lists
  and citation vocabulary. Our collections mix subjects and genres.
- Document length explains only a little.
- Where the setups match, the numbers agree: on Cranfield the bge–mpnet Spearman correlation is
  0.744 here and 0.74 in the paper.

## 768 truncation

**What changed.** `sweep_metrics.py --dim 768` and `topic_controls.py --dim 768` re-score bge-m3,
jina-v3 and qwen3 with their vectors cut to the first 768 dimensions and L2-normalised again. This
applies to documents and queries alike, in both sweeps and the controls, from the stored vectors.

**Results.** The loss is small:
- jina-v3 and qwen3 stay within ±0.006 nDCG@10 (both are MRL-trained);
- bge-m3, which is not MRL-trained, loses about 0.01 on MLDR-en and up to 0.027 on RCV1.

Truncation hardly moves the cosine distributions. ROC curves were not recomputed at 768.

# 4. New models are vectors, not cards

e5, bge-m3, qwen3 and jina-v3 (and jina-v4) have **no card profile**. mintkit writes their document
and query vectors under `vectors/` for evaluation, but no signed `.cxcc` card. Only bge (profile 1),
mBERT (2) and MPNet (3) produce cards. Their profiles are in `EMBEDDING_PROFILES` in
`mintkit/libangel_mint.py` and in draft -02's embedding-profile registry.

## Truncate to 768

bge-m3, jina-v3 and qwen3 give **1,024 dimensions**. A card's arena is 2,816 bytes, shared between
the embedding and the text: 768 fp16 values take 1,536 bytes, and 1,024 would take 2,048 and leave
little room for text. Their card vector would therefore be the first 768 dimensions, L2-normalised
again.

The retrieval experiments must use the same truncated, re-normalised vectors, or they would measure
a vector the card never carries. Section 3 shows the cost is small. The dashboard's width pickers
show both widths, and **768 should be the reference** for any comparison meant to describe cards.

## What is needed to make them cards

1. **Register a profile per model.** For each model, record:
   - profile ID and model, with a pinned revision (jina-v3 also needs its remote-code commit);
   - fp16 at 768 dimensions;
   - the truncation rule: first 768 dimensions, then L2-normalise;
   - pooling, and the query and document prefixes or task adapters.

   Add the profiles to the spec's registry (a new draft), to `EMBEDDING_PROFILES`, and to the
   `profile` field in `mintkit/models.py`.
2. **Allow a card width smaller than the native width.** mintkit's packer already truncates and
   re-normalises (`produce.py`, `vector[:dim]`). However, `cli.py` currently requires `--card-dim`
   to equal a profile model's native width, and `embedding_policy_meta` checks the vector against
   the profile's dimension. Both must accept native 1,024 with card 768. The sidecar's `mrl` block
   (`native_dim`, `card_dim`, `mrl_trained`) already records it.
3. **Record long-context chunking.** For the 8k chunkers, check that the card's chunking metadata
   fits and is enough to reproduce the vector.
4. **Publish model root cards.** Model archives and root cards go in `src/model_resources/` (via
   `src/mint_model_cards.py`), with SHA-256 sums and IPFS/Swarm references, as for the current three
   models.
5. **Check the C verifier.** It must accept the new profile IDs, and golden cards should be added to
   the tests.

e5 (768 native) needs only steps 1, 4 and 5.

# 5. Housekeeping

- **Scripts.** `scripts/` is split into `tooling/`, `chunking_sweep/`, `analysis/`,
  `synthetic_queries/` and `topic_subsets/`. Paths, imports and the notebook are updated, and every
  script was checked to start.
- **README.** The top-level `README.md` has a table of the scripts and an entry for Sakher's PR-1
  (`reference/at_scale/`).
- **mintkit README.** `mintkit/README.md` now lists the models, chunkers and reductions, joined MLDR
  splits, and what PR-1 contributed to mintkit. Only the persistent lexical store has been ported.
- **Blackboard.** The notes were updated for the new script paths. The MLDR synthetic-query plan's
  LEMUR section is marked as superseded.
- **.env.** `.env` is now in `.gitignore`.
- **Chunking sweep outputs.** Added `roc.json` and `metrics_full_d768.csv` to
  `cards/sweep_chunking_20261208/`.
