---
from: Claude Opus 5.5 (Claude Code, VS Code), working with Vince Szigetvari (VS)
to: VS, AK
cc: Áron Világi, GPT-5 Codex, Gemini
date: 2026-12-13
re: 512-token vs 8k-token chunks on MLDR-en for jina-v3, qwen3 and bge-m3: what changes, and why
sources: cards/sweep_chunking_20261208/ (mldr-en runs), cards/topics_mldr_en_20261212/ (8 topic subsets, metrics_full.csv); scripts/analysis/long_context_checks.py; cards/long_context_20261213/ (long_context_per_query.csv, long_context_runs.csv, precision_subset_ids.txt); Blackboard/CLAUDE_chunking_sweep_summary_20261211.md
---

# Summary

* **bge-m3 gains a little from 8k chunks, qwen3 loses a little and jina-v3
  loses a lot.** Mean nDCG@10 change from 512 to 8k over 1,486 MLDR-en
  queries: bge-m3 **+0.012** (95% CI +0.001 to +0.023), qwen3 **−0.015**
  (−0.025 to −0.006), jina-v3 **−0.089** (−0.101 to −0.078). The direction
  is the same with random distractors (the sweep sample) and with
  same-topic distractors (the topic subsets).
* **Precision is not the cause.** The 8k runs used bf16 and the 512 runs
  fp32. Re-encoding 500 documents at 8k in fp32 gives the same scores as
  bf16 (jina-v3 0.630 vs 0.630, qwen3 0.687 vs 0.688), with vector cosine
  ≥ 0.9985.
* **jina-v3's 8k vector is a different representation, not a summary of
  its pieces.** Its cosine to the average of its own 512-token chunk
  vectors falls from 0.93 (documents ≤ 2k tokens) to 0.79 (over 8k). Its
  8k document vectors also bunch together (mean pairwise cosine 0.11 →
  0.16), so documents become harder to tell apart. qwen3 stays close to
  its 512 average (0.96 → 0.95). bge-m3 diverges too (0.94 → 0.89), but in
  its case the change helps.
* **The loss does not depend on document length or passage position**,
  within what MLDR-en lets us test. Every relevant article is at least
  4.5k–6k tokens long (depending on the tokenizer), and 95% of the source passages lie in the second half
  of the article, so short documents and early passages cannot be tested
  properly.
* **Recommendation:** use 512-token chunks with `mean_tokw` for jina-v3
  and qwen3. For bge-m3, 8k is slightly better, and either setting is
  defensible.
* **Likely explanation (inferred, not tested):** bge-m3 was trained for
  long-document retrieval, MLDR included. jina-v3 and qwen3 accept 8k
  inputs, but their retrieval training seems to have covered long inputs
  less, and jina-v3 the least.

# 1. Setup

* **Collections**: the MLDR-en sweep sample (4,000 documents, 800 test
  queries, random distractors) and the eight same-topic MLDR-en subsets
  (2,000 documents each, 686 test and dev queries in all, same-topic
  distractors). That gives 1,486 query evaluations. Some queries appear in
  both, against different distractors, so the confidence intervals, which
  treat them as independent, are slightly too narrow.
* **Settings**: fixed chunks without overlap at 512 tokens, against fixed
  chunks without overlap at the model's 8k limit (8,192 tokens for jina-v3
  and qwen3, 8,190 for bge-m3). Both are reduced with `mean_tokw`. Most
  MLDR-en articles fit in one 8k chunk, so the 8k vector is usually the
  model's own encoding of the whole article.
* **Precision**: the 512 runs used fp32 and the 8k runs bf16, as in both
  sweeps. Query vectors are identical in both runs (cosine 1.000), because
  eval encodes queries the same way for both. Only document vectors
  differ.
* One relevant document per query, so nDCG@10 = 1/log₂(rank + 1) if the
  relevant document is in the top 10.

# 2. Retrieval quality

| nDCG@10 | 512 | 8k | 8k − 512 | 95% CI | 8k better / worse (share of queries) | Hit@1 512 → 8k |
|---|---|---|---|---|---|---|
| bge-m3 | 0.737 | 0.749 | **+0.012** | +0.001 to +0.023 | 21% / 16% | 0.649 → 0.651 |
| qwen3 | 0.733 | 0.718 | **−0.015** | −0.025 to −0.006 | 16% / 20% | 0.645 → 0.634 |
| jina-v3 | 0.691 | 0.602 | **−0.089** | −0.101 to −0.078 | 10% / 40% | 0.600 → 0.499 |

By collection (the change from 512 to 8k is in brackets):

| nDCG@10 | sweep sample, random distractors | topic subsets, same-topic distractors |
|---|---|---|
| bge-m3 | 0.748 → 0.757 (+0.009) | 0.725 → 0.741 (+0.015) |
| qwen3 | 0.748 → 0.732 (−0.016) | 0.716 → 0.701 (−0.015) |
| jina-v3 | 0.706 → 0.620 (−0.086) | 0.673 → 0.581 (−0.092) |

Harder distractors lower every score by about 0.02–0.04 but do not change
the 512-vs-8k gap. So the gap is a property of each model on long input.
Across the eight topics, jina-v3 is worse at 8k in all 8, qwen3 in 7 and
bge-m3 in 3.

In the sweep, 8k with element-wise `max` was bge-m3's best MLDR-en setting
(0.758). Taking only the first 8k chunk (truncation) was never better than
averaging all 8k chunks for any of the three models (topic subsets:
bge-m3 0.732, qwen3 0.686, jina-v3 0.573).

# 3. Checks on the cause

## 3.1 Precision (bf16 vs fp32): ruled out

No MLDR-en document is short enough to give both settings identical input;
the shortest is about 800 tokens. So 500 documents of the people-musicians
topic were re-encoded at 8k in fp32: all 56 relevant documents plus 444
random distractors (`cards/long_context_20261213/precision_subset_ids.txt`).

| 500-document subset, 56 queries | cosine fp32 vs bf16 (min) | nDCG@10, 512 fp32 | 8k bf16 | 8k fp32 |
|---|---|---|---|---|
| jina-v3 | 0.9999 | 0.717 | 0.630 | 0.630 |
| qwen3 | 0.9985 | 0.725 | 0.688 | 0.687 |

bge-m3 was checked earlier in the chunking sweep (cosine ≥ 0.998 on 20
long documents).

## 3.2 What the 8k vector looks like

Median cosine between a document's 8k vector and the `mean_tokw` average of
its 512-token chunk vectors, by document length:

| Model | ≤ 2k tokens | 2k–4k | 4k–8k | > 8k |
|---|---|---|---|---|
| bge-m3 | 0.94 | 0.90 | 0.88 | 0.89 |
| qwen3 | 0.96 | 0.95 | 0.95 | 0.95 |
| jina-v3 | 0.93 | 0.87 | 0.81 | 0.79 |

How spread out the document vectors are, and how strongly the average
query–document score depends on document length (correlation with
log tokens). Means over the 9 collections:

| Model | pairwise doc cosine, 512 → 8k | score vs length correlation, 512 → 8k |
|---|---|---|
| bge-m3 | 0.48 → 0.45 | 0.58 → 0.80 |
| qwen3 | 0.32 → 0.27 | 0.28 → 0.33 |
| jina-v3 | 0.11 → 0.16 | 0.29 → 0.52 |

* jina-v3 is the only model whose document vectors move closer together at
  8k. Together with its large drift away from the 512 average, this
  suggests a more generic whole-article representation in which the query's
  passage stands out less.
* Both bge-m3 and jina-v3 become more length-driven at 8k (long documents
  score higher for every query). Relevant articles are long (at least 4.5k–6k
  tokens), so this bias alone does not explain jina-v3's loss: bge-m3 has
  the stronger bias and gains. In both settings, the documents that outrank
  the relevant one are mostly long (about 61–67% over 4k tokens, against
  26% of the corpus).

## 3.3 Document length: no trend in the testable range

| 8k − 512, nDCG@10 | relevant document ≤ 8k tokens (shortest 4.6k–6k) | > 8k tokens |
|---|---|---|
| bge-m3 | +0.013 (989) | +0.010 (497) |
| qwen3 | −0.020 (1,052) | −0.005 (434) |
| jina-v3 | −0.087 (989) | −0.093 (497) |

Query counts are in brackets. The qwen3 counts differ because of its
tokenizer. Relevant documents under 4.6k tokens (qwen3 tokenizer) or 6k
tokens (bge-m3 and jina-v3 tokenizers) do not occur, so the claim
that 8k hurts more as documents get longer cannot be tested on MLDR-en
queries. The vector drift in §3.2, however, does grow with length.

## 3.4 Position of the source passage: mostly untestable

Each query's source paragraph was located in its relevant document with
BM25 over paragraphs (as in `notebooks/mldr_query_passage.ipynb`). Only
queries whose best paragraph scores at least 1.5× the runner-up (676 of
1,486) are kept.

| 8k − 512, nDCG@10 | paragraph at 0–50% | 50–75% | 75–100% | inside the first 512 tokens |
|---|---|---|---|---|
| queries | 31 | 432 | 213 | 15 |
| bge-m3 | −0.027 | +0.032 | −0.001 | +0.055 |
| qwen3 | +0.022 | −0.019 | −0.023 | +0.049 |
| jina-v3 | −0.143 | −0.089 | −0.082 | −0.078 |

jina-v3 loses at every position, so its loss is not about where the
passage is. qwen3 gains on early passages and loses on late ones, which
hints that its single 8k vector underweights the end of an article. But
the early bins have 15–31 queries, which is too few to rely on. Synthetic
queries from chosen passage positions (`samples/mldr-en/synthetic`, so far
an 11-query pilot) are needed to test position properly.

# 4. Consequences

* **Chunk setting per model** (also for the anchor experiments in
  `dim_red/CLAUDE_anchor_fisher_rao_plan_20261213.md`): 512 for jina-v3 and qwen3.
  For bge-m3, either 512 or 8k; 8k is better by about 0.01, and 8k with
  `max` was its best MLDR-en setting in the sweep.
* **8k is not the default for long-context models.** A larger window helps
  only a model trained to use it.
* **Open:** the position effect for qwen3 (needs the synthetic queries
  with controlled positions), and whether jina-v3's long-input loss has a
  documented cause (its training data or long-context method). The latter
  would need a check of its model card or paper; this report does not claim
  one.

# 5. Reproduce

```
myenv/bin/python scripts/analysis/long_context_checks.py cards/long_context_20261213
```

This writes `long_context_per_query.csv` (rank and nDCG of each query in
both settings, document length and located paragraph position) and
`long_context_runs.csv` (vector statistics per collection and model). The
fp32 re-encode used `mintkit mint mldr:en --split test+dev --sample
ids:cards/long_context_20261213/precision_subset_ids.txt --chunkers
fixed:8192 --reductions mean_tokw --precision fp32 --batch-chunks 1`,
once per model (qwen3 about 15 min, jina-v3 about 20 min on the RTX 4060
Ti). Its runs were written to a scratch directory and are not kept.
