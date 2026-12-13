# Plan: cards and vectors for same-topic MLDR-en subsets (2026-12-12)

Status: implemented, sweep not started (scripts below). Second revision: test and dev queries only (no train), 8 topics mixing level-1 and level-2, 56–110 queries per topic (all test and dev), 2,000 documents per topic.

## Goal

Hard retrieval collections made only of English MLDR articles from **one topic**, with the original MLDR queries. Same-topic articles share vocabulary, so the relevant article competes with similar ones rather than with random Wikipedia. Embed each topic subset with every sweep model, using only plain fixed chunking and the `mean_tokw` reduction, and evaluate dense and lexical retrieval per topic.

## What exists

- **Topics for all 200,000 en corpus articles**, from the word-frequency topic models in `~/project/topic_models` (11 main topics, 89 subtopics, best topic plus runner-up). Made by `scripts/topic_subsets/mldr_topics.py`; the outputs are in `data/mldr/topics/` (`en_topics.tsv` has both the subtopic `topic` and the level-1 `main_topic`; `en_topic_scores.npy`). Overview dashboard: https://claude.ai/artifact/QD7A2QLLURKjyXJdoASMVs
- **Queries:** test (800) and dev (200). Every query has exactly one relevant article, and no article has two queries.
- **Train queries are not used.** Several models we evaluate were trained on MLDR train, so their train queries would flatter those models.
- **First test** (`scripts/topic_subsets/mldr_topic_subsets.py`, `data/mldr/topics/subsets/`): on the same ~100 test and dev queries per topic, 4,000 same-topic documents vs 4,000 random ones.
  - Hit@1 drops 4–11 points for BM25 and e5 alike.
  - BM25 over the whole topic (12k–27k documents) drops 15–27 points.
  - So size within a topic matters more than topicality alone.
- **Sweep tooling:** `scripts/chunking_sweep/sweep_chunking.sh` and `scripts/chunking_sweep/sweep_samples.py` (samples, mint, reduce, eval, labels), reused as far as possible.

## Topics, queries and sample sizes

- **Topics:** 8, some level-2 (subtopic) and some level-1 (main topic, all its subtopics together). A level-1 topic's articles are those whose `main_topic` matches.
- **Queries:** all test and dev queries of the topic, **56–110 per topic**. None are dropped.
- **Documents:** **N = 2,000 per topic**: the relevant articles of all queries used, plus a seeded random sample of the topic's other articles up to 2,000.

| topic | level | articles | test | dev | test+dev | queries used | N |
|---|---|---|---|---|---|---|---|
| geography › human settlements | 2 | 27,357 | 83 | 15 | 98 | 98 | 2,000 |
| geography › continents and regions, countries | 2 | 23,961 | 89 | 19 | 108 | 108 | 2,000 |
| people › leaders and politicians | 2 | 18,510 | 86 | 24 | 110 | 110 | 2,000 |
| people › musicians | 2 | 17,657 | 47 | 9 | 56 | 56 | 2,000 |
| history › modern history | 2 | 12,097 | 82 | 21 | 103 | 103 | 2,000 |
| everyday life | 1 | 15,138 | 54 | 15 | 69 | 69 | 2,000 |
| technology | 1 | 12,526 | 59 | 26 | 85 | 85 | 2,000 |
| science | 1 | 11,125 | 44 | 13 | 57 | 57 | 2,000 |
| **8 topics** | | | **544** | **142** | **686** | **686** | **16,000** |

- The level-2 topics sit under geography, people and history; the level-1 topics are everyday life, technology and science. Each article has exactly one subtopic, so the 8 topics don't overlap and no document is embedded twice.
- Everyday life is mostly recreation and entertainment (13,473 of 15,138 articles, 57 of 69 queries); technology and science are genuinely mixed (technology: transportation 31 queries, media and communication 18, the rest spread; science: biology of specific organisms 20, the rest spread). The level-1 topics are therefore broader, and likely easier, than the level-2 ones; the random control below accounts for that.

## Models, chunkers, reduction

Only plain fixed chunking without overlap, and only `mean_tokw`:

| model | group: chunker |
|---|---|
| mpnet | `w128`: fixed:126 |
| bge, mbert | `w512`: fixed:510 |
| e5 | `w512`: fixed:508 |
| bge-m3 | `c512`: fixed:512; `c8k`: fixed:8190 (bf16) |
| jina-v3 | `c512`: fixed:512; `c8k`: fixed:8192 (bf16) |
| qwen3 | `c512`: fixed:512; `c8k`: fixed:8192 (bf16) |

`first` on the 8k chunker (the truncation baseline) costs nothing extra: it is `mintkit reduce` on the cached chunk vectors. I suggest adding it so the topic results stay comparable with the sweep's truncation rows. bge, mbert and mpnet produce signed cards; the others produce vectors, as in the sweep.

## Random-distractor control

**What it is.** A second collection for each topic, with the same queries and the same relevant articles, where the other documents are drawn at random from the **whole** corpus instead of from the same topic. Same size N. The two collections differ only in what the relevant article competes against, so the score difference is the effect of same-topic distractors. In the first test this was 4–11 points of Hit@1. Without a control, a topic's lower score can't be told apart from "these queries are harder" or "this topic's articles are longer".

**Built from existing vectors, no new embedding.**
- The chunking sweep's mldr-en sample (`cards/sweep_chunking_20261208/samples/mldr-en`) is the 800 test relevant articles plus **3,200 random corpus articles**. Every model already has vectors for it with the same fixed no-overlap chunkers and `mean_tokw` (and `first` on 8k), under the same labels.
- The pool is those 3,200 random articles (not the 800 test relevant ones, which aren't a random draw). Any pool article that is also in the topic's sample is left out: 21–39 per topic. The pool is shuffled once with a fixed seed, the same for every topic.
- A topic's control is its relevant articles' vectors, taken from the topic run, plus the first 2,000 − Q pool articles' vectors, taken from the sweep's mldr-en run of the same model and group.
- The topic run and the reference run must agree on model spec, revision, precision and seed; the script refuses to mix otherwise. Outputs are matched by chunker hash and reduction hash.
- Both collections are scored by the same script with the same code (exact cosine over the float32 vectors; BM25 and TF-IDF on the full texts; MRR@10, nDCG@10, R@10, R@100, Hit@1), plus each query's rank of its relevant article in both, for paired comparisons. Checked against `mintkit eval` on the sweep's e5 run: identical MRR@10.
- Because the pool is shared, controls of different topics share distractors, which also keeps them comparable with one another. About 5–14% of a random pool falls in any given big topic by chance; that is what "random" means here.

## Cost

From the sweep's mldr-en timings (4,000 documents; fixed without overlap is about 15% of a 512-window run's chunks and half of an 8k run's):

| per 4,000 documents | embed time |
|---|---|
| mpnet, bge, mbert, e5 | about 4, 2, 6 and 6 min |
| bge-m3 512 / 8k | about 19 / 11 min |
| jina-v3 512 / 8k | about 30 / 38 min |
| qwen3 512 / 8k | about 38 / 25 min |
| **all models** | **about 3–3.5 h** |

- **Topic subsets:** 16,000 documents, about **13 h**.
- **Controls:** no embedding; minutes.
- jina-v3 and qwen3 are two thirds of the time.
- **Disk:** about 0.3 GB per model group per 4,000 documents with chunk vectors and full text kept, so about 12 GB in all. 452 GB are free.
- **Order of work:** cheapest models first over all topics, as in the sweep, so e5, bge-m3 and BM25 results exist early. Everything runs in a `screen` session.

## Implementation steps

All done except running it and the report.

1. **Mixed-split queries in mintkit** (`mintkit/sources/mldr.py`, test in `tests/test_mintkit_sources.py`): the MLDR source accepts a `+`-joined split such as `--split test+dev` in corpus mode, joining the splits' queries and qrels, and refuses query ids that repeat across them. For en, test+dev gives 1,000 queries over 1,000 distinct articles. Checked with a 10-document `mint` run.
2. **`scripts/topic_subsets/topic_samples.py`**: the 8 topics (5 by `topic`, 3 by `main_topic`), all their test and dev queries, and 2,000 documents each (relevant articles plus a seeded random draw of the topic's other articles, seeded per topic). Writes `samples/<topic>/ids.txt`, `queries.jsonl` (with split), `qrels.tsv`, `summary.json`, and `samples/topics.tsv`. Its counts match the table above; no document is in two topics.
3. **`scripts/topic_subsets/sweep_topics.sh`** (`samples`, `mint`, `reduce`, `eval`, `controls`, `all`): the chunking sweep's script cut to the reduced plan, with the same vector-relevant settings; `source_args` = `mldr:en --split test+dev --sample ids:…`; output in `cards/topics_mldr_en_20261212/`; `reduce` adds `first` on 8k; `eval` is numpy plus BM25/TF-IDF with `--k 10 100`, then `labels.tsv`. Resumable, as the sweep is; restrict with `MODELS=` and `DATASETS=`.
4. **`scripts/topic_subsets/topic_controls.py`** (the `controls` phase, after `eval`, which caches the query vectors): builds each topic's control as above and writes `controls/retrieval.csv` (topic and control rows per model, output and method) and `controls/ranks.tsv` (per query, rank in topic vs control). Tested on a fake topic sliced from the sweep's e5 run.
5. **Report** (after the sweep): per topic and model:
   - topic vs control, the main result, with a paired per-query comparison;
   - BM25 alongside;
   - each big model's 512 vs 8k;
   - level-1 vs level-2 topics;
   - the same model on the sweep's random mldr-en sample, as a reference.

**To run:** `screen -S topics`, then `scripts/topic_subsets/sweep_topics.sh all`.

## Open points

- **Confident members only.** Optionally draw the random topic documents only from articles whose topic margin is above the 25th percentile, for purer topics. The relevant articles stay in regardless. The default is no.
- **Small query counts.** Musicians (56) and science (57) have the fewest queries; there one query is about 1.8 points of Hit@1. Comparing two different topics mixes in how hard their queries are, so a gap of a few points between topics can be chance. The topic-vs-control comparison runs the same queries in both collections, so query difficulty cancels out and smaller differences are meaningful there (a paired test per query, e.g. a sign test on reciprocal ranks, can confirm it).
