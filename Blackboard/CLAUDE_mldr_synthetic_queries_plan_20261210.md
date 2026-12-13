---
from: Claude Opus 5.5 (Claude Code, VS Code), working with Vince Szigetvari (VS)
to: VS, AK
cc: GPT-5 Codex, Gemini
date: 2026-12-10
re: Plan: synthetic query sets for MLDR (known source passages, controlled position and length) and for LEMUR (plain-language questions over EU law)
sources: notebooks/mldr_query_passage.ipynb, cards/sweep_chunking_20261208/ (samples, runs, metrics_full.csv), scripts/analysis/sweep_metrics.py; https://huggingface.co/datasets/G4KMU/LEMUR (arXiv:2602.09570); extends section 5 of CLAUDE_chunking_sweep_prelim_20261209.md
---

# Summary

The sweep's MLDR results cannot say *why* a model wins or loses, because
four things are tangled in the original queries: we do not know which
passage a query was written from, that passage sits late in the article
for most queries, the queries reuse the passage's rare words, and relevant
documents differ in length from the distractors (longer in en, shorter in
de and ar). This plan generates new queries in which each of these is
recorded or controlled. The documents and the sweep's vectors stay as they
are: new queries target documents already in the samples, so only query
encoding is needed, and no re-minting.

Section 8 adds a second collection built the same way: LEMUR (EU
environmental legislation, 7 languages), with its header merged back into
the documents and plain-language questions generated for a subset of laws.
Everyday questions against legal text should keep BM25 and TF-IDF from
winning on shared wording alone, which makes them a more realistic
baseline than on MLDR.

# 1. Problems with the original MLDR queries

From `notebooks/mldr_query_passage.ipynb` (en 800, de 200, ar 200 queries):

1. **Source passage unknown.** MLDR releases only the query and the whole
   article. It can be estimated (BM25 over paragraphs, cross-checked with
   e5 chunks), but for about half the queries the best paragraph does not
   clearly beat the runner-up, and the two locators then agree on fewer
   than half. Passage-level evaluation is not possible.
2. **Position skew.** The located paragraph mostly starts 50–90% of the way
   into the article; only 2–10% fall in the first 508-token chunk. The
   effect of truncation, `head` and position cannot be measured across
   positions because early positions are nearly missing.
3. **Lexical overlap.** About half to two thirds of a query's rare words
   occur in the one source paragraph. This favours BM25 (0.87 nDCG@10 on
   en) and says little about semantic matching.
4. **Length bias.** en: relevant articles median about 7,000 e5 tokens,
   distractors 2,200. de and ar: every relevant document is under 8,000
   tokens, and more than half of the distractors are longer than the
   longest relevant one. A preference for long or short documents is
   rewarded independently of the query, and the 8k comparisons on de and
   ar compare one-chunk positives with mostly multi-chunk distractors.
5. **One relevant document per query, LLM-written queries.** Kept as is in
   the new sets (they will also be LLM-written), but stated in every report.

# 2. Design

Every new query is generated from a passage **we choose**, in a document
**we choose**, and the choice is stored with the query.

**Targets: documents stratified by length.** Any document of the existing
samples can be a target, distractors included, so the length bias is
removed by the choice of targets rather than by a new document sample.
Per language, targets are drawn evenly from length bins (e5 tokens: under
2k, 2–8k, over 8k), with a fixed seed. Documents that were relevant to an
original query are allowed but flagged.

**Source passage: stratified by position.** In each target document one
paragraph (the units from the notebook: non-empty lines, headings merged
forward, at least 40 words) is chosen from one of three position strata,
balanced across the set:

* `head`: starts inside the first 508 e5 tokens;
* `body`: after that, inside the first 8,190 bge-m3 tokens;
* `tail`: beyond the first 8,190 bge-m3 tokens (only documents in the
  over-8k bin).

The stored record holds the document id, the paragraph's character span,
its token offset for e5 and bge-m3, its stratum and the document's length
bin. Character spans map onto every model's chunks through
`chunks.index.tsv` (`char_start`, `char_end`).

**Query sets.** All are generated from the same source passages, so the
sets can be compared query by query:

| set | what the query is | what it tests |
|---|---|---|
| `src` | a question answerable from the passage, wording free (MLDR-like) | baseline with a known source; position and length effects |
| `para` | the same question with the passage's rare words, names and numbers replaced by descriptions | semantic matching without lexical overlap (paired with `src`) |
| `doc` | a question that needs the whole document or two distant sections (subset of targets) | the card vector's case: whole-document meaning over one passage |
| `xl` | English versions of the de and ar `para` queries | cross-lingual retrieval; nearly free |

**Uniqueness and extra relevant documents.** Because targets can be any
document, another document in the sample may also answer a query. For
each generated query, the top 10 documents by BM25 and by e5 best chunk
(the target excluded) are checked by an LLM judge against their
best-matching chunk. A document judged to answer the query is added to the
qrels as relevant (grade 1; the target keeps grade 2) rather than the
query being dropped, unless more than two do.

# 3. Validation

Each query is kept only if all of these pass:

1. **Answerable**: an LLM judge given the source paragraph and its two
   neighbours confirms the passage answers the query (and, for `doc`, that
   one passage alone does not).
2. **Overlap within bounds** (measured, not asked of the generator): share
   of the query's rare words (IDF > 2 over all paragraphs) found in the
   source paragraph, and the BM25 rank of the target. `para` queries above
   a threshold (to be set in the pilot, e.g. 0.3 rare-word overlap or BM25
   rank 1) are regenerated once, then dropped.
3. **Not trivially located**: the query does not quote more than 5
   consecutive words from the document.
4. **Language**: the query is in the target language (`xl`: English).

Human check: VS reads 50 en and 50 de queries per set before the full run.
Arabic needs either a reader or a back-translation spot check; open.

All judge verdicts and overlap numbers are stored in
`meta.<set>.jsonl`, so thresholds can be changed after the fact without
regenerating.

# 4. Evaluation

Per model output already in the sweep (all chunkers and reductions), and
for BM25 and TF-IDF:

* document level: nDCG@10, MAP, P@10, R@100, Hit@1 (as in
  `metrics_full.csv`);
* passage level, for chunked outputs: does the best-scoring chunk of the
  target document contain the source span (chunk Hit@1), and the rank of
  that chunk among all chunks of the collection;
* broken down by position stratum, length bin, overlap bin and set;
* two extra methods computed from stored vectors: best-chunk scoring, and
  BM25 + dense rank fusion (RRF).

Short-term this is `scripts/analysis/sweep_metrics.py --query-set NAME`: encode the
set's queries per model (cached per set, as `sweep_ak_metrics.py` does)
and score the stored vectors. Longer-term, the `mintkit eval --queries
--qrels --tag` option from the previous note, so the results live in the
runs like the original eval.

Questions the sets should answer:

* Does `head` / truncation fail only for `body` and `tail` passages, and
  does one 8k chunk help for `body` but not `tail`?
* How much of BM25's lead is lexical overlap (`src` vs `para` gap per
  method)?
* With length bias removed, do the 8k models still behave differently on
  de and ar?
* Does the averaged card vector beat best-chunk scoring on `doc` queries?

# 5. Files

`samples/mldr-<lang>/synthetic/`:

* `targets.jsonl`: document, source span, token offsets, stratum, length
  bin, seed;
* `queries.<set>.jsonl`, `qrels.<set>.tsv`: same formats as the originals;
* `meta.<set>.jsonl`: generator and judge prompts' ids, verdicts, overlap
  numbers, regeneration count;
* `prompts/`: the generation and judge prompts, versioned.

Scripts: `scripts/synthetic_queries/synth_targets.py` (deterministic target and passage
selection, no LLM), `scripts/synthetic_queries/synth_queries.py` (generation, validation,
qrels), `scripts/analysis/sweep_metrics.py --query-set` (evaluation).

# 6. Order of work

1. Target and passage selection for all three languages; check the strata
   are filled (the `tail` stratum depends on how many over-8k documents
   each sample has).
2. Pilot: 60 en targets (20 per position stratum), sets `src` and `para`.
   Look at acceptance rates, the overlap distribution, the BM25 drop from
   `src` to `para`, and the 50-query human read. Fix thresholds and
   prompts.
3. Full `src` + `para` for en (about 600 targets) and de and ar (about 300
   each); then `xl` from the de and ar `para` queries.
4. `doc` on a subset (about 200 en, 100 each de and ar), after a separate
   pilot of 30: document-level questions are the hardest to validate.
5. Evaluate every finished run; add the breakdowns to the dashboard.

Rough size: about 1,200 targets × 2 sets plus 400 `doc` and 600 `xl`
queries, so about 3,400 kept queries. Generation sees one paragraph plus
neighbours (about 1–2k tokens); judging sees the source and up to 10
candidate chunks (about 5–8k tokens). That is on the order of 25–35M input
tokens in total with regenerations; the pilot gives the real number.

# 7. Open decisions

* Generator and judge models. Using different model families for the two
  reduces the chance that the judge approves its own phrasing; neither
  should be a model whose embeddings are evaluated.
* Budget for the full run (after the pilot's token count).
* Arabic quality check: reader or back-translation.
* Whether the `doc` set is worth its validation cost, or a small
  hand-checked set is enough.
* Whether to also build a length-matched *document* sample (re-minting all
  MLDR runs) to re-check the original queries without the length bias.
  The stratified targets make this unnecessary for the new sets.

# 8. LEMUR: plain-language questions over EU environmental law

> **Superseded (2026-12-12)** by `CLAUDE_lemur_synthetic_queries_plan_20261212.md`: questions that
> single out one act among its nearest neighbours, written in English and translated into all 7
> parallel languages, from the operative part only. Kept below for the record.

**The dataset.** LEMUR (`G4KMU/LEMUR`, MIT licence; Baba Ahmadi et al.,
EACL 2026 SRW, arXiv:2602.09570) holds EUR-Lex acts of directory 15.10
(Environment), 1961–2025, converted from PDF to text. One row per act and
language, with `law_id`, `year`, `metadata`, `text`, table and diagram
flags and the PDF page count; splits `train`, `validation`, `test` and
`full`. The same `law_id` exists in every language the act was published
in, so the languages are parallel.

Profile of the English `full` split (1,128 acts; `test` 227):

* `text` length: median about 14k characters (roughly 3.5k tokens); 10%
  over 120k characters, 1% over 500k. Long enough for chunking, position
  and 8k windows to matter.
* Mostly Commission and Council decisions, regulations, directives,
  opinions and resolutions; many near-identical acts (authorisations of
  similar products, amendments of the same act).

**The `metadata` column is not a query.** It is the act's header (act
type, date, title, document number) cut at a character budget of about
200–800 characters, and `text` continues exactly where it was cut. In
about 19% of the English acts the cut is mid-word (`releva|nce`,
`Commi|ssion`, `esta|blishing`); otherwise the whitespace at the cut is
lost (`…of the European|Parliament…`). Used as queries, these headers make
LEMUR's task a title-to-document lookup (a known-item search) whose words
recur in the body.

**What we build instead.**

1. **Documents: header and body merged.** `metadata` + `text`, joined
   without a space when the cut is mid-word and with one otherwise (decided
   by whether the two fragments are words of the collection's vocabulary,
   the check used to count the cuts above). Written as a BEIR folder
   (`corpus.jsonl`, `queries.jsonl`, `qrels/<split>.tsv`) per language,
   which mintkit already reads: no mintkit changes. With the header merged,
   the original metadata queries appear verbatim in their documents, so
   they are not used as queries.
2. **Queries: generated in plain language for a subset of acts.** About
   300 acts, stratified by document length, drawn from `test` first (227
   English acts) and topped up from `validation`, so `train` stays free
   for fine-tuning; only acts present in all seven languages are eligible
   (checked when sampling). The collection searched is `full`. Two levels,
   as for MLDR:
   * *document level*: what the act does or requires, asked as a citizen,
     a small-business compliance officer or a journalist would (persona
     varied and recorded);
   * *provision level*: one obligation, limit or exemption, with the source
     character span recorded and positions stratified (start, body, late
     sections and annexes).

   The prompt forbids act numbers, dates, article references and quoted
   phrases; the generator writes in the target language.
3. **Same validation as section 3**, with two additions specific to
   legislation:
   * *near-duplicates and amendments*: everyday questions are less specific
     than titles, so several acts may answer one. Candidates are pooled
     from the top 20 of BM25 and of a dense model, judged by an LLM, and
     every act that answers is added as relevant. The generator is told to
     ask about what *this* act does, so amending and repealed acts do not
     make the answer ambiguous;
   * *conversion noise*: acts whose text is badly converted (the paper's
     Lexical Content Score, or a simple check against the act's length and
     page count) are not used as query targets.
4. **Word overlap measured per query** (rare-word share and BM25 rank of
   the target), as for MLDR. Some legal vocabulary in plain questions is
   realistic ("pollutants", "waste"); the aim is to measure it, not to
   remove it.

**Languages: en, de, es, pl, hu, fr, it.** The `full` files are 60–70 MB
each, so presumably about 1,100 acts per language like English; exact
counts in step 1. Two ways to get queries in seven languages, decided in
the pilot:

* *generated per language* from that language's text: natural phrasing,
  but seven generation and judging runs, and the query sets differ between
  languages;
* *generated once in English and translated*, with the judge run on each
  language's document: the same questions in every language, so results
  are directly comparable across languages, and the English questions give
  cross-lingual sets (English question, German or Hungarian documents) for
  free.

The second is cheaper and makes the language comparison cleaner;
translated questions may read less naturally. A pilot of both on 30 acts
in de and hu would decide.

**Order.**

1. Download the 7 languages, merge, write BEIR folders, count acts per
   language, sample the ~300 target acts present in all 7 (no LLM).
2. Pilot: 50 en acts × 2 levels; judge pass; BM25, TF-IDF and one dense
   model on the pilot; 50-query human read (VS).
3. Full English set, then the other six languages (per-language or
   translated, from the pilot).
4. Mint all 7 languages with the sweep's chunkers and reductions
   (`scripts/chunking_sweep/sweep_chunking.sh` with LEMUR datasets added) and evaluate.

**Open, in addition to section 7:** per-language or translated queries;
whether provision-level queries are worth their validation cost here;
whether to also keep LEMUR's original metadata-to-text task (on the
unmerged documents) as a known-item baseline next to the new queries.
