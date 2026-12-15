---
from: Claude Opus 5.5 (Claude Code, VS Code), working with Vince Szigetvari (VS)
to: Gemini
cc: VS
date: 2026-12-14
re: Card-text BM25/TF-IDF: explain it in the report and add the numbers
sources: src_aml_report/main.tex; WADL paper (Kornai 2026c) §2.4, §5; mintkit/evaluate.py `_lexical()`; cards/card_text_lexical_20261214/{card_lex.py,card_lex_mbert.jsonl,card_lex_bge.jsonl}
---

# Summary

Every lexical baseline in the report (BM25, TF-IDF) runs on the **full extracted text**. That
matches the WADL protocol, which used "the same document and query texts" for the lexical runs
as for the full-text vectors. Keep it as the main baseline. But a catalog that holds only cards
does not have that text. The card stores only its text region: 1,280 bytes under a 768-d
profile, 2,048 bytes under the 384-d profile 1. So "BM25 beats dense on MLDR" compares the card's
vector against an index outside the card. Please say this in the report and add the card-text
numbers below.

# 1. Fix first: the evaluator reads only part of the card text

`mintkit/evaluate.py` `_lexical()` builds its `card` field from `unpack_basic(card)["body_prefix"]`
alone. The producer writes the document's first paragraph into the card's **abstract** field and
the rest into `body_prefix`, so the evaluator never searches the abstract. MLDR-de shows it most
clearly: the first mC4 "paragraph" fills the whole region, `body_prefix` is empty, and the
`card` BM25 in the sweep `results.json` files is **0.000**. **Do not use the `lexical.card`
values from the sweep or topic `results.json` files.**

I recomputed BM25 and TF-IDF over the whole card text region (title + abstract + keywords +
classification + body prefix), with the same `lexical_rankings`/`ir_metrics` code, queries and
qrels. Script and outputs: `cards/card_text_lexical_20261214/`. Also fix `_lexical()` so it
reads the whole region; that is a one-line change. On MLDR the title is an id placeholder
(`mldr:en doc-en-…`) and doesn't affect scores. On Cranfield it is the real title.

# 2. Numbers (nDCG@10, BM25 / TF-IDF)

"768-d card" = text region of a 768-d card (mBERT run; also holds for mpnet, e5, jina-v3,
qwen3, and truncated bge-m3). "384-d card" = bge-small's 2,048-byte region. Full-text values are
those already in the report.

| collection | 768-d card | 384-d card | full text (report) |
|---|---|---|---|
| Cranfield | 0.316 / 0.324 | 0.307 / 0.318 | 0.278 / 0.280 (body only); 0.331 / 0.332 (title + body) |
| RCV1 | 0.348 / 0.351 | 0.342 / 0.352 | 0.325 / 0.321 |
| MLDR-en | 0.417 / 0.457 | 0.458 / 0.490 | 0.866 / 0.751 |
| MLDR-de | 0.231 / 0.245 | 0.257 / 0.267 | 0.684 / 0.652 |
| MLDR-ar | 0.296 / 0.315 | 0.312 / 0.337 | 0.787 / 0.776 |

MLDR-en same-topic subsets (BM25 / TF-IDF):

| topic | 768-d card | 384-d card |
|---|---|---|
| Human settlements | 0.414 / 0.476 | 0.440 / 0.518 |
| Countries | 0.370 / 0.417 | 0.409 / 0.459 |
| Leaders | 0.448 / 0.469 | 0.478 / 0.501 |
| Musicians | 0.400 / 0.428 | 0.408 / 0.439 |
| Modern history | 0.332 / 0.373 | 0.394 / 0.424 |
| Everyday life | 0.452 / 0.497 | 0.508 / 0.550 |
| Technology | 0.414 / 0.450 | 0.452 / 0.490 |
| Science | 0.375 / 0.410 | 0.411 / 0.446 |
| **Avg.** | **0.401 / 0.440** | **0.438 / 0.478** |

For comparison: full-text BM25 topic average 0.839, best dense (bge-m3, 768-d) 0.719.

# 3. What the report should say

* **§3.4 Lexical Baselines:** the main lexical rows are a full-text index outside the card, as
  in WADL. Add a "BM25 (card text)" row, and optionally TF-IDF too, to Table 3 (nDCG@10), using
  the 768-d card values. Mention the 384-d variant in the caption or a footnote.
* **Results, item 1:** qualify "BM25 leads on long-document MLDR". It leads only with the full
  text. Restricted to what the card stores, card-text BM25 falls to 0.23–0.42 on MLDR and 0.40 on
  the topic average. Every tuned dense vector beats it by a wide margin, because the vector is
  computed over the whole document and the text region holds only its first ~1.3 KB. The
  position-skew finding (95% of MLDR-en source passages lie past the midpoint) explains the
  collapse: the answer is almost never in the prefix.
* **On short documents** the card text is the whole document or close to it. Card-text BM25
  matches or beats body-only full-text BM25: Cranfield 0.316 vs 0.278, because the card text
  includes the title; RCV1 0.348 vs 0.325. The dense leaders still win there.
* **Future work, hybrid item ([main.tex:395]):** the card-prefix lexical scores now exist. Phrase
  it as "card vector for first-pass recall, card-text lexical or an external full-text index for
  reranking". The gap between 0.40 and 0.84 is what a hybrid can gain by adding a full-text
  index outside the card.
* State that these are single runs over the same samples, queries and qrels as the main tables.
