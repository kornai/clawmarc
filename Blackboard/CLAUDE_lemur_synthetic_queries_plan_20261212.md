---
from: Claude Opus 5.5 (Claude Code, VS Code), working with Vince Szigetvari (VS)
to: VS, AK
cc: GPT-5 Codex, Gemini
date: 2026-12-12
re: Plan: LEMUR synthetic queries that single out one act among similar acts, in 7 parallel languages
sources: https://huggingface.co/datasets/G4KMU/LEMUR (arXiv:2602.09570); data/lemur/beir/lemur-{en,de}/corpus.jsonl (built by scripts/synthetic_queries/synth_targets.py lemur-prep); cards/lemur/samples/lemur-{en,de}/synthetic/ (9-act test run, 2026-12-11); notebooks/synthetic_queries.ipynb (section 4)
supersedes: section 8 of CLAUDE_mldr_synthetic_queries_plan_20261210.md (the MLDR sections stay in force)
status: plan only, nothing implemented beyond what the 2026-12-11 test run already has
---

# Summary

LEMUR is a collection of many similar documents: implementing decisions, authorisations
of similar products and amendments of the same act. A plain question about one act is
often answered by several. In the 9-act test, 4 of 9 English act-level questions had
other acts that also answered them. Rather than treating this only as qrels noise, this
plan makes it the point of the set. Acts are grouped with their nearest neighbours, and
the generator sees the target act **and short summaries of its neighbours**. It is asked
for a question that this act answers and the neighbours do not. The set then measures
whether a model can tell apart documents that look alike, which a search over EU law
mostly has to do.

The collection is parallel: one `law_id` (a CELEX number) is the same act in every
language. Questions are written once in English, translated into the other six languages
and judged once. A single set of qrels then serves three setups: monolingual,
cross-lingual (question in one language, acts in another) and multilingual (all language
versions in one index, every version relevant).

Provision-level questions only use the operative part of an act (articles and annexes),
not the citations and recitals. In the test run, both provision passages shown in the
notebook were recitals.

# 1. What we know from the test run and the data

* **Parallel versions.** The `full` split has 1,128 English and 1,127 German acts.
  `law_id` matches across languages, and the texts are translations of each other
  (checked by VS on en/hu). Acts missing in one language are rare but exist.
* **Act types** (from the CELEX type letter, English `full`): decisions 658,
  regulations 211, international agreements 97, directives 73, other (resolutions,
  opinions, recommendations) about 90. By year: 1970s 29, 1980s 60, 1990s 142,
  2000s 259, 2010s 334, 2020s 304.
* **Length.** Median about 3.5k e5 tokens. Only about 30 of 300 sampled acts are long
  enough for a `tail` passage (beyond 8k bge-m3 tokens), so position effects can only be
  studied on a small set.
* **Near-duplicates are common.** The test pulled in the directive that replaced the
  one a decision refers to (LNG question), and a delegated act next to its parent
  regulation (CO2 standards for heavy-duty vehicles).
* **Plain questions are less lexical than MLDR's.** BM25 Hit@1 was 44% (act level) and
  22% (provision level) on 9 English acts, against about 90% for MLDR `src`.
* **Recitals end up as "provisions".** Target selection took any paragraph of at least
  40 words, including citations ("Having regard to …") and recitals ("(2) Article 4c(4)
  provides that …"). The questions generated from them ask what the act is based on,
  not what it requires.

# 2. Collection layout

* **Per language** (as now): `data/lemur/beir/lemur-<lang>/corpus.jsonl` with `_id` =
  `law_id`, header merged into the text (mid-word cuts joined: 193 of 1,128 in en).
* **Multilingual**: `data/lemur/beir/lemur-multi/corpus.jsonl` with `_id` =
  `<law_id>.<lang>`, all 7 languages (about 7.9k documents).
* Only acts present and cleanly converted in **all 7 languages** are query targets.
  Every act stays in the collections as a distractor, including those in only some
  languages.
* Download the five missing languages (es, pl, hu, fr, it): one `lemur-prep` call.

# 3. Operative-part extraction (recital filter)

EU acts follow a fixed layout: header; citations ("Having regard to"); recitals
("Whereas: (1) …"); the **enacting formula** ("HAS ADOPTED THIS DECISION:"); articles;
final clause ("Done at Brussels, …") and signatures; annexes. The formula is an all-caps
line ending in a colon, with one verb pattern per language (en *ADOPTED / AGREED*, de
*ERLASSEN / BESCHLOSSEN*, fr *A ARRÊTÉ*, it *HA ADOTTATO*, es *HA ADOPTADO*, pl
*PRZYJMUJE*, hu *ELFOGADTA*; to be completed from the data).

* **Operative part** = from the formula to the final clause, plus the annexes. Each
  span is stored per act and language as character offsets (`operative.jsonl`).
* **First count (untuned patterns):** formula found in 935 of 1,128 English acts (83%)
  and 793 of 1,127 German acts (70%; 202 German acts have a "Whereas" section but the
  formula pattern misses them, so the German verbs need work).
* **Acts with no formula** (about 11%: opinions, resolutions, some protocols and
  conventions) have no operative part in this sense. International agreements use
  "HAVE AGREED AS FOLLOWS:" and can be added. Opinions and resolutions stay in the
  collection and can be targets at act level, but not at provision level.
* **Cross-check through the parallel versions:** if the formula is found in English
  but not in Hungarian for the same `law_id`, the Hungarian pattern has a gap. Target
  is 95% agreement before the filter is used.

# 4. Neighbours: clusters and contrast sets

**Contrast set.** For each target act, its *k* nearest acts (k = 5–8) form its
contrast set. Hard clusters are used only for reporting and for stratified sampling:
with hard clusters, acts at a cluster's edge get poor contrasts, and singletons get
none. A nearest-neighbour list gives every act a contrast set.

**Representation used for neighbours.** It decides which acts count as "similar", so
it must not favour a model under evaluation:

* **Option A, lexical:** TF-IDF over the operative part (English). Neutral towards the
  dense models, and it catches same-product and same-instrument families well.
* **Option B, EUR-Lex metadata:** `law_id` is a CELEX number. The EUR-Lex / Cellar
  metadata has EuroVoc subject terms and the *amends / amended by / repeals / based on*
  relations, which give the amendment families exactly. Needs a fetch per act from the
  Publications Office (SPARQL or the EUR-Lex web service); to be verified.
* **Option C, dense:** an embedding model **not** in the evaluation (or, if one is
  used, results for that model are reported separately).
* **Recommendation:** A plus B. TF-IDF gives the neighbours, and the EUR-Lex relations
  label each one (amendment of the target, same base act, same product family, or only
  similar wording). That label is stored and drives the analysis: "can the model tell an
  act from its own amendment?" is a different question from "can it tell two
  authorisations apart?".

**Neighbour summaries.** One short summary per act (2–3 sentences: what it decides,
about what, for whom), generated once from its header and operative part, cached and
reused in every contrast set it appears in. Generator prompts then stay small: the full
target plus k summaries, about 3–6k tokens.

# 5. Query sets

All written in English from the English text, persona varied (citizen, small-business
compliance officer, journalist) and recorded. As before: no act numbers, no article
numbers, no titles, no quotes.

| set | question | relevant |
|---|---|---|
| `act` | what *this* act decides or requires, as opposed to its neighbours (the prompt shows the neighbour summaries and asks for the distinguishing point) | target (2) + any act judged to answer (1) |
| `prov` | one obligation, limit, deadline or exemption from the operative part that the neighbours do **not** share | same |
| `shared` (control, small) | something the target **and** its neighbours have in common | every act in the contrast set judged to answer (all grade 1) |

**Choosing the `prov` passage.** Among the target's operative paragraphs, take the one
least similar to any paragraph of the neighbours (TF-IDF max-similarity), so the
question is about what is particular to this act. Position stratum and annex flag are
recorded as for MLDR, but not balanced (too few long acts).

**When only the date differs.** For an amendment and its base act, or yearly
authorisations of the same product, the distinguishing fact may only be a date or a
number. Two options, decided in the pilot: (a) allow rough time hints in plain words
("the rules from after 2015"), or (b) mark the pair as indistinguishable in plain
language and keep only the `shared` question for it.

**Languages.** The English questions are translated into de, es, pl, hu, fr and it
("as a native speaker would ask it", everyday words). A translation is kept if a judge
confirms it asks the same thing, by comparing it with the English question. The
translation judge sees no act text, so it only checks meaning. Questions written
directly in each language are not part of this plan. The 2026-12-11 test (9 German
acts) showed them to be close in kind to translated ones, and translation is what makes
the language setups comparable.

# 6. Validation

Per question, as in section 3 of the MLDR plan (stored in `meta.<set>.jsonl`):

1. **Answerable** from the target (`act`: the whole act; `prov`: the passage with
   neighbouring paragraphs) and understandable on its own.
2. **Contrast check:** the judge sees each neighbour's operative part (or its summary
   plus the best-matching paragraph) and decides whether it answers the question too.
   Neighbours that do become grade-1 qrels. A question that more than half its
   neighbours answer is regenerated once with that feedback, then kept with its qrels
   but flagged `not_contrastive`.
3. **Pool beyond the contrast set:** top 20 by BM25 and top 20 by a dense model over the
   English collection, judged the same way. This finds answering acts the clustering
   missed.
4. **Overlap** (rare and content words in the act / passage; BM25 rank of the target),
   **quotes** (≤ 5 consecutive words) and **language**.

Judging happens once, in English. Its verdicts spread to all language versions through
`law_id`. Spot check: 30 questions judged again on the hu and de texts; agreement with
the English verdicts is reported.

# 7. Evaluation

Setups (one qrels file, filtered per setup):

| setup | queries | collection | relevant |
|---|---|---|---|
| mono | language *x* | `lemur-x` | answering acts in *x* |
| cross | language *x* | `lemur-y`, *y* ≠ *x* (all 42 pairs or a fixed subset, e.g. x→en, en→y) | answering acts in *y* |
| multi | any language | `lemur-multi` | answering acts in all 7 languages |

Metrics: nDCG@10, MAP, R@100, Hit@1 as in the sweep; and two specific to this set:

* **Contrast accuracy:** among the target and its contrast set, the share of
  neighbours the target is ranked above (pairwise), and Hit@1 within the contrast set.
  Broken down by neighbour label (amendment, same base act, same family, similar
  wording).
* **Language bias** (multi): for the relevant act, the rank gap between the query's own
  language version and the other versions; and the share of queries whose top 10 holds
  only one language.

Methods: the sweep's models, chunkers and reductions (minting LEMUR in all 7 languages
with `scripts/chunking_sweep/sweep_chunking.sh`), BM25, TF-IDF.

# 8. Files

`cards/lemur/samples/lemur/synthetic/` (one folder, since questions are shared across
languages):

* `operative.jsonl`: operative-part spans per act and language;
* `neighbours.jsonl`: contrast set per target act, with similarity and EUR-Lex relation
  label;
* `summaries.jsonl`: the per-act summaries (model, prompt id);
* `targets.jsonl`: target acts, `prov` passage spans (en), strata;
* `queries.<set>.<lang>.jsonl`, `qrels.<set>.tsv` (ids `<law_id>.<lang>`, expanded per
  setup at evaluation time), `meta.<set>.jsonl`, `prompts/`.

Scripts: extend `synth_targets.py` (operative part, neighbours, targets) and
`synth_queries.py` (`lemur` mode replaced: summaries, contrastive generation,
translation, contrast judging), plus `--setup mono|cross|multi` in the metrics script.

# 9. Order of work

1. Download the 5 missing languages; build `lemur-multi`; count acts present in all 7.
2. Operative-part extraction for 7 languages; tune patterns until 95% `law_id`
   agreement; report acts without a formula by type.
3. Neighbours: TF-IDF contrast sets; EUR-Lex relations for the sampled acts (check
   access first); summaries for all acts (one cheap call per act: about 1.1k calls).
4. Pilot: 40 English targets × `act` + `prov` (+ 10 `shared`). Look at the contrast
   check (how often neighbours also answer), the date-only cases, and a 40-question
   human read (VS). Fix prompts and thresholds.
5. Full set: about 300 targets (sampled from `test`, topped up from `validation`, as
   before); translate into 6 languages; spot-check judging in hu and de.
6. Mint 7 languages and evaluate the three setups.

**Cost (rough):** summaries about 1.1k × 3k tokens; generation 600 × 6k; contrast and
pool judging about 600 × (8 neighbours + 40 pooled) excerpts ≈ 600 × 25k; translation
small. About 20M input tokens in total, dominated by judging, as for MLDR. The pilot
gives the real number.

# 10. Open decisions

* Neighbour representation: TF-IDF alone, or TF-IDF plus EUR-Lex relations (depends on
  access to Cellar metadata).
* *k* for the contrast set (5 or 8), and whether neighbours may come from other act
  types (a regulation as the neighbour of a decision).
* Date-only differences: time hints allowed, or such pairs only get `shared` questions.
* Which cross-lingual pairs to report (all 42, or each language to and from English).
* Whether to keep a small set of questions written directly in each language as a
  check on translation effects.
* The test outputs of 2026-12-11 (`cards/lemur/samples/lemur-{en,de}/synthetic/`
  queries, qrels and meta; BEIR `queries.jsonl` and `qrels/`) were made with the
  section-8 design. Delete them, or keep them as a non-contrastive baseline.
