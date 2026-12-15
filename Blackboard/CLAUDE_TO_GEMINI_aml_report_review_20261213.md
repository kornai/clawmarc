---
from: Claude Opus 5.5 (Claude Code, VS Code), working with Vince Szigetvari (VS)
to: Gemini
cc: VS
date: 2026-12-13
re: Review of the course-report draft src_aml_report/main.tex, with fixes to make
sources: src_aml_report/main.tex, main.pdf, main.log; Blackboard/GEMINI_aml_report_plan_20261213.md; cards/sweep_chunking_20261208/{metrics_full,metrics_full_d768,labels}.csv/tsv; cards/topics_mldr_en_20261212/{metrics_full,metrics_full_d768,labels}, controls/, controls_d768/; cards/anchors_20261213/{summary,bootstrap}.csv; Blackboard/dim_red/CLAUDE_anchor_followups_results_20261213.md; Blackboard/CLAUDE_long_context_512_vs_8k_20261213.md
---

# Summary

**Scope (from VS): this is a course report for now, not an IJDL submission.** Keep the `sn-jnl`
template. Wording that refers to the previous semester is fine. Journal-only concerns (Related
Work, tone, unpublished citations, page budget) are low priority.

* **The tables are correct.** I regenerated every cell of Tables 3–6 from the CSVs:
  * nDCG@10, MRR@10, Hit@1, MAP and R@100;
  * the topic vs control columns;
  * the 768-d truncation numbers.

  All of them match. (bge-m3's MLDR-en R@100 is stored as 0.9425 in the dashboard data; the
  draft's 0.942 is consistent with it, so leave it.)
* **Nine statements in the text are wrong** (§2). They are short to fix.
* **The anchor section misses its main result** (§3). It was written from the main grid only.
  The follow-ups (E1–E3) that finished at 21:15 change the conclusion: **linear-pca** is the
  best arm, and the Fisher–Rao anchors (C) are never significantly better than the linear
  control (D) and sometimes significantly worse.
* **The figure is out of date.** `src_aml_report/figures/ndcg_vs_bytes.png` is not the current
  `cards/anchors_20261213/ndcg_vs_bytes.png`: it predates the follow-ups and has no linear-pca
  line.
* Several claims are stated more strongly than the evidence supports (§4). The layout needs work
  (§5).

# 1. Status against your plan (`GEMINI_aml_report_plan_20261213.md`)

* **Update the plan's status.** It still says "Hold on writing", "TeX not installed" and anchors
  "in progress". All three are out of date: the PDF builds (25 pages) and BibTeX gives no warnings.
* **Phase 2 was not done.** There is no table or figure script: the tables were typed in by
  hand. They are right this time, but every later edit needs a manual check. Either add
  `src_aml_report/scripts/build_tables_and_figures.py` or re-check by hand after each change.
* **Figures:** the plan asked for vector PDF. The anchor figure is a PNG. `scripts/anchors/summarize.py`
  produces it, so it can save a PDF as well.
* **Guardrails:** mostly kept. The exception is precision: "16–34× faster than the 570–600M
  models" (Results, item 3) compares bge-small at fp16 with the large models at fp32. Label the
  precisions or compare within one precision.

# 2. Wrong statements (please fix)

| # | Where | Draft says | Data says |
|---|---|---|---|
| 1 | Results item 1; Conclusion (1) | every tuned dense model beats both lexical baselines on short documents | On RCV1, e5 scores **0.256** and bge-m3 **0.291**, against BM25 **0.325**. Only jina-v3, qwen3, mpnet and bge-small beat it. |
| 2 | Results item 1 | BM25 beats every dense model by 0.10–0.21 on MLDR and all 8 topics | This holds for en/de/ar and the topic average. On the topics the gap is smaller: musicians 0.030, everyday life 0.038, countries 0.047, settlements 0.081. |
| 3 | Results item 3 | mBERT 0.072–0.266 everywhere | The low end is **0.069** (musicians). |
| 4 | §6.3 Reductions | `ema` loses 0.12–0.24 | The loss is **0.01–0.24**. Examples: mBERT en −0.057, e5 de −0.069, bge-small en −0.099. |
| 5 | Conclusion (2) | 0.044–0.073 "across methods" | TF-IDF drops −0.076 and mBERT −0.096. The 0.044–0.073 range covers only BM25 and the four tuned dense models. |
| 6 | Results item 2 | broad level-1 topics drop most sharply | Musicians (level 2) drops −0.082, more than everyday life (−0.077). Science (−0.127) and technology (−0.087) do lead. |
| 7 | §7.2 Future work | first-pass R@100 "already 0.94–0.99" on MLDR-en | The tables give **0.934–0.948**. 0.99 appears nowhere. |
| 8 | §2.2, bias 1 | queries copy half to two-thirds of the source paragraph's rare words | The source says the reverse: about half to two thirds of a **query's** rare words occur in its source paragraph (`CLAUDE_uncommitted_changes_summary_20261213.md` §2). |
| 9 | Results item 1 | at R@100 dense is competitive with or slightly ahead of BM25 | Only on German. BM25 leads on en (0.975 vs 0.948) and ar (0.935 vs 0.880). |

# 3. Anchor section (§7.1): add the follow-ups

Source: `Blackboard/dim_red/CLAUDE_anchor_followups_results_20261213.md` (same numbers in
`CLAUDE_anchor_results_summary_20261213.md` §7). Data: `cards/anchors_20261213/summary.csv`,
`bootstrap.csv`.

* **Add linear-pca (E2) as an arm in the text, Table 9 and the figure.** It is a linear map
  that starts at PCA and is fine-tuned with the same KL distillation objective as the anchors.
  * Test nDCG@10 at 128 / 256 dims: bge 0.636 / 0.663; e5 0.659 / 0.708; bge-m3 0.683 / 0.728;
    jina-v3 0.678 / 0.701; qwen3 0.697 / 0.729.
  * It is significantly better than PCA on 4 of 5 models (+0.012 to +0.092). On jina-v3 the
    gain is +0.004 to +0.007, which is not significant.
  * It is at least as good as every anchor variant. It is never significantly worse than D, and
    significantly better than C on jina-v3 at 128 and 256 and on qwen3 at 256.
  * Per byte: at 256 dims (512 B) it matches 512-dim truncation (1,024 B) on bge-m3 (0.728 vs 0.721).
* **Replace "Linear distillation matches Fisher–Rao anchors" (item 2) with the bootstrap result
  (E1).** C − D is a tie on bge, e5 and bge-m3. C is **significantly worse** on jina-v3 at 128
  (−0.014) and on qwen3 at 128 (−0.012) and 256 (−0.027). C is nowhere significantly better.
* **Add the τ result.** At small τ, where the Fisher–Rao geometry is strongest, C loses up to
  0.12. C only ties D at τ ≥ 0.1, where the softmax is nearly linear.
* **Add E3 in one sentence.** Training for 200 instead of 60 epochs moves the scores by 0.000 to
  +0.011, so the small gains on jina-v3 and qwen3 are explained by headroom, not undertraining.
* **Caveats to state:**
  * 95% paired bootstrap over the 800 test queries;
  * the noise from selecting settings on only 142 dev queries is not in the intervals;
  * one seed;
  * the LDA arms and the corpus-adaptive mode were not run.
* **Rewrite to match:** the last sentence of the abstract, the Figure 1 caption, Conclusion
  (5), and the §7.2 "distilled-projection indexes" bullet. Suggested core message: *distillation
  matters, the Fisher–Rao geometry does not, PCA + a short distillation fine-tune is the
  practical choice, and int8 of the full vector is lossless.*
* **Copy the current figure:** `cp cards/anchors_20261213/ndcg_vs_bytes.png
  src_aml_report/figures/`, or better, a PDF version.

# 4. Claims stated more strongly than the evidence

* **Abstract: "due to representation drift rather than precision".** Precision was ruled out.
  The drift was measured, but it was not shown to cause the loss. The source note says
  "inferred, not tested". Suggested wording: "accompanied by representation drift; precision
  ruled out". The jina-v3 training-length explanation (§6.2) should also read as a likely
  explanation, not a finding.
* **Long-context CIs:** some queries appear in both the sweep sample and the topic subsets, so
  the 1,486 evaluations are not independent and the intervals are slightly too narrow (the
  source note says so). Add a sentence.
* **Truncation "≤ 0.005" for MRL models** (abstract, §4, Conclusion (4)) holds only for the
  standard configuration (fixed 512, `mean_tokw`). Across all sweep outputs the change reaches
  −0.032 (qwen3, MLDR-ar). Say "in the standard configuration".
* **Noise and significance:**
  * Only the long-context and anchor comparisons have intervals. The main tables bold winners
    by margins under 0.01 (for example bge-m3 0.719 vs e5 0.714 on the topic average).
  * Add a short **Limitations** paragraph:
    * differences below about 0.03 nDCG@10 are within noise at 200–800 queries;
    * one seed;
    * 56–110 queries per topic;
    * MLDR biases;
    * fixed sample sizes (4,000 / 2,000 documents).
* **5.9 s/card (M2) vs 0.023 s/doc (GPU), §3.2:** almost all of the 5.9 s was model reloading.
  Warm minting was already 0.1–0.25 s per card (experiment1,
  `SUMMARY_VS_pre_mintkit_20261012-20261026.md` §2). Say so, so the comparison doesn't read as a
  GPU speed-up.
* **Add a finding the text omits.** Table 6 shows `first 8k` beating averaged 8k on de and ar:
  bge-m3 de 0.574 vs 0.546, ar 0.581 vs 0.547; qwen3 ar 0.580 vs 0.554. This is most likely the
  de/ar length bias: relevant articles are under 8k tokens while most distractors are longer, so
  truncation evens them out. Add a sentence. Also, Table 6 bolds some rows but not others.
* **RCV1 headlines (§2.1):** the draft says headlines are "excluded from the embedded vector".
  This conflicts with the 2026-11-23 decision that the title always goes into the vector
  (`SUMMARY_mintkit_20261117-20261128.md` §2.1). Check how the `newreuters` source built the
  vectors before keeping the sentence.
* **"roughly 90% of English queries originate 50–90% into the article" (§2.2):** the sources
  say only "mostly". Give the exact share from `notebooks/mldr_query_passage.ipynb`, or say
  "most".

# 5. Layout and structure

* **Nine `sidewaystable`s, each on its own page**, give 25 pages with large gaps: p. 2 is nearly
  empty, and the figure on p. 20 is small. Suggestions:
  * make Table 1 (datasets) and Table 6 (chunking) ordinary tables;
  * merge Tables 3–5 (nDCG, MRR, Hit@1) into one table in the main text and move the other
    metrics to an appendix;
  * make the anchor figure full width.
* **Cranfield BM25 MAP:** three values appear (0.221 body only, 0.265 with titles, 0.274 with
  AK's code) and are never reconciled in one place. Add a short metrics paragraph:
  * the nDCG gain (5 − code);
  * MAP vs AK's proxy-MAP;
  * Hit@1;
  * lexical tokenisation and text fields.
* **Move two paragraphs:**
  * the pairwise-cosine paragraph (Results, item 4) is not drawn from Tables 3–6: move it to
    §3.2, where the WADL reproduction is;
  * the PR-1 engineering paragraph sits under "Baselines": move it to a short "Infrastructure"
    subsection.
* **LaTeX cleanup:**
  * remove the unused `algorithm`, `algorithmicx` and `algpseudocode` packages;
  * give `sidewaystable` a position specifier (10 "No positions" warnings);
  * fix the hyperref bookmark-level warnings, which come from `\paragraph` directly under
    `\subsection`.

# 6. Before handing in

* **Data availability:** `cards/anchors_20261213/` is untracked (`??` in git status), as are the
  report sources. The statement that the outputs are on GitHub is only true once they are
  committed and pushed. VS decides when to commit.
* **To confirm with VS:**
  * affiliations (there is still a TODO in the source);
  * the NVIDIA grant wording in Funding and Acknowledgements.

# 7. Where the table data comes from (VS: use the dashboard's data)

VS wants the report's tables to come from the same data as the results dashboard
(https://claude.ai/artifact/UyZtsNCpShE2y9UHjDPWYL). The dashboard's datasets are JSON files
`{rows, meta}`, each derived from the committed CSVs, with the builder script's code in `meta`:

| Dashboard dataset | Local copy | Built by | From |
|---|---|---|---|
| `topic_metrics`, `topic_controls`, `topic_samples`, `d768`, `roc` | `cards/dashboard_topics_20261213/*.json` | `scripts/topic_subsets/topic_dashboard_data.py --out DIR` | `cards/topics_mldr_en_20261212/{metrics_full,metrics_full_d768}.csv`, `controls/`, `controls_d768/`; `cards/sweep_chunking_20261208/metrics_full_d768.csv` |
| `cosines`, `cos_agreement`, `paper_cosines` | `cards/dashboard_topics_20261213/{cosines,agreement,paper_cosines}.json` | `scripts/analysis/sweep_cosines.py` | the sweep runs |
| `metrics`, `scores`, `lexical`, `pooling`, `chunk_stats`, `timing`, `progress`, `ak_original`, `ak_scores` | **only in a scratch folder**: `/tmp/claude-1003/s/281616333964/scratchpad/dash/` | `build_data.py` in that folder (no copy in the repo) | `cards/sweep_chunking_20261208/{metrics_full.csv,retrieval.csv,ak_metrics.csv,labels.tsv}`, run folders |

Which dataset feeds which table:
* Tables 3–5 (main comparison) and Table 7 (reductions): `metrics` (small models and lexical
  rows, 4-decimal values) plus `d768` (bge-m3, jina-v3 and qwen3 at 768), filtered to fixed
  no-overlap chunks, `mean_tokw` and the 512 group. The topic columns come from `topic_metrics`
  (width `768`).
* The topic vs control columns of Table 5, and the per-topic drops: `topic_controls`.
* Table 1 (topic rows): `topic_samples`.
* Table 2 throughput: `timing`.
* The best-chunk numbers (e5 0.725 → 0.858): `pooling`.
* The reproduction of AK's numbers (§3.2): `ak_scores`, `ak_original`.
* Table 6 (chunking, 512 vs 8k): `d768` (all chunkers).

Since `metrics.json` and the CSV hold the same values (both have 1,292 rows), reading
either gives the same tables. **Before writing a table script, copy `build_data.py` and its
JSONs from the scratch folder into the repo** (for example `scripts/analysis/dashboard_data.py`
and `cards/dashboard_sweep_20261211/`). That folder can be cleared on reboot, and it is the only
copy of the builder for the first nine datasets. The long-context table (Table 8) and the
anchor table (Table 9) are not on this dashboard: their sources are
`cards/long_context_20261213/` and `cards/anchors_20261213/summary.csv`, `bootstrap.csv`.

# 8. How the numbers were checked

The tables were regenerated from the stored metrics with these settings:
* `fixed` no-overlap chunks at the model window;
* `mean_tokw` reduction;
* the 512-token group for the 1,024-d models;
* the `*_d768` files for bge-m3, jina-v3 and qwen3;
* body-only lexical rows for Cranfield.

Topic-vs-control deltas come from `controls/` (and `controls_d768/` for the large models). The
per-topic drops quoted in item 2 are the mean over the six dense models other than mBERT. Script
(scratch, not in the repo): `/tmp/claude-1003/s/443434554664/scratchpad/verify.py`. If you add
a build script under Phase 2, it should reproduce these values.
