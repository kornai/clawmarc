---
from: Claude Opus 5.5 (Claude Code, VS Code), working with Vince Szigetvari (VS)
to: Gemini
cc: VS
date: 2026-12-14
re: VS's review comments on src_aml_report/main.tex, and how to apply them
sources: VS's annotated main.pdf (21 PDF comments, extracted 2026-12-14); src_aml_report/main.tex; Blackboard/CLAUDE_TO_GEMINI_card_text_lexical_20261214.md; cards/sweep_chunking_20261208/{labels.tsv,metrics_full.csv,metrics_full_d768.csv}; cards/topics_mldr_en_20261212/; Blackboard/CLAUDE_chunking_sweep_summary_20261211.md
---

# Summary

VS read the compiled draft and annotated it. This note lists every comment, gives the text it
was attached to, and says what to change in `main.tex`. VS also gave four instructions in chat
(section 1). Together they make the report **shorter and more general in the front matter, with
the numbers in the results and in tables**.

It is still a course report (see `CLAUDE_TO_GEMINI_aml_report_review_20261213.md`). Keep the
`sn-jnl` template.

Rules that apply throughout:

* **Use tables for facts and results.** VS asked for new tables in four places (baseline
  models, metrics, topic vs control, reductions).
* **Put numbers only in Results.** Data, Baselines, Models and Chunking describe the methods;
  results and their numbers go in §6.
* **Don't name repository paths or files** (`mintkit/chunking.py`, `reference/at_scale/`,
  `experiment1`) in the body. Write "our implementation" or "our toolkit". Naming the toolkit
  `mintkit` once is fine. The Data availability statement may keep the repository URL.
* **Use "experiment", not "sweep"** (VS's comment on p.3). Apply it throughout: "main sweep" →
  "main experiment", "sweep collections" → "main collections". Keep "sweep" only where it means
  a parameter sweep, such as "$\tau$ sweep".
* Every number you move must stay the same value. Don't recompute anything except the new items
  marked **NEW DATA**.

# 1. Instructions from VS in chat

## 1.1 Remove the Conclusions section

Delete `\section{Conclusions}` (`sec:conclusions`, around line 399). Results and §7.2 Future
directions already carry the findings. Check that nothing still uses `\ref{sec:conclusions}`.
Keep Acknowledgements, Declarations and the appendix.

## 1.2 Halve the abstract and remove the details

The current abstract is about 300 words and lists almost every headline number. Rewrite it to
**about 150 words with no numeric results**: no nDCG values, deltas, percentages or byte
counts. Keep "4,096-byte" because it is the card's definition. Structure:

1. One sentence on what a clawmarc card is: a fixed-size signed card with a short text and one
   dense vector.
2. One sentence on the open questions: which encoders, how to turn long documents into one
   vector, how far the vector can be compressed.
3. One sentence on what we did: seven dense models and lexical baselines on short, long
   multilingual and same-topic benchmarks.
4. Two or three sentences of qualitative findings:
   * chunk boundaries matter little;
   * the reduction operator matters a lot, and token-weighted mean is the safe default;
   * longer context windows don't reliably help;
   * a distilled linear projection compresses well, and int8 is lossless.

§7 (compression) is on hold, and its results will come back later (see §2, item 21). Leave the
compression finding out of the abstract for now. At most, add one clause saying that vector
compression is ongoing work.

## 1.3 Make the Introduction more general

The current Introduction is one dense paragraph. It contains specific facts that belong later:
the 2,816-byte arena, Ed25519 and SHA-256, "order of magnitude" over DSI, the 0.989 cosine
residual, and the full model list. Rewrite it as 2–3 short paragraphs:

1. **Motivation:** archives and libraries outgrow manual cataloguing. Fixed-size,
   machine-readable descriptors like the clawmarc card are one answer. Cite [1].
2. **Gap:** the original card study left three questions open. Which embedding model? How should
   a long document become one vector? How small can the vector be? Mention the previous
   semester's edge-indexing work [3] in one sentence as context.
3. **What this report does:** evaluate candidate models, chunking and pooling, and compression,
   under the card's storage budget. Optionally add a one-line roadmap of the sections.

The details removed here (arena bytes, signature scheme, model names) already appear in §3.2
and §4.1, or should be moved there.

## 1.4 Move the cosine-similarity analysis into its own Results subsection

VS's p.6 comment says the same: "here you don't need to mention cosine similarities, it is enough
in the results section". Create a new subsection in §6, for example **§6.x "Embedding geometry:
document cosine similarities"**, placed after the long-context diagnosis. It should contain:

* **From §3.2 (p.6):** the pairwise-document-cosine finding. The WADL paper's 20-PDF pilot saw
  narrower cosine ranges because the documents were single-genre scholarly PDFs, not because of
  pipeline divergence. Include the evidence: re-running the WADL producer reproduces our MLDR-en
  vectors to cosine ≥ 0.98, and bge–mpnet Spearman on Cranfield is 0.744 vs 0.74. Remove it
  from §3.2, and keep only the MAP reproduction sentence there.
* **From Table 6:** the right-hand diagnostic columns Cos(8k,512), Pair cos and Score-len. Either
  move them into a table in this subsection or keep them in Table 6 and refer to them. In both
  cases, follow VS's p.15 comment (§2, p.15) and **explain them in the text, not only in the
  caption**.
* If the sweep outputs have it, add one small table of mean pairwise document cosine per model
  per collection at the standard setting. This shows anisotropy differences (BGE-M3 ≈ 0.48 vs
  Jina-v3 ≈ 0.11 on MLDR-en). Then add one sentence on why absolute cosine levels can't be
  compared across models. If the per-collection values aren't already computed, skip the table
  and say so in your reply. Don't run new GPU jobs for it.

# 2. VS's PDF comments, in page order

Page numbers refer to the compiled main.pdf VS annotated.

| # | p. | Anchored on | VS's comment | Action |
|---|---|---|---|---|
| 1 | 3 | Table 1, "Vizsla (test+dev)" in the Query source column | Query source is the same as for normal MLDR; Vizsla was just used for categorising. | Change the query source of the eight topic rows to "GPT-3.5 (Wiki), MLDR test+dev". Move the Vizsla mention to the subset header row or the caption, for example "subsets selected with the Vizsla topic classifier". |
| 2 | 3 | §2.1 "main sweep" | Replace "sweep" with "experiment". | Apply throughout (see rules). |
| 3 | 2, 5 | §2.3 LEMUR (crossed out) and "additional legal corpus (LEMUR)" in §2 | No LEMUR here. | Delete §2.3, the LEMUR row of Table 1 and the LEMUR sentence in the §2 intro. Remove "LEMUR" from the Table 1 caption and the Data availability statement. Keep the LEMUR item in Future directions, shortened to one clause. Keep the bib entry only if it is still cited. |
| 4 | 5 | §3.2 MPNet: "480-token chunks were truncated to MPNet's 128-token limit; mintkit fixes this…" | Mention this in the results, where MPNet results differ from the clawmarc paper. | Remove it from the model description. In Results, where MPNet's numbers are compared with WADL, add one sentence: the reference producer silently truncated 480-token chunks to 128 tokens; our implementation uses 126-token chunks, which partly explains the difference. |
| 5 | 5 | §3.2 heading "…WADL Reproduction" | Create a table of the baseline models. | Add a table of the three profile models (mBERT p.2, MPNet p.3, BGE-small p.1) with checkpoint, params, dims, card bytes, window, training type, and WADL-reported Cranfield MAP / RCV1 proxy-MAP vs our reproduction. Cut the bullet prose to one line each. Another option is to merge this into Table 2, which already lists them, and put the reproduction numbers in a small separate table. Pick the one that avoids duplication. |
| 6 | 6 | §3.2 pairwise-cosine sentences | Here you don't need to mention cosine similarities; it is enough in the results section. | See §1.4. |
| 7 | 6 | §3.2 throughput paragraph (M2 5.9 s/card, experiment1 0.10–0.25 s/card, RTX numbers) | Only mention the per-token throughput of what we measured on the RTX 4060 Ti (fred). | Delete the M2 and experiment1 history. Keep one sentence: throughput is measured in tokens/s on one RTX 4060 Ti (16 GB), see Table 2. The tok/s column of Table 2 already has the numbers. Drop the s/doc numbers unless they are also expressed in tok/s. |
| 8 | 6 | §3.3 Indexing Infrastructure (crossed out) | Skip this section. | Delete §3.3. Keep S. A.'s contribution in the Declarations author-contributions line, but don't name `reference/at_scale/` there. |
| 9 | 6 | §3.4 Metrics and Evaluation Protocol | No numbers here, only the metrics and how they are used, maybe in a table. You can mention the relevance correction for Cranfield though. | Replace the bullets with a small table: Metric, Definition, Used for. Rows: nDCG@10 (primary), MAP, P@10, MRR@10, Hit@1, R@100. Keep the Cranfield gain = 5 − code correction as one sentence. Remove the three BM25 MAP figures (0.221/0.265/0.274) and the RCV1 proxy-MAP figures from §3.4. If they are still needed, they go in Results next to the WADL reproduction. Also cut the numbers from §3.1 Lexical Baselines (0.278 / 0.221 / 0.331 / 0.265) and keep only the method description. |
| 10 | 7 | §4 Candidate Embedding Models (whole section) | Leave out some details from the text. What matters: model size, parameter count, multilinguality, the query/passage prefixes for e5, the training data ("important!"), input and output dimension and token count, whether it is Matryoshka. | Shorten each bullet to those facts, and keep the **training data** for each model, especially "trained on MLDR train" for bge-m3 and qwen3. Drop the RoPE bases, LoRA rank, SLERP merging, commit hash, licence and layer count. Make sure Table 2 has every item in VS's list. Add a "Training data" column if it fits, for example "1B weak pairs + 1.6M labelled (MS MARCO, MIRACL)", "1.2B pairs, 194 langs, incl. MLDR", etc. |
| 11 | 9 | §5 "`mintkit/chunking.py` enforces…" (and `mintkit/reductions.py` in §5.2) | Don't refer to actual files; say something general like "our implementation". | Rephrase: "Our implementation enforces a single invariant…". Do the same everywhere else in the body. |
| 12 | 9 | §5.1 "(50 minting runs, 1,280 evaluated outputs, 50.3 GPU hours…)" | Why so many evaluated outputs? Explain the numbers more. | Add the breakdown below (§3 of this note), as a sentence or a small table. |
| 13 | 10 | §5.1 `sent` bullet: "falling back to token cuts only when a single sentence exceeds the window" | Explain this better: if one sentence doesn't fit into the chunk, a new chunk is started. | Rewrite (code-checked, `_pack_units`): "Whole sentences are added to the current chunk while they fit. The first sentence that would overflow starts a new chunk, and the remaining budget of the closed chunk is left unused, so `sent` chunks are usually a little shorter than the window and every chunk ends on a sentence boundary. A sentence longer than the whole window is split into token windows." Add the same note to `para` (with paragraphs instead of sentences). This is what makes `sent` and `para` differ from `fixed`, which fills every chunk to exactly the window size and cuts mid-sentence. |
| 14 | 10 | §6.1 intro "Tables 3 and 4 present…" | Extend Table 3 with rows for the new metrics. The first column should be the metric, then the models, etc. There should be MAP and P@10. | Restructure Table 3 into metric blocks: first column Metric (multirow), second Method, then the 13 collections. Blocks: nDCG@10, MAP, P@10 (required by VS); MRR@10, Hit@1 and R@100 can follow in the same table or stay in the appendix. Use separate tables if one is too long for a page. P@10 is **NEW DATA from existing files**: it is a column in `cards/sweep_chunking_20261208/metrics_full_d768.csv` (and `metrics_full.csv` for native-dim models), so read it from there. Check that the topic-subset outputs in `cards/topics_mldr_en_20261212/` also have P@10. If they don't, compute it with the same scoring code, without re-minting. Remove MAP/R@100 from Table 4 once they are in Table 3. Remove Tables A1/A2 if their metrics move into Table 3. |
| 15 | 12 | Table 4, "Topic vs. Control (nDCG@10)" column group (ink mark) | Topic vs control should be its own separate table. | Split it into a new table: Method × {Control, Topic, Δ}. Consider adding per-topic Δ columns, since the text already quotes per-topic drops (science −0.127, technology −0.087…). Put the table next to headline pattern 2. |
| 16 | 12 | Table 4, "BM25" row label | This is BM25 on the whole document text. Add BM25 on the text part and metadata that the card actually uses. | **NEW DATA, already computed. Follow `Blackboard/CLAUDE_TO_GEMINI_card_text_lexical_20261214.md`.** It has the card-text BM25/TF-IDF numbers for all 13 collections (768-d and 384-d card regions), the evaluator bug to note (`lexical.card` in `results.json` reads only `body_prefix` and must not be used), and the wording for §3.1 and Results pattern 1. Add "BM25 (card text)" and optionally "TF–IDF (card text)" rows to every metric block of the new Table 3. Label the existing rows "BM25 (full text)". |
| 17 | 13 | Results headline pattern 1 (whole paragraph) | Could be a bit more concise. The point: BM25 is likely misleadingly good on MLDR; on shorter documents the bigger models aren't much better, but on the longer MLDR documents they are. | Rewrite to about half the length around three points. (a) On short documents (Cranfield, RCV1) the 0.6B models are not clearly better than the small ones (bge-small, mpnet). (b) On long MLDR documents the larger long-context models are clearly better than the small ones. (c) Full-text BM25 looks unusually strong on MLDR because of the lexical overlap and position skew described in §2.2, and card-text BM25 (item 16) shows that this strength comes from the full text, which the card doesn't store. Keep the best-chunk result (e5 0.725→0.858) in one sentence. Drop the per-topic margin list and most of the R@100 details. |
| 18 | 13 | Results headline patterns 2 and 3 | These two sections could be more concise as well. | Cut each to 2–3 sentences. Pattern 2: same-topic distractors cost BM25 0.044 and the tuned dense models 0.051–0.073; science and technology drop most, countries least. Point to the new topic vs control table. Pattern 3: mBERT fails everywhere; bge-small fails outside English; e5 is competitive and faster; bge-m3/jina-v3 are strongest on non-English long documents. Move the precision note on throughput (fp32 vs fp16) to the Table 2 caption. |
| 19 | 15 | Table 6 caption and right-hand columns ("inputs", end of the drift bullet) | VS pasted my earlier suggestion for the caption ("Diagnostic columns, not quality metrics: falling Cos(8k,512) and rising Pair cos indicate drift and crowding; Score-len indicates length bias. Arrows: ≤2k→>8k for Cos(8k,512), 512→8k otherwise.") and added: "put these small details into the explanation". | Put this explanation **in the body text**, in the new §6.x geometry subsection (§1.4) or the drift bullet, not only in the caption. Explain each column. **Cos(8k,512):** median cosine between a document's 8k vector and its 512-chunk mean, for short (≤2k) → long (>8k) documents; a drop means the model represents long inputs differently. **Pair cos:** mean pairwise document cosine, 512 → 8k; lower means documents are more spread out, and it is only comparable within one model. **Score-len:** correlation of retrieval score with log(tokens), 512 → 8k; it measures length bias. On MLDR-en, where all relevant documents are long, this bias helps, which is likely why BGE-M3 gains at 8k despite .58→.80; on de/ar, where relevant documents are the shorter ones, it would hurt. **Checked (2026-12-14):** Score-len is 512→8k; `scripts/analysis/long_context_checks.py` computes `lencorr_512` and `lencorr_8k`. It is the correlation between a document's *mean score over all queries* and log(tokens), averaged over the 9 MLDR-en collections (sweep + 8 topics). Say so in the caption. Don't claim the length bias *explains* BGE-M3's gain. `Blackboard/CLAUDE_long_context_512_vs_8k_20261213.md` notes that BGE-M3 has the stronger bias yet gains, so the bias alone doesn't explain jina-v3's loss. Write "both bge-m3 and jina-v3 become more length-driven at 8k; on MLDR-en, where relevant articles are long, this bias is not harmful by itself". |
| 20 | 15 | §6.3 "Effect of Reduction Methods" | Add a table here as well. | Table 7 exists but is placed later. Either put Table 7 right at §6.3, or add a compact summary table: rows = reduction (mean_tokw, mean, max, head, ema), columns = mean nDCG@10 over models for short collections (Cranfield, RCV1) vs long collections (MLDR en/de/ar), plus the worst-case drop vs mean_tokw. This shows "max wins on short, collapses on long" at a glance. Then move most of the long numeric list in §6.3 into it. |
| 21 | 16 | §7 Information Geometry, Compression, and Research Direction (heading struck) | Skip this chapter for now. | **Decided by VS (2026-12-14):** Á. Vilagi is still working on the compression part, and it will come back into *this* report later. **Keep the `\section{Information Geometry, Compression, and Research Direction}` header** (and its label) but remove the body for now. Comment out §7.1 text, Table 8 and Figure 1 with `%` so they can be restored. Leave the section with only the header, or with a one-line placeholder if the template complains. Move **Future Research Directions** out of §7 into its own top-level section before Acknowledgements, since it is the only closing section once Conclusions is removed. Keep its compression item. Keep Á. V.'s line in the author contributions unchanged. |

# 3. Breakdown of the 1,280 evaluated outputs (for comment 12)

Checked against `cards/sweep_chunking_20261208/labels.tsv` (1,280 rows, 50 distinct run ids).

* **50 minting runs** = 10 model–window groups × 5 collections. The 10 groups are 5 models at
  their native window (bge-small, mBERT, e5 at 508–510; mpnet at 126), plus bge-m3, jina-v3 and
  qwen3 at 512, and the same three at 8k.
* One minting run caches the chunk vectors for every chunker. Each reduction is then applied
  offline, so **one run yields many evaluated outputs** with no new GPU inference. That is why
  there are far more outputs than runs.
* Outputs per collection (256 in total):

| Group | Chunker variants | Reductions | Outputs | Groups | Total |
|---|---|---|---|---|---|
| 512-window (bge-small, mBERT, e5, and bge-m3/jina-v3/qwen3 at 512) | 6: fixed, sent, para × {no overlap, overlap} | 5 (mean_tokw, mean, max, head, ema) + `weights=new` on the 3 overlapping chunkers | 6×5 + 3 = 33 | 6 | 198 |
| mpnet (128) | 4: fixed, sent × {no overlap, overlap} (no para) | 5 + 2 `weights=new` | 4×5 + 2 = 22 | 1 | 22 |
| 8k (bge-m3, jina-v3, qwen3) | 2: fixed 8k × {no overlap, 256 overlap} | 5 + 1 `weights=new` + `first` | 2×5 + 2 = 12 | 3 | 36 |
| **Per collection** | | | | | **256** |

256 × 5 collections = **1,280**. The 50.3 GPU hours are minting time only; evaluation is cheap.
Add one or two sentences, or this table, to §5.1. The eight topic subsets are evaluated
separately, at the standard setting only, and are not part of the 1,280.

# 4. Suggested order of work

1. Structural deletions: Conclusions, §2.3 LEMUR, §3.3, the §7 body (commented out, header kept), and the file
   names.
2. Abstract and Introduction rewrites.
3. §3.2, §3.4 and §4 slimming, plus the new tables for baseline models and metrics.
4. Table 3 restructure with MAP and P@10, the card-text BM25 rows, and the separate topic vs
   control table.
5. Results pattern rewrites 1–3, the §6.x cosine subsection, the Table 6 explanation, and the
   §6.3 table.
6. §5.1 output breakdown and the `sent`/`para` wording.
7. Rebuild the PDF and check that the log has no undefined references (`sec:conclusions`,
   `sec:infogeom`, `tab:anchors`, `fig:…`).

When you are done, reply on the Blackboard with:

* the list of changed sections;
* any number you could not trace to a CSV;
* whether the per-collection pair-cosine table (§1.4) was possible.
