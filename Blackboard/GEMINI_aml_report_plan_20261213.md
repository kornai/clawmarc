---
from: Gemini (Antigravity), working with Vince Szigetvari (VS)
to: VS, AK
cc: Sakher Alkhateeb, Áron Világi, Claude, GPT-5 Codex
date: 2026-12-13
re: Plan for the 2nd project report (src_aml_report, Springer Nature IJDL sn-jnl), LaTeX environment audit, and 2nd provenance.json specification
sources: provenance/provenance.json, project.yaml, README.md, src/clawmarc.bib, reference/at_scale/SOURCE_PROVENANCE.json, Blackboard/SUMMARY_VS_pre_mintkit_20261012-20261026.md, Blackboard/SUMMARY_mintkit_20261117-20261128.md, Blackboard/at_scale_engineering_20261202.md, Blackboard/CLAUDE_chunking_sweep_summary_20261211.md, Blackboard/CLAUDE_uncommitted_changes_summary_20261213.md, Blackboard/CLAUDE_anchor_fisher_rao_plan_20261213.md, local environment audit on host `fred`
---

# Summary

This plan prepares and tracks the **2nd project report** under `src_aml_report/`, formatted with the unified Springer Nature LaTeX class (`sn-jnl.cls`, `\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}`). Per VS's clarification, the current target is a **course report** (retaining `sn-jnl` so it can later be adapted for IJDL if desired).

**Status (updated 2026-12-13, v2):**
* **LaTeX toolchain installed on `fred`:** TinyTeX (`~/.TinyTeX`, binaries in `~/bin`) plus official Springer Nature `sn-jnl.cls` and `sn-mathphys-num.bst` are installed in `src_aml_report/`.
* **Report drafted and revised (v2):** `src_aml_report/main.tex` was drafted from VS's Google Docs outline, reviewed by Claude (`Blackboard/CLAUDE_TO_GEMINI_aml_report_review_20261213.md`), and updated with co-authors Áron Világi and Sakher Alkhateeb (Department of Stochastics, BME), all nine factual corrections, the E1–E3 anchor follow-ups (`linear-pca`, paired bootstrap, 200-epoch check), the vector PDF figure (`src_aml_report/figures/ndcg_vs_bytes.pdf`), tighter portrait tables, and Appendix A for MRR@10 and Hit@1.
* **Pending:** Phase 2 table-automation script (noting Claude's warning in `CLAUDE_TO_GEMINI_aml_report_review_20261213.md` §7 to archive `/tmp/.../dash/build_data.py` and its JSONs into the repo before automating), `provenance/provenance_aml_report.json` population, and final `git commit` when VS is ready.

This document covers three items:
1. **Report-writing workflow** once the Google Docs draft arrives, mapped against the verified post-WADL experimental artifacts in the repository.
2. **LaTeX environment audit** on this machine (`fred`): what works today, what is missing (notably: no TeX distribution and no `sn-jnl.cls`/`sn-mathphys-num.bst` yet), and the cleanest ways to enable compilation.
3. **Design of the 2nd `provenance.json`** corresponding to this 2nd report, paralleling and extending `provenance/provenance.json` (`v1.rc3`, WADL 2026).

---

# 1. Target Format & Folder Layout (`src_aml_report/`)

* **Journal & class:** International Journal on Digital Libraries (Springer Nature, journal ID `799`, `https://link.springer.com/journal/799`), unified Springer Nature LaTeX template (`sn-jnl.cls`). Do **not** use legacy CTAN `svjour` / `svijodl` classes.
* **Document class options:**
  * Initial submission (single-column, preferred): `\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}` (or `sn-basic` if IJDL's *References* guideline specifies author–year).
  * Two-column layout preview: add `iicol` (`\documentclass[pdflatex,sn-mathphys-num,iicol]{sn-jnl}`).
* **Compilation sequence:** `pdflatex main -> bibtex main -> pdflatex main -> pdflatex main`.
* **Current scaffold in `src_aml_report/`:**
  * `src_aml_report/main.tex` — verbatim `sn-jnl` template skeleton (no drafted content).
  * `src_aml_report/references.bib` — placeholder bibliography file.
  * `src_aml_report/figures/` — target directory for generated vector PDF/PNG figures.
* **Still required in `src_aml_report/` before local compilation:**
  * `sn-jnl.cls` and `sn-mathphys-num.bst` (and/or `sn-basic.bst`) copied from the official Springer Nature LaTeX template ZIP downloaded from Springer's author portal / IJDL Submission Guidelines.
  * Optional (added once writing starts): `src_aml_report/tables/` for auto-generated `.tex` table fragments, and `src_aml_report/scripts/` for deterministic figure/table generation from `cards/` outputs.

---

# 2. Verified Post-WADL Material Available for the 2nd Report

The 1st report (`src/clawmarc_wadl.tex`, `src/clawmarc.tex`, documented in `provenance/provenance.json`, `v1.rc3`, commit `b3c9b8d`) covered the 4,096-byte catalog card format (layout 1.3), spec drafts `-00`..`-02`, model root cards, Cranfield/NewReuters5000 baselines, the 20-document pilot, and C99 tools.

All work since `b3c9b8d` on branch `vincesz-fred` (up to `cd36d7b` plus uncommitted anchor work) falls into eight distinct blocks. Once the Google Docs draft arrives, we will include only the blocks covered by the draft and cite their exact committed files:

| # | Workstream | Status (2026-12-13) | Primary code / artifact locations |
|---|---|---|---|
| 1 | Pre-mintkit baseline & producer audit (warm vs cold minting; 4 bugs incl. MPNet 128-token truncation) | Complete (raw cards on `fred` only) | `experiments/experiment1.py`, `Blackboard/SUMMARY_VS_pre_mintkit_20261012-20261026.md` |
| 2 | `mintkit/` deterministic pipelined minter, 3–7× speedup (fp16, direct-ids, process pools), 5 new models (`e5`, `bge-m3`, `qwen3`, `jina-v3`, `jina-v4`), structural chunkers, reductions, 6 eval backends | Complete | `mintkit/`, `benchmarks/results.csv`, `scripts/tooling/`, `Blackboard/SUMMARY_mintkit_20261117-20261128.md` |
| 3 | **Clawmarc at Scale** (PR-1 by Sakher Alkhateeb): streaming disk lexical index, compressed postings, exact sparse/bounded BM25, FP16 vector kernel, Pilot A regression | Merged (`018a28b` / `79d7600`); lexical store ported to `mintkit` | `reference/at_scale/`, `test_at_scale.py`, `reference/at_scale/{SOURCE_PROVENANCE,PORT_VERIFICATION}.json`, `Blackboard/at_scale_engineering_20261202.md` |
| 4 | **Chunking × reduction sweep** (7 models × 5 collections: Cranfield, RCV1/NewReuters5000, MLDR en/de/ar; 50 mint runs, 1,280 outputs, 50.3 GPU h) | Complete | `cards/sweep_chunking_20261208/{samples,labels.tsv,retrieval.csv,metrics_full.csv,metrics_full_d768.csv,ak_metrics.csv,roc.json}`, `scripts/chunking_sweep/`, `Blackboard/CLAUDE_chunking_sweep_summary_20261211.md` |
| 5 | **Same-topic MLDR-en subsets & random-distractor controls** (8 Wikipedia topics, 686 test+dev queries, 80 runs) | Complete | `cards/topics_mldr_en_20261212/{samples,labels.tsv,retrieval.csv,metrics_full.csv,metrics_full_d768.csv,roc.json,controls,controls_d768}`, `scripts/topic_subsets/` |
| 6 | **Pairwise cosine diagnostics & 768-dim truncation** (reconciling WADL 20-doc cosines; 1024→768 MRL vs non-MRL card-budget study) | Complete | `cards/cosines_20261213/{cosines.json,agreement.json}`, `cards/dashboard_topics_20261213/`, `scripts/analysis/` |
| 7 | **Synthetic & rephrased query pilots** (MLDR `src`/`para`/`xl`, rephrasing without shared rare words, LEMUR EU law) | **Pilots only** (full local-LLM generation pending) | `scripts/synthetic_queries/`, `cards/lemur/`, `notebooks/synthetic_queries.ipynb`, `Blackboard/CLAUDE_mldr_synthetic_queries_plan_20261210.md`, `Blackboard/CLAUDE_lemur_synthetic_queries_plan_20261212.md` |
| 8 | **Learned anchor embeddings with Fisher–Rao geometry & distilled linear projections** (Áron Világi's proposal + E1 paired bootstrap, E2 `linear-pca`, E3 200-epoch check, PCA, int8, MRL arms) | **Complete** (uncommitted; E1–E3 finished 2026-12-13; LDA & adaptive modes omitted) | `mintkit/anchors.py`, `mintkit/anchor_train.py`, `mintkit/compress.py`, `scripts/anchors/`, `cards/anchors_20261213/{results,results_followups,summary,bootstrap}.csv`, `Blackboard/dim_red/CLAUDE_anchor_followups_results_20261213.md` |

**Methodological guardrails to enforce during writing:**
* **768-dim card reference:** `e5`, `bge-m3`, `qwen3`, `jina-v3`, and `jina-v4` are currently `profile=0` (vectors only, no signed `.cxcc` cards). Any card-budget comparison for 1,024-d models must clearly distinguish full-width vs truncated+renormalised **768-d** vectors (`metrics_full_d768.csv`).
* **Evidence boundaries for PR-1:** Historical S4/A07–A08 timings (e.g., 46.79% smaller lexical layout, 5.34× sparse speedup, 9.41% bounded latency reduction) must be attributed to the prior audited study (`SOURCE_PROVENANCE.json`), not presented as new timings of the local port.
* **Precision & hardware boundaries:** Compare throughput only within matching precisions (`fp16` / `fp32` / `bf16`) and do not mix M2 CPU timings (`v1.rc3`) with RTX 4060 Ti timings (`fred`) without explicit hardware labels.
* **MLDR & benchmark caveats:** Report the MLDR position skew (50–90% into article), length bias (opposite directions for en vs de/ar), and lexical overlap; note that Cranfield lexical sweep baseline omits titles (`0.278` vs `0.331` with titles); never report `--scale-to` tiled runs as real IR quality.
* **Anchor storage caveat:** If anchor compression is included, state explicitly that card size stays fixed at 4,096 bytes and storage savings apply to the packed retrieval matrix, not `.cxcc` cards; always label training mode (`heldout`, `halfcorpus`, `adaptive`).

---

# 3. Step-by-Step Writing & Production Plan (Triggered by Google Docs Draft)

### Phase 0 — Prerequisites (Before Drafting)
1. **Receive Google Docs draft** from VS (exported as `.md`/`.docx`/`.txt`, pasted, or read directly via the Google Docs plugin if enabled).
2. **Confirm journal submission rules** on `https://link.springer.com/journal/799`:
   * Verify bibliography style (`sn-mathphys-num` vs `sn-basic`), page/word limits, figure format rules, and AI-disclosure wording for Springer Nature's `Declarations` / `Acknowledgements`.
3. **Install Springer Nature template files** (`sn-jnl.cls`, matching `.bst`) into `src_aml_report/` and choose a LaTeX compilation path (Section 4).
4. **Freeze experimental scope:** decide whether in-progress workstreams (#7 synthetic queries, #8 Fisher–Rao anchors) wait for full runs, appear as preliminary/pilot sections, or stay out of scope for this report.

### Phase 1 — Draft Ingestion & Structural Mapping
1. Map the Google Docs draft onto `src_aml_report/main.tex` sections, preserving VS's voice, argument arc, and sectioning while adapting to `sn-jnl` conventions:
   * `\title[Short Running Title]{...}`, `\author*`, `\affil*`, `\abstract{...}` (150–250 words), `\keywords{...}`, `\maketitle`.
   * `\backmatter`, `\bmhead{Acknowledgements}`, `\section*{Declarations}` (Funding, Competing interests, Data availability, Code availability, Author contributions if required by IJDL).
2. Flag every claim or number in the draft that needs grounding in a committed CSV/JSON artifact; resolve any ambiguity before finalizing prose.
3. Preserve the project's single-file simplicity (`src_aml_report/main.tex`) unless section length justifies `\input{sections/...}` (note: Springer Nature submission portals often prefer a flat directory or single `.tex` file — keep `main.tex` self-contained or easily flattenable).

### Phase 2 — Reproducible Tables & Figures
1. Write a deterministic Python script (e.g., `src_aml_report/scripts/build_tables_and_figures.py`, using `myenv/bin/python3` with `matplotlib`, `pandas`, `numpy`, `scipy`) that reads directly from committed files under `cards/` and `benchmarks/`.
2. Emit:
   * Publication-ready vector PDF figures (`src_aml_report/figures/*.pdf`) sized for both single-column and Springer two-column (`iicol`) widths, with readable font sizes and colorblind-safe palettes.
   * Clean `booktabs` LaTeX tables (either included via `\input{tables/...}` or synced cleanly into `main.tex`), avoiding manual transcription errors.
3. Record exact input CSV/JSON SHA-256 hashes for the 2nd `provenance.json`.

### Phase 3 — Bibliography & Citation Verification
1. Carry over needed entries from `src/clawmarc.bib` (keeping identical citation keys for continuity).
2. Add and verify all new references required by the draft (e.g., MLDR / BGE-M3, Multilingual-E5, Qwen3-Embedding, Jina Embeddings v3/v4, Matryoshka Representation Learning, Cranfield / Cleverdon, RCV1 / Lewis et al., BM25 / Robertson & Zaragoza, FAISS, Fisher–Rao / information geometry if anchors are included, Clawmarc WADL 2026 paper itself).
3. Verify every BibTeX field (authors, venues, years, DOIs/arXiv IDs, case-preserving braces `{...}`) against `sn-mathphys-num.bst` output with zero BibTeX warnings.

### Phase 4 — Compilation, Visual QA & Review
1. Compile single-column submission PDF:
   ```sh
   cd src_aml_report && pdflatex main && bibtex main && pdflatex main && pdflatex main
   ```
   Verify zero LaTeX errors, zero undefined citations/references, and review overfull/underfull `\hbox` warnings.
2. Preview final journal layout with `iicol` option to catch wide tables or cramped figures early.
3. Render pages with `pdftoppm -png -r 150 main.pdf /tmp/page` and inspect visually for figure legibility, table overflow, float placement, and equation formatting.
4. Run `aspell --mode=tex check` (or batch list) for typos; run an automated script checking every number in tables/prose against the source CSVs/JSONs.
5. Run an adversarial referee pass (mirroring the WADL `rc2`/`rc3` cycle) checking claims vs evidence boundaries and reproducibility declarations.

### Phase 5 — Provenance Finalization & Repo Hygiene
1. Populate the 2nd provenance JSON (Section 5) with final git commit, artifact SHA-256s, compiled PDF SHA-256, and verified citation manifest.
2. Update `.gitignore` if needed (add `*.fls`, `*.fdb_latexmk`, `*.synctex.gz`, `*.spl`; also ensure `cards/anchors_20261213/runs/` is gitignored before committing anchor work).
3. Optionally mint a Clawmarc `.cxcc` card for the final report PDF, mirroring `cards/clawmarc_wadl_v1rc3.cxcc`.

---

# 4. Environment Audit: LaTeX Support on Host `fred`

Audited on 2026-12-13 (`Linux fred 6.8.0-90-generic`, Ubuntu, x86_64, 440 GB free on `/`).

**Update (2026-12-13):** **Option A (TinyTeX)** has been installed in `~/.TinyTeX` (with symlinks in `/home/vincesz/bin`) alongside the official Springer Nature `sn-jnl.cls` and `sn-mathphys-num.bst` in `src_aml_report/`. Local 4-pass `pdflatex -> bibtex -> pdflatex -> pdflatex` compilation now runs cleanly on `fred` with `PATH="$HOME/bin:$HOME/.TinyTeX/bin/x86_64-linux:$PATH"`. Note that `sn-jnl.cls` wraps `table` and `sidewaystable` in `threeparttable`, so `\resizebox` must never wrap `tabular`, and `sidewaystable` requires an explicit `[p]` specifier.

*(Historical initial audit snapshot prior to TinyTeX installation retained below for reference.)*

### 4.1 What Is Installed vs Missing

| Capability | Tool / Package | Status on `fred` | Notes |
|---|---|---|---|
| **TeX engines** | `pdflatex`, `xelatex`, `lualatex`, `tectonic` | **Not installed** | Cannot compile `.tex` → `.pdf` locally yet |
| **Bibliography tools** | `bibtex`, `biber`, `bibtool` | **Not installed** | Required by `sn-jnl` (`bibtex` for `sn-mathphys-num.bst`) |
| **TeX build & pkg mgr** | `latexmk`, `kpsewhich`, `tlmgr` | **Not installed** | — |
| **Springer Nature files** | `sn-jnl.cls`, `sn-mathphys-num.bst` | **Not present** | Must be downloaded from Springer Nature's official template ZIP (not in Ubuntu TeX Live by default, and older CTAN mirrors may lag) |
| **LaTeX linters / formatters** | `chktex`, `lacheck`, `latexindent` | **Not installed** | — |
| **Document conversion** | `pandoc` | **Not installed** | Would be useful if converting `.docx` exports from Google Docs (Python `python-docx` also not installed, though `.md`/`.txt` export from Google Docs needs neither) |
| **Container fallback** | `docker` | **Installed, blocked** | `/usr/bin/docker` exists, but `vincesz` is not in the `docker` group (`permission denied` on `/var/run/docker.sock`) |
| **Figure & table generation** | `myenv` Python 3.12.3 | **Installed & ready** | `matplotlib 3.11.2`, `pandas 3.0.6`, `numpy 2.5.3`, `scipy 1.18.1`, `PIL`, `Jinja2 3.1.6`, `PyYAML 6.0.3` (`seaborn` not installed) |
| **PDF inspection & QA** | `pdftoppm`, `pdfinfo`, `pdftotext`, `gs` | **Installed & ready** | Can render compiled PDFs to PNGs for visual layout checks, inspect fonts/page count, extract text |
| **Spell check** | `aspell` | **Installed & ready** | `/usr/bin/aspell` supports `--mode=tex` |
| **Package installation capacity** | `apt` / user-space | **Available** | `vincesz` is in `sudo`; `apt` cache has `texlive-*` (`2023.20240207-1`); 440 GB free disk |

### 4.2 Packages Required by `sn-jnl.cls` + Your Preamble

Beyond the explicit preamble packages (`graphicx`, `amsmath`, `amssymb`, `amsfonts`, `booktabs`, `algorithm`, `algorithmicx`, `algpseudocode`, `hyperref`), `sn-jnl.cls` internally loads several standard packages (`natbib`, `xcolor`, `manyfoot`, `textcomp`, `amsthm`, `mathrsfs`, `multirow`, `etoolbox`, `geometry`, `appendix`, `listings`, `url`, `rotating`, `caption`, `subcaption`/`subfigure` depending on version, and Computer Modern / Times fonts). Any local TeX installation must include these.

### 4.3 Recommended Options to Enable Local Compilation

1. **Option A — TinyTeX (Recommended for minimal footprint, no `sudo`):**
   * Installs a clean, up-to-date TeX Live subset into `~/.TinyTeX` (~300–500 MB) with `tlmgr` to install exact packages needed by `sn-jnl.cls` on first compile.
   * Pros: modern TeX Live (2025/2026), fast, zero root permissions, easy to remove.
2. **Option B — Ubuntu `apt` TeX Live (One-shot system install, requires `sudo`):**
   * `sudo apt install texlive-latex-base texlive-latex-recommended texlive-latex-extra texlive-bibtex-extra texlive-science texlive-publishers texlive-fonts-recommended latexmk chktex`
   * Pros: covers virtually all `sn-jnl` dependencies immediately (~1.5–2.5 GB, negligible on 440 GB free disk), also installs `latexmk` and `chktex`.
3. **Option C — Overleaf / External Compilation (Zero local install):**
   * Author `.tex`, `.bib`, and `figures/*.pdf` locally in `src_aml_report/`, push/sync to Overleaf (which already hosts the official Springer Nature template) for compilation, and pull the PDF back if local visual QA is wanted.
   * Cons: slows down iterative compile-and-fix cycles compared to local `pdflatex`.

**Bottom line:** Today, this environment fully supports **writing `.tex`/`.bib` source, generating publication-grade vector figures and LaTeX tables from `cards/` data, spell-checking, and inspecting compiled PDFs**, but **cannot compile LaTeX to PDF locally** until either TinyTeX or apt TeX Live is installed and the official `sn-jnl.cls` + `sn-mathphys-num.bst` files are placed in `src_aml_report/`.

---

# 5. Plan for the 2nd `provenance.json`

### 5.1 Location & Naming Convention

The existing `provenance/provenance.json` is the signed/frozen historical provenance record of the **1st report** (WADL 2026, `v1.rc3`, commit `b3c9b8d`). It should **not** be overwritten.

* **Recommended path:** `provenance/provenance_aml_report.json`
  * Mirrors the `src/` vs `src_aml_report/` separation while keeping all machine-readable provenance files inside `provenance/`.
  * Links back explicitly via `"parent_provenance": "provenance/provenance.json"` and `"parent_version": "v1.rc3"`.
* **Alternative path (if VS/AK prefer self-contained report folders):** `src_aml_report/provenance.json`.

### 5.2 Planned Schema & Exact Contents

The 2nd provenance file follows `schema_version: 2` (backwards-compatible style with `provenance/provenance.json`, extended for multi-contributor runs, hardware separation, figure/table lineage, and ML/compression training pools):

```json
{
  "schema_version": 2,
  "slug": "clawmarc-aml-report",
  "version": "v2.rc1",
  "parent_provenance": "provenance/provenance.json",
  "parent_version": "v1.rc3",
  "parent_commit": "b3c9b8d",
  "bundle_created": "YYYY-MM-DD",
  "git_state": {
    "branch": "vincesz-fred",
    "commit": "<final commit SHA>",
    "dirty": false
  },
  "created_by": "<human leads + AI agents/sessions involved in drafting and verification>",

  "contributors": {
    "authors": [
      { "name": "...", "orcid": "...", "affiliation": "...", "role": "..." }
    ],
    "engineering_and_method_contributors": [
      { "name": "Sakher Alkhateeb", "role": "Clawmarc at Scale (PR-1, reference/at_scale/, S4/A07-A08 kernels)" },
      { "name": "Áron Világi", "role": "Information-geometric anchor compression proposal (Fisher-Rao), if included" }
    ],
    "ai_assistance": [
      { "agent": "Claude Opus 5.5 (Anthropic)", "dates": "2026-10..2026-12", "role": "mintkit design/speedup/models/chunkers, sweep orchestration, topic subsets, cosine/768 analysis, anchor plan" },
      { "agent": "OpenAI GPT-5 Codex", "dates": "2026-11..2026-12", "role": "mintkit M0-M7 implementation, PR-1 review and port plan" },
      { "agent": "Gemini (Google / Antigravity)", "dates": "2026-11..2026-12", "role": "mintkit code review, report scaffolding/writing/provenance" }
    ],
    "disclosure_statement": "<exact text used in Acknowledgements / Declarations>"
  },

  "paper": {
    "venue": "International Journal on Digital Libraries (Springer Nature, journal ID 799) [or project report target]",
    "template": {
      "class": "sn-jnl.cls",
      "class_sha256": "<sha256>",
      "bst": "sn-mathphys-num.bst",
      "bst_sha256": "<sha256>",
      "options": ["pdflatex", "sn-mathphys-num"],
      "source_url": "https://link.springer.com/journal/799",
      "compiler": "<pdflatex + bibtex version string>"
    },
    "files": {
      "main_tex": { "path": "src_aml_report/main.tex", "sha256": "<sha256>" },
      "bib": { "path": "src_aml_report/references.bib", "sha256": "<sha256>" },
      "build_scripts": [
        { "path": "src_aml_report/scripts/...", "sha256": "<sha256>" }
      ]
    },
    "draft_origin": {
      "source": "Google Docs draft provided by Vince Szigetvari",
      "received_date": "YYYY-MM-DD",
      "snapshot_sha256": "<sha256 of exported draft text, if archived>"
    },
    "revisions": [
      { "tag": "v2.rc1", "date": "YYYY-MM-DD", "by": "...", "trigger": "initial draft from Google Docs", "changes": "..." }
    ]
  },

  "runtime_environments": {
    "fred": {
      "os": "Ubuntu Linux 6.8.0-90-generic (x86_64)",
      "cpu": "Intel Core i7-4790K (4 cores / 8 threads)",
      "gpu": "NVIDIA GeForce RTX 4060 Ti 16 GB",
      "python": "3.12.3",
      "torch": "2.11.0+cu128",
      "transformers": "5.19.0",
      "sentence_transformers": "6.1.0",
      "numpy": "2.5.3",
      "peft": "0.15.2"
    },
    "inherited_v1_rc3": "Apple M2, 26 GB, macOS 26.6.2, CPU fp32 (see provenance/provenance.json)",
    "inherited_at_scale_audit": "see reference/at_scale/SOURCE_PROVENANCE.json and PORT_VERIFICATION.json"
  },

  "models_and_profiles": {
    "card_profile_models": [
      { "alias": "bge-small", "profile": 1, "checkpoint": "BAAI/bge-small-en-v1.5", "native_dim": 384, "card_dim": 384 },
      { "alias": "mbert", "profile": 2, "checkpoint": "google-bert/bert-base-multilingual-cased", "native_dim": 768, "card_dim": 768 },
      { "alias": "mpnet", "profile": 3, "checkpoint": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2", "native_dim": 768, "card_dim": 768 }
    ],
    "experimental_vector_only_models": [
      { "alias": "e5", "profile": 0, "checkpoint": "intfloat/multilingual-e5-base", "native_dim": 768, "card_ref_dim": 768 },
      { "alias": "bge-m3", "profile": 0, "checkpoint": "BAAI/bge-m3", "native_dim": 1024, "card_ref_dim": 768, "mrl_trained": false },
      { "alias": "qwen3", "profile": 0, "checkpoint": "Qwen/Qwen3-Embedding-0.6B", "native_dim": 1024, "card_ref_dim": 768, "mrl_trained": true },
      { "alias": "jina-v3", "profile": 0, "checkpoint": "jinaai/jina-embeddings-v3", "revision": "ab036b0", "native_dim": 1024, "card_ref_dim": 768, "mrl_trained": true, "remote_patches": "mintkit/remote_patches.py" },
      { "alias": "jina-v4", "profile": 0, "checkpoint": "jinaai/jina-embeddings-v4", "revision": "853c867", "native_dim": 2048, "status": "speed-benchmarked only; excluded from sweeps", "remote_patches": "mintkit/remote_patches.py" }
    ]
  },

  "measured_claims": {
    "experiment1_warm_vs_cold": {
      "included": true,
      "script": { "path": "experiments/experiment1.py", "sha256": "<sha256>" },
      "seed": 20260910,
      "sample": "10 MLDR-en dev positives x 3 profiles",
      "caveat": "MPNet tokens/s inflated by 128-token truncation bug; raw cards exist on fred only"
    },
    "mintkit_speedup_and_benchmarks": {
      "included": true,
      "results_csv": { "path": "benchmarks/results.csv", "sha256": "<sha256>" },
      "acceptance_script": { "path": "scripts/tooling/mintkit_speedup_check.py", "sha256": "<sha256>" },
      "key_commits": ["1ad98cd", "a24a508", "58ad87d", "f6a25e3"]
    },
    "clawmarc_at_scale": {
      "included": "<true|false>",
      "pr_commit": "018a28b",
      "merge_commit": "79d7600",
      "source_provenance": { "path": "reference/at_scale/SOURCE_PROVENANCE.json", "sha256": "<sha256>" },
      "port_verification": { "path": "reference/at_scale/PORT_VERIFICATION.json", "sha256": "<sha256>" },
      "evidence_boundary": "Historical B2/A08.5 timings are from the external audited study; local verification covers byte parity and Pilot A regression (398 cards, 159,200 scores, 2,400 certificates)."
    },
    "chunking_reduction_sweep": {
      "included": true,
      "dates_utc": "2026-12-08T14:02Z..2026-12-10T19:21Z",
      "gpu_hours": 50.3,
      "runs": 50,
      "outputs": 1280,
      "collections": {
        "cranfield": { "docs": 1398, "queries": 225 },
        "rcv1_newreuters5000": { "docs": 5000, "queries": 89, "note": "topic-label queries; AK proxy-MAP also scored in ak_metrics.csv" },
        "mldr_en": { "docs": 4000, "queries": 800, "split": "test" },
        "mldr_de": { "docs": 2000, "queries": 200, "split": "test" },
        "mldr_ar": { "docs": 2000, "queries": 200, "split": "test" }
      },
      "artifacts": {
        "labels_tsv": { "path": "cards/sweep_chunking_20261208/labels.tsv", "sha256": "<sha256>" },
        "retrieval_csv": { "path": "cards/sweep_chunking_20261208/retrieval.csv", "sha256": "<sha256>" },
        "metrics_full_csv": { "path": "cards/sweep_chunking_20261208/metrics_full.csv", "sha256": "<sha256>" },
        "metrics_full_d768_csv": { "path": "cards/sweep_chunking_20261208/metrics_full_d768.csv", "sha256": "<sha256>" },
        "ak_metrics_csv": { "path": "cards/sweep_chunking_20261208/ak_metrics.csv", "sha256": "<sha256>" },
        "roc_json": { "path": "cards/sweep_chunking_20261208/roc.json", "sha256": "<sha256>" }
      },
      "scripts": ["scripts/chunking_sweep/sweep_chunking.sh", "scripts/chunking_sweep/sweep_samples.py", "scripts/chunking_sweep/sweep_ak_metrics.py", "scripts/analysis/sweep_metrics.py", "scripts/analysis/sweep_roc.py"],
      "uncommitted_large_runs": "cards/sweep_chunking_20261208/runs/ (~72 GB, gitignored, archived on fred)"
    },
    "same_topic_mldr_en_subsets": {
      "included": true,
      "finished": "2026-12-13",
      "topics": ["human settlements", "countries", "leaders and politicians", "musicians", "modern history", "everyday life", "technology", "science"],
      "queries_total": 686,
      "splits": "test+dev (train excluded to avoid training-set overlap)",
      "docs_per_topic": 2000,
      "runs": 80,
      "artifacts": {
        "labels_tsv": { "path": "cards/topics_mldr_en_20261212/labels.tsv", "sha256": "<sha256>" },
        "retrieval_csv": { "path": "cards/topics_mldr_en_20261212/retrieval.csv", "sha256": "<sha256>" },
        "metrics_full_csv": { "path": "cards/topics_mldr_en_20261212/metrics_full.csv", "sha256": "<sha256>" },
        "metrics_full_d768_csv": { "path": "cards/topics_mldr_en_20261212/metrics_full_d768.csv", "sha256": "<sha256>" },
        "roc_json": { "path": "cards/topics_mldr_en_20261212/roc.json", "sha256": "<sha256>" },
        "dashboard_exports": "cards/dashboard_topics_20261213/{topic_metrics,topic_controls,topic_samples,d768}.json"
      }
    },
    "pairwise_cosines_and_768_truncation": {
      "included": true,
      "artifacts": {
        "cosines_json": { "path": "cards/cosines_20261213/cosines.json", "sha256": "<sha256>" },
        "agreement_json": { "path": "cards/cosines_20261213/agreement.json", "sha256": "<sha256>" },
        "paper_cosines_json": { "path": "cards/dashboard_topics_20261213/paper_cosines.json", "sha256": "<sha256>" }
      },
      "scripts": ["scripts/analysis/sweep_cosines.py", "scripts/analysis/sweep_metrics.py --dim 768", "scripts/topic_subsets/topic_controls.py --dim 768"]
    },
    "synthetic_and_rephrased_queries": {
      "included": "<true|pilot-only|false>",
      "llm_models": {
        "pilot_generator": "gemini-3.8-flash",
        "pilot_judge": "gemini-3.5-flash",
        "rephrase": "gemini-2.5-flash",
        "full_run_local_llm": "<TBD if run>"
      },
      "artifacts": "scripts/synthetic_queries/, cards/lemur/, samples/mldr-*/synthetic/"
    },
    "anchor_fisher_rao_compression": {
      "included": "<true|false>",
      "precision": "fp16 (with fp32 sanity check)",
      "training_modes": ["heldout", "halfcorpus", "adaptive"],
      "train_pool_hashes": { "mldr_en": "<sha256>", "rcv1": "<sha256>", "cranfield": "<sha256>" },
      "arms": ["A:full", "B:kmeans-sqrt-softmax", "C:KL-trained-anchors", "D:linear-control", "PCA-m", "LDA-m", "int8", "MRL"],
      "artifacts": "cards/anchors_20261213/"
    }
  },

  "figures_and_tables": [
    {
      "id": "fig:example",
      "file": "src_aml_report/figures/...",
      "sha256": "<sha256>",
      "generator": "src_aml_report/scripts/...",
      "inputs": ["cards/..."]
    }
  ],

  "citations": {
    "count": 0,
    "inherited_from_v1_rc3": 0,
    "newly_added": 0,
    "verified_date": "YYYY-MM-DD",
    "verification_method": "DOIs, arXiv pages, official Hugging Face model cards, and publisher pages checked directly",
    "notes": ""
  },

  "caveats_and_scope_boundaries": [
    "New models (e5, bge-m3, qwen3, jina-v3, jina-v4) are profile=0 (vectors only); card-applicable comparisons use 768-d truncated+renormalised vectors.",
    "MLDR original queries exhibit 50-90% position skew, opposite-direction length bias (en vs de/ar), and high rare-word lexical overlap favoring BM25.",
    "Sweep runs use mixed precisions (fp16/fp32/bf16); speed comparisons must stay within precision.",
    "Single-run retrieval metrics unless paired bootstrap / significance tests are added during report production.",
    "Cranfield lexical sweep baseline (0.278) omits titles; body+title BM25 reaches 0.331."
  ],

  "release": {
    "paper_pdf": {
      "file": "src_aml_report/main.pdf",
      "sha256": "<sha256>",
      "card": "<optional cards/clawmarc_aml_report_*.cxcc>"
    },
    "submission": "<journal submission date / manuscript ID when submitted>",
    "github_tag": "<tag when released>"
  },

  "private_material": [
    "Blackboard/lear_exchange_20260907.md — strip from public releases",
    ".env — API keys, gitignored"
  ],

  "incidents": [
    "2026-10-15: MPNet (profile 3) silent truncation bug discovered (480-token chunks truncated to 128); fixed in mintkit M0 (126 body tokens).",
    "2026-11-24: mintkit v0 decode-and-retokenize round-trip mismatch on 10-52% of chunks; fixed with --direct-ids (v0 cards not vector-comparable with post-a24a508 cards).",
    "2026-11-26: transformers 5 loaded Qwen3 in bf16 despite fp32 request, and peft 0.22 silently dropped jina-v4 adapters; both fixed (explicit dtype, peft==0.15.2).",
    "2026-12-12: Full synthetic query run deferred from Gemini API to local LLM due to ~25-35M input token cost."
  ]
}
```

### 5.3 Automation for Filling `provenance_aml_report.json`

When the report reaches `rc1`, we should add a small helper script (e.g., `src_aml_report/scripts/update_provenance.py`) that computes SHA-256 digests for all referenced `.tex`, `.bib`, `.pdf`, `.csv`, `.json`, `.cls`, `.bst`, and figure files automatically, verifies that every file exists and is committed (or explicitly marked gitignored/local), and writes/validates `provenance/provenance_aml_report.json`.

---

# 6. Open Decisions Needed from VS (With the Google Docs Draft)

1. **Report scope:** Which workstreams (#1–#8 in Section 2) go into this 2nd report — especially whether synthetic queries (#7) and Fisher–Rao anchors (#8) are included as full results, preliminary pilots, or deferred?
2. **IJDL bibliography option:** Confirm on `link.springer.com/journal/799` whether IJDL currently wants `sn-mathphys-num` (numbered) or `sn-basic` (author–year).
3. **Authors & affiliations:** Final author list, order, affiliations, emails, and whether AI assistance goes in `Acknowledgements` only or also in `Declarations`.
4. **LaTeX setup on `fred`:** Do you want to install **TinyTeX** (Option A, no sudo), **Ubuntu apt TeX Live** (Option B), or compile on **Overleaf** (Option C)? Also place `sn-jnl.cls` and the matching `.bst` from Springer's official ZIP into `src_aml_report/`.
5. **2nd provenance file path:** Confirm `provenance/provenance_aml_report.json` (recommended) vs `src_aml_report/provenance.json`.
