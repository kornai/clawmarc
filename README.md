# clawmarc — the 4096-byte catalog card

ClawXiv bundle for the clawmarc catalog-card format: the specification (an
Internet-Draft), its reference implementation, reference cards, and the
human-readable paper that presents the format to the digital-library
community. Created 2026-09-07 by splitting the format off from the ClawXiv
software tree (`~/Proj/SW/ClawXiv/clawmarc*`), which is left in place until AK
retires it.

This directory is both the working tree and the bundle layout; released
bundles are tarball snapshots of it (recipe below), never a staging copy.

## Layout

- `src/clawmarc_wadl.tex` — reviewer-facing prong: short paper for WADL 2026
  (Web Archiving and Digital Libraries Workshop, with JCDL, Dallas,
  2026-10-16; deadline 2026-09-16). ACM sigconf, AK sole author, AI
  assistance and Eliot Lear in the acknowledgments.
- `src/clawmarc.tex` — clawxiv-ready prong, joint authorship, clawxiv.sty
  provenance boxing. Maintained in parallel with the WADL prong, synced by
  hand; never refactored into shared `\input` bodies.
- `src/clawmarc.bib` — bibliography (local subset; every entry also in
  `~/paper/Common/Bib/ml.bib` under the same key).
- `spec/` — draft-kornai-clawmarc-00 (uploaded to the IETF Datatracker
  2026-06-24, declined for the Independent stream by the ISE; still an active
  I-D, expires 2026-12-25) in md/xml/txt/html; draft -01 (staged, never
  uploaded: adds producer-authority and publication-posture language);
  **draft -02 = layout 1.3**: `arena_class` 16-27 are the twelve DCMI Type
  Vocabulary terms in alphabetical order, 0 = no class, 1-2 structural,
  3-15 reserved, 28-255 unassigned (AK ruling 2026-09-07). The code and the
  reference cards follow -02; -00/-01 are historical. -02's embedding-profile
  registry lists profiles 1-3 (bge-small / mBERT / mpnet-multilingual) with
  informative references, added 2026-09-11; kramdown-rfc is not installed
  here, so the `.md` and `.xml` were edited in parallel by hand and the
  `.txt`/`.html` re-rendered with xml2rfc 3.34.0.
- `reference/` — `clawmarc_catalog_card.h` (normative layout, compile-time
  size and offset assertions), Python producer/inspector/cataloger (now with
  PDF and EPUB extraction), `content_policy.py` + three policy profiles,
  batch collection scripts, `scripts/pilot_other_ir.py` (the pilot in the
  paper). `libangel_mint.py` signs with a deterministic **test** seed unless
  `--issuer-key-file` supplies a release key; the sidecar's `key_kind` says
  which. `scripts/validate_clawmarc_repo.sh`, which assumed the old GitHub
  checkout layout, was retired to `Attic/scripts_historical/` on 2026-09-11.
- `reference/at_scale/`, `reference/scripts/at_scale_*.py`, `test_at_scale.py` —
  **Clawmarc at Scale**, contributed by Sakher Alkhateeb (PR-1, commit
  `018a28b`, merged into `vincesz-fred` on 2026-12-11 as `79d7600`). An opt-in
  port of the audited S4/A07–A08 engineering kernels; it changes neither the
  card format nor the reference producer:
  - `producer.py` and `scripts/at_scale_mint.py`: batch minting that loads a
    model once per batch, with an optional pinned cache of `pdftotext` output
    (source and text SHA-256);
  - `lexical_index.py`, `codec.py`, `access.py`: a disk-backed lexical index
    built from sorted runs, with compressed row-gap/TF postings and a SQLite
    term dictionary, read mapped or predecoded into RAM;
  - `scoring.py`, `sparse.py`, `bounded.py`: exact pool-local BM25 (FP64,
    `math.fsum`), exhaustive deterministic ranking and an exact top-k with a
    boundary certificate;
  - `vector_math.py`, `vector_kernel.py`: FP64 cosine with cached norms over
    native, packed or resident FP16 vectors;
  - `catalog_index.py` and `scripts/at_scale_index.py`: a manifest-driven
    shared lexical/vector index, with mBERT and MPNet sharing postings and
    all / same-language / other-language search;
  - `reference_scoring.py`: the original study's scalar oracle, unchanged;
    `scripts/at_scale_pilot_regression.py` replays the Pilot A regression.

  APIs, manifest formats and limits are in
  [`reference/at_scale/README.md`](reference/at_scale/README.md); provenance
  and verification are in `SOURCE_PROVENANCE.json` and `PORT_VERIFICATION.json`.
  Run the offline tests with `python -B test_at_scale.py`. mintkit has so far
  ported the persistent lexical store (see the mintkit README); the review and
  port plan are in `Blackboard/CODEX_pr-1_summary_and_mintkit_port_20261207.md`
  and Sakher's handoff in `Blackboard/at_scale_engineering_20261202.md`.
- [`mintkit/`](mintkit/README.md) — the minting and evaluation toolkit:
  dataset sources (folder, MLDR, BEIR, MS MARCO, Cranfield, Reuters-21578,
  RCV1), structural chunkers, eight embedding models, reductions,
  pipelined and resumable minting of signed cards, and retrieval evaluation
  with dense backends and BM25/TF-IDF baselines. Tests are in `tests/`.
- `scripts/` — experiment drivers built on mintkit, one folder per experiment
  (see [Scripts](#scripts) below).
- `notebooks/` — exploration and write-up notebooks: MLDR explorer,
  query-to-passage analysis, chunking examples, mintkit sources, synthetic
  queries, and a catalog of the vector files the sweeps write.
- `cards/` — two reference cards (`.cxcc` + `.cxcc.json`), layout 1.3;
  layout 1.2 originals in `Attic/cards_layout_1.2/`. Test-seed signatures.
  The experiment outputs live here too: `sweep_chunking_20261208/` (chunking ×
  reduction sweep), `topics_mldr_en_20261212/` (same-topic MLDR-en subsets and
  their controls), `cosines_20261213/` (pairwise document cosines),
  `dashboard_topics_20261213/` (data files of the results dashboard) and
  `lemur/` (synthetic-query targets).
- `src/model_resources/` — the four embedding-model archives (`archives/`),
  their **root cards** (`cards/`, schema digest = the C header, test-seed
  signatures), `SHA256SUMS`, `IPFS_CIDS.tsv`, `SWARM_REFS.tsv`,
  `CARD_INDEX.md`, and `PUBLISH_MANIFEST.md` (what to serve at
  `https://lebadus.ai/Resources/Models/`). Minted by `src/mint_model_cards.py`.
- `src/run_ir_experiments.py`, `src/run_cranfield_experiment.py` and their
  result files `cranfield_experiment_results.json`,
  `newreuters5000_results.json` — the collection experiments in the paper
  (seed 20260910); `Blackboard/archive/pilot_run_20260907_mbert_fulltext.json` and
  `Blackboard/archive/model_compare_20260908.json` — the demonstration and model
  comparison (seed 20260907). `src/transport_probe/` — card-only Linux probe.
- `experiments/experiment1.py` — times minting N random MLDR-en documents
  with the reference producer, warm (model reused) or cold (reloaded per card).
- `bench/legacy/test_mint_and_ir.py` — Gemini's first pilot pass (2026-09-07), kept as it
  was written; its results are superseded (see `Blackboard/archive/pilot_run_20260907.md`).
- `Blackboard/` — three summary notes (AK's September work, the pre-mintkit
  sessions, mintkit), the PR-1 handoff and review, and the plans and results
  of the December experiments (chunking sweep, synthetic queries, same-topic
  subsets); older notes and data files are in `Blackboard/archive/`.
- `Attic/` — ISE-era submission notes and handoffs (historical).
- `project.yaml` — canonical metadata and change log.
- `provenance/` — machine-readable provenance summary.

The full design history (r1/r2/r3/rc1 evolution, differential tests, AI-to-AI
cross-reviews) stays in the ClawXiv and LibAngel Blackboards; the GitHub
mirror is https://github.com/kornai/clawmarc.

## Scripts

Run everything from the repository root (`myenv/bin/python scripts/...`).
The shell drivers `cd` there themselves, and each script's docstring has
its usage.

| Folder | Script | What it does |
| --- | --- | --- |
| `tooling/` | `setup_env.sh` | Create or update the Python environment (`MINTKIT_VENV`, default `../../myenv` from the repository root), install torch for CUDA or CPU and mintkit with its extras |
| | `mint_folder.sh`, `mint_mldr.sh`, `mint_msmarco.sh` | Shortcuts for `mintkit mint` on a folder, an MLDR language or MS MARCO |
| | `bench_device.sh` | Run the `mldr-200` and `msmarco-10k` benchmark presets on one device |
| | `mintkit_speedup_check.py` | Acceptance check of the mintkit speed-up: direct token ids vs encode, fp16 vs fp32 vectors, and byte-identical cards with parallel signing |
| `chunking_sweep/` | `sweep_chunking.sh` | Chunking × reduction sweep (2026-12-08): phases `samples`, `mint`, `reduce`, `eval`, `all`, over 7 models, every chunker and reduction, on Cranfield, RCV1 and MLDR en/de/ar. Output: `cards/sweep_chunking_20261208/` |
| | `sweep_samples.py` | Fix the document samples of that sweep (MLDR test, AK's NewReuters5000) |
| | `sweep_ak_metrics.py` | Score the sweep's runs with AK's paper metrics (Cleverdon-code nDCG, RCV1 proxy-MAP with his title queries) |
| `analysis/` | `sweep_metrics.py` | Collect every run's IR metrics and the BM25 / TF-IDF baselines into `metrics_full.csv`. `--dim 768` truncates the wider models to 768 and re-normalises them |
| | `sweep_roc.py` | ROC curves, AUC and pAUC@0.01 of every output (`roc.json`) |
| | `sweep_cosines.py` | Pairwise cosine statistics of every output's document vectors, a 20-document sample as in AK's paper, and the Spearman agreement between models; `--truncate 768` adds truncated rows |
| `synthetic_queries/` | `synth_lib.py` | Shared code: LLM clients, prompt templates (`synth_prompts/`), collections, the e5 scorer, overlap statistics |
| | `synth_targets.py` | Choose the passages to write queries for (MLDR, LEMUR) |
| | `synth_queries.py` | Generate and validate synthetic queries for those targets (MLDR `src`/`para`/`xl`, LEMUR `act`/`prov` and translations) |
| | `mldr_rephrase.py`, `mldr_rephrase_kw.py` | Rephrase MLDR queries to avoid the words they share with the relevant document (the `_kw` variant forbids its key words and adds an LLM judge), then compare BM25 and e5: how lexical is MLDR? |
| `topic_subsets/` | `mldr_topics.py` | Download, lemmatise and assign every MLDR-en corpus article to a Wikipedia topic with the word-frequency topic models |
| | `mldr_topic_subsets.py` | First pilot: are same-topic subsets harder? BM25 and e5 on topic vs random distractors, before the sweep |
| | `topic_samples.py` | Fix the 8 same-topic samples: every test+dev query whose relevant article is in the topic, plus 2,000 documents each |
| | `sweep_topics.sh` | Same-topic sweep (2026-12-12): phases `samples`, `mint`, `reduce`, `eval`, `controls`, `all`. Output: `cards/topics_mldr_en_20261212/` |
| | `topic_controls.py` | Random-distractor controls, built from existing vectors: topic run plus the chunking sweep's random MLDR-en pool. `--dim 768` for truncated vectors |
| | `topic_dashboard_data.py` | Write the results dashboard's data files for the topic section and the 768 comparison |

## Building the WADL paper

```sh
cd src && pdflatex clawmarc_wadl && bibtex clawmarc_wadl && pdflatex clawmarc_wadl && pdflatex clawmarc_wadl
```

acmart requires BibTeX with `ACM-Reference-Format`; the clawxiv prong uses
biblatex/biber as usual.

## Bundling

```sh
V=v1
B=clawmarc_$V && mkdir /tmp/$B
rsync -a --exclude '*.aux' --exclude '*.log' --exclude '*.bbl' --exclude '*.blg' \
      --exclude '*.out' --exclude '*.bcf' --exclude '*.run.xml' --exclude '__pycache__' \
      ./ /tmp/$B/
(cd /tmp/$B && find . -type f ! -name MANIFEST.sha256 | sed 's|^\./||' \
  | sort | xargs shasum -a 256 > MANIFEST.sha256)
tar -czf $B.tgz -C /tmp $B
```

`Blackboard/lear_exchange_20260907.md` is private correspondence: strip it
from any public release.
