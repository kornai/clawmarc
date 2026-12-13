# mintkit

Mint signed 4,096-byte ClawMARc catalog cards from local files or retrieval datasets. Each run records its inputs and settings and writes cards, sidecars, indexes, and checksums.

From the repository root, install the package into a Python 3.12 or newer environment:

```sh
python -m pip install -e '.[embed,mldr,msmarco,images]'
```

The base package supports text-only runs with `--no-embed`. The extras supply embedding models, remote dataset access, and image previews. PDF extraction uses `pdftotext`, HTML and EPUB extraction use `pandoc`, and Word extraction uses `docx2txt` or `catdoc`.

| Source | Documents | Query and judgment inputs |
| --- | --- | --- |
| `folder:PATH` | Recursive local files, with POSIX relative paths as IDs | Optional `queries.tsv` and `qrels.tsv`, or `--queries` and `--qrels` |
| `mldr:LANG` | Stream the full corpus or use `--mode positives` for the split’s positive passages | `train`, `dev` (default), `test`, or splits joined with `+` such as `test+dev` (corpus mode only; a query ID in two splits is an error). Reads local files under `data/mldr/mldr-v1.0-LANG/` first and fetches missing files on demand |
| `beir:PATH_OR_NAME` | Local `corpus.jsonl`. Names resolve under `data/beir/` when no matching path exists | `queries.jsonl` and `qrels/SPLIT.tsv`. Defaults to `test` when present |
| `msmarco:passage` | Passage corpus provided by `ir_datasets` | `train`, `dev/small` (default), `trec-dl-2019`, `trec-dl-2020` |
| `cranfield:PATH` | Cranfield 1400 from a directory with `cran.all.1400`, `cran.qry`, `cranqrel`, or from `cran.tar.gz`. The two empty documents are skipped | `test`: 225 queries; grades are `5 - code`, so 4 is a complete answer, and the `-1` rows are dropped |
| `oldreuters:PATH` | Reuters-21578 from the `reut2-*.sgm` files. IDs are NEWID; title-only `BRIEF` stories are skipped | `topics`: one query per topic label, with relevant documents being those that carry it |
| `newreuters:PATH` | RCV1 from the daily `YYYYMMDD.zip` archives. IDs are itemids; other files and folders are ignored | `topics`: as above, with descriptions from `topic_codes.txt`; labels on more than 50,000 documents are left out |

```sh
python -m mintkit sources mldr:en
python -m mintkit mint folder:./docs --glob '*.txt' --no-embed
python -m mintkit mint mldr:en --split dev --mode positives --sample random:10 --models bge mbert mpnet
python -m mintkit mint beir:scifact --split test --sample qrels:10+50 --models bge
python -m mintkit mint msmarco:passage --split dev/small --sample first:100 --models bge
python -m mintkit verify runs/RUN_ID
```

Sampling supports `all`, `first:N`, `random:N`, `qrels:Q[+D]`, and `ids:FILE`. The qrels sampler keeps every positive document for the selected queries and adds the requested number of random distractors. It reports an error if the corpus has too few. The ID file uses one ID per line. Use `--split none` for a document-only run.

The Reuters sources keep the headline out of the document text and, by default, out of the embedded text: the card carries it as its title and the sidecar records `title_source: dataset-unembedded`. Topic and other labels go to document metadata only. A query made from a title or a label therefore cannot match a document through a copy of itself. Pass `--embed-title` to embed the headline anyway. Cranfield embeds its titles by default and removes the copy of the title at the start of each abstract. `--topic-min-docs` and `--topic-max-docs` choose which Reuters topics become queries.

Folder queries use two TSV columns, query ID and text. Folder qrels use three TSV columns, query ID, document ID, and integer relevance. The run writes the selected query texts and filters qrels to document IDs in the sample.

The runner processes one model at a time. Shards are the default. `--layout files` writes individual `.cxcc` cards and `.cxcc.json` sidecars, with an index mapping files to document IDs. Run sidecars record a digest of each embedded preimage. Use `--include-preimage` to store the full text used for embedding. `--issued-unix` sets an explicit timestamp for repeatable card production.

## Models

| Alias | Model | Dimensions | Card profile | Window (tokens) |
| --- | --- | --- | --- | --- |
| `bge` | BAAI/bge-small-en-v1.5 | 384 | 1 | 512 |
| `mbert` | bert-base-multilingual-cased | 768 | 2 | 512 |
| `mpnet` | sentence-transformers/paraphrase-multilingual-mpnet-base-v2 | 768 | 3 | 128 |
| `e5` | intfloat/multilingual-e5-base | 768 | none | 512 |
| `bge-m3` | BAAI/bge-m3 | 1,024 | none | 8,192 |
| `qwen3` | Qwen/Qwen3-Embedding-0.6B | 1,024 | none | 32,768 |
| `jina-v3` | jinaai/jina-embeddings-v3 (pinned commit, remote code) | 1,024 | none | 8,192 |
| `jina-v4` | jinaai/jina-embeddings-v4 (pinned commit, remote code, text only) | 2,048 | none | 32,768 |

Only the three registered profiles produce signed cards with vectors. The other models give document and query vectors for evaluation only. They are stored under `vectors/` at full width, and no card is written. Models with remote code need `--allow-remote-code`. `--precision auto` uses fp16 on CUDA only for models checked against fp32 (bge, mpnet); otherwise pass `fp16`, `bf16` or `fp32` explicitly. A run records the resolved precision, and `--resume` refuses a different one.

## Chunkers and reductions

`--chunkers` takes one or more specs of the form `NAME:MAX_TOKENS[,key=value...]`. Every chunker is minted from the same prepared text, and a run can hold many.

- `fixed` — token windows (the reference behaviour). `overlap=N` gives an overlap of N tokens.
- `sent` — packs whole sentences up to the limit.
- `para` — packs paragraphs and blocks.
- `heading` — like `para`, but never packs across a section heading.

Options:
- `overlap`, with `overlap_unit=unit|tok`: units are sentences or blocks; fixed windows always count in tokens.
- `title=merge|own|none`: the title is treated as body text, given its own chunks, or left out.
- `min_tokens` and `para_style`, for the structural chunkers only.

Without `--chunkers`, a model uses `fixed` at its window. Example: `--chunkers fixed:510 fixed:510,overlap=64 sent:510,overlap=2 para:510`.

`--reductions` (at mint time, or later with `mintkit reduce` on a run minted with `--keep-chunk-vectors`) turns a document's chunk vectors into one vector:

| Spec | Document vector |
| --- | --- |
| `mean_tokw` | Token-weighted mean (the default, as in the reference producer). `mean_tokw:weights=new` weights each chunk only by the tokens it adds, so overlapping chunkers do not count the overlap twice |
| `mean`, `max` | Plain mean, element-wise max |
| `first` | The first chunk only: on an 8k fixed chunker this is embedding only the first 8k tokens |
| `head:decay=0.9` | Geometrically decaying weights from the start of the document |
| `ema:alpha=0.5,order=forward` | Exponential moving average, forward or reverse |
| `ctxprefix:prev_tokens=64,title=1` | Fixed windows, each encoded with the title tokens and up to `prev_tokens` tokens of the previous window as a prefix, then pooled like `mean_tokw`. Plain fixed chunkers only |

Each output is labelled by chunker and reduction digests, such as `fixed510-7e8c65/mean_tokw-71f9ff`. The default chunker keeps the plain reduction label.

## Batch minting and checkpoints

Minting uses ordered prepare workers, one embedding device, optional signing workers, and a single writer. Tune `--prep-workers`, `--sign-workers`, `--batch-chunks`, `--sort-window`, and `--max-inflight`. Use `--threads 0` to encode one document at a time. `--text-cache-mb` controls how much prepared text can be reused across model passes. Sampling streams the dataset again for each model.

A checkpoint commits a whole input window. Resume reopens the source in its recorded working directory and checks the committed windows before advancing. The journal and final store can temporarily occupy disk at the same time. Document errors are recorded in `failures.jsonl`. With `--fail-fast`, the run finishes the current window and stops. Run identity includes model settings, issuance time, runtime versions, and code digests. Byte comparisons require the same inputs, settings, model files, timestamp, and runtime environment.

Folder sources skip hidden paths and detected mintkit run directories. Use `--include-hidden` when hidden input paths are intended. Embedded preimages use `title+body/v2` with titles from metadata, datasets, or the reference CLI. Filename and ID fallbacks still populate the card title.

```sh
python -m mintkit mint --resume runs/RUN_ID
python -m mintkit mint --config run.yaml
python -m mintkit mint --config runs/RUN_ID/manifest.json
python -m mintkit inspect runs/RUN_ID --card 0
python -m mintkit verify runs/RUN_ID --c
python -m mintkit bench mldr-200 --device cpu --sweep batch_chunks=32,64
python -m mintkit report benchmarks/results.csv
```

## Reduction and retrieval experiments

```sh
python -m mintkit mint mldr:en --mode positives --sample qrels:10+90 --models bge --keep-chunk-vectors --keep-full-text
python -m mintkit reduce runs/RUN_ID --reductions ema:alpha=0.3 ema:alpha=0.7 mean max
python -m mintkit export runs/RUN_ID
python -m mintkit eval runs/RUN_ID --backends mmap numpy torch faiss-flat faiss-ivf faiss-hnsw --dims 384,256
python -m mintkit eval runs/RUN_ID --backends mmap numpy --scale-to 1000000 --no-lexical
```

The `faiss` extra enables FAISS backends. Native card dimensions use the registered profiles. BGE-M3 and Jina v3 produce vectors for evaluation. Jina v3 requires an explicit remote-code opt-in and a pinned commit or local snapshot. The lexical baseline can read card text and extracted text kept by `--keep-full-text`. BM25 and TF-IDF go through a shared lexical store, by default `.lexical` next to the run directory, or set with `--lexical-cache DIR`. Each distinct text is tokenized once, whichever run, model, chunker or reduction it comes from. The rankings for one ordered corpus, query set and k are computed once and reused by every variant with the same texts. A corpus in a different order or a subset is ranked from the stored term counts without tokenizing again. The results are identical to the in-memory baseline, which `--lexical-cache off` still runs. Each lexical field in `results.json` records what was reused under `lexical_index`. Synthetic scale runs add perturbed vectors, retain the original documents, and label the measurements as synthetic.

`--dims` truncates vectors to fewer dimensions for evaluation and rewrites `results.json`. To compare truncated 1,024-dimensional models with the full-width results, use `scripts/analysis/sweep_metrics.py --dim 768`, which truncates and re-normalises the stored document and query vectors. It writes a separate CSV and leaves the evaluation results alone.

## From PR-1 (Clawmarc at Scale)

Sakher Alkhateeb's PR-1 (commit `018a28b`, merged 2026-12-11) added `reference/at_scale/`. Its parts reach mintkit as follows:

- **Ported: the persistent lexical store** (`mintkit/retrieve/lexical.py`, commit `6dd6cab`), adapted from the PR's `lexical_index.py`, `codec.py` and `access.py`. It is the shared `.lexical` store described above. Its rankings are bit-identical to `lexical_rankings`, and `tests/test_mintkit_lexical.py` checks that.
- **Not ported yet: the PR's exact BM25**, with its own tokenizer and pool-local statistics. It would be an opt-in comparison mode.
- **Not ported yet: an FP64 cosine reference backend.**
- **Not ported yet: the pinned PDF-text cache.**

The review and plan are in `Blackboard/CODEX_pr-1_summary_and_mintkit_port_20261207.md`. The PR code itself is documented in [`reference/at_scale/README.md`](../reference/at_scale/README.md).
