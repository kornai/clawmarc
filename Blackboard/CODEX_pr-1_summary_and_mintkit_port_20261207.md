# PR-1 review and proposed Mintkit port

**2026-12-07 · Target branch `vincesz-fred` at `1bb11f2` · Proposal**

**Port the persistent lexical index first.** Each time `mintkit eval` evaluates an output variant, it gathers the searchable texts and rebuilds BM25 and TF-IDF postings in memory. A run that varies only the reduction can therefore index the same text several times. PR-1 supplies a disk-backed index that can be built once and reopened. This work belongs in retrieval and evaluation. Mintkit already reuses embedding models during minting. [Evaluation loop](../mintkit/evaluate.py) · [Lexical baselines](../mintkit/retrieve/metrics.py) · [Producer](../mintkit/produce.py)

## What the branch adds

The merge base with `vincesz-fred` is `59f4554`. From there, `pr-1` adds one commit, `018a28b`, with 21 new files. The implementation is under `reference/at_scale/`. Three scripts cover batch minting, index construction and querying, and historical regression. The commit also includes offline tests and records of algorithm provenance and verification. Inspect the original handoff with `git show 018a28b:Blackboard/at_scale_engineering_20261202.md`.

| Component | What the PR implements | Fit for Mintkit |
|---|---|---|
| Lexical storage | Spills sorted runs to disk, merges them, and writes a SQLite term dictionary and losslessly compressed row gaps and term frequencies. Readers can map postings on demand or predecode them into RAM. | Highest priority for repeated evaluations and larger corpora. The codec and readback checks are reusable across scoring methods. |
| Lexical scoring | Sparse BM25 with pool-local statistics, FP64 contributions and stable summation. A scalar scorer and an exhaustive ranking provide correctness references. Exact top-k includes zero-score candidates and can certify cutoff ties. | Port as a named research mode after establishing baseline parity. Bring over the scalar and cutoff tests. Mintkit already has deterministic top-k. |
| Shared indexes and multilingual retrieval | mBERT and MPNet can share lexical postings when their document rosters, source bindings and searchable texts match. Searches can include all, same-language or other-language documents. Each family's score is its best document score. | Share by verified inputs across Mintkit variants. Offer language filtering and family ranking for datasets that supply those fields. |
| Vector scoring | Exhaustive cosine over stored FP16 vectors, with cached norms, FP64 arithmetic and scalar refinement for near ties. Supports native, packed and resident layouts. | A useful precision comparator. Mintkit's `CardMatrix` already maps vectors in place across shards. [Matrix reader](../mintkit/retrieve/matrix.py) · [Current backends](../mintkit/retrieve/backends.py) |
| Batch producer | Reuses a model on one thread. Accepts cached native PDF extraction with source and extracted-text SHA-256 pins. | Mintkit already loads a model per pass and batches chunks across documents. The pinned PDF cache is a separate candidate if repeated extraction across runs is costly. [Minting pipeline](../mintkit/pipeline.py) |

## First implementation

1. **Build from Mintkit's evaluation inputs.** Add a lexical index reader and builder under `mintkit/retrieve/`, adapting `lexical_index.py`, `codec.py` and `access.py` from the PR. Feed the builder the documents selected by the evaluator. For `card`, stream `body_prefix` through the existing `card_rows` iterator for both file and shard layouts. For `full`, stream the saved text JSONL by document ID. Vector-only outputs can use saved full text. Preserve the evaluator's missing or incomplete coverage status and include searchable documents with zero tokens. [Input selection](../mintkit/evaluate.py) · [Card iteration](../mintkit/retrieve/matrix.py)

2. **Persist and reuse verified postings.** Store the index under the run's evaluation directory. Record the format and tokenizer versions, text field, ordered document IDs, text digests, and file checksums. For the first implementation, share an index when these inputs match in evaluation order. This handles repeated reductions and keeps cutoff ties aligned with Mintkit ordinals. If later sharing across reordered outputs, map index rows back to the current ordinals before selecting top-k. Build in a temporary directory, read back the compressed postings, and publish the completed index under the existing evaluation lock.

3. **Keep the current baselines reproducible.** Connect the reader to `_lexical` and retain `lexical_rankings` as the comparison implementation. Preserve both BM25 and TF-IDF, including query term frequencies for TF-IDF. Mintkit case-folds and splits on Unicode letters and digits, searches the card body prefix, accumulates scores in float32, and breaks ties by evaluation ordinal. The PR joins the stored card text fields, applies NFKC and case folding, treats underscores as word characters, rejects zero-token documents, and breaks ties by sorted document ID. Record the text and scoring policy in results so an experiment can select the PR semantics explicitly.

4. **Prove parity and measure reuse.** Compare complete top-k ordinal lists and resulting IR metrics for both baselines against the current evaluator. Include a document order that differs from ID order, repeated query terms, empty texts and queries, Unicode compatibility characters, underscores, and more tied documents than the cutoff. Exercise files, shards and saved full text. Run evaluation twice and across two reductions with identical texts. Verify reuse, then change one indexed text and verify a rebuild. Record cold build time, warm evaluation time, peak RAM and on-disk bytes on the same corpus and queries. A speed claim for Mintkit needs these measurements.

**First milestone:** A repeated `mintkit eval` reopens a verified index and returns the same BM25 and TF-IDF rankings and metrics as the current evaluator. This milestone can land independently of the research scorer, multilingual metadata and producer changes.

## Follow-up experiments

- **Exact BM25.** Add the PR's tokenizer, text policy, sparse scorer and pool-local statistics as an opt-in comparison. Check sparse scores against the scalar oracle for every candidate, and verify bounded prefixes against exhaustive rankings. For language-filtered queries, compute document frequency and average length within the selected pool.
- **FP64 cosine.** Implement an optional reference backend over the existing vector blocks, cache norms for the actual dimension being scored, and compare near-tie order against scalar cosine. Report its raw ranking before Mintkit's common float32 candidate rescoring step, which would otherwise mask the precision comparison. [Current rescoring](../mintkit/retrieve/metrics.py)
- **Pinned PDF text.** If extraction timings justify a persistent cache, key it by source digest and extraction settings and verify the cached text digest on read. Integrate at document preparation, where Mintkit already handles text reuse. [Preparation and text cache](../mintkit/produce.py)

## Verification behind this recommendation

In temporary copies, two of the three offline PR tests passed on `pr-1` itself. The codec/tie and shared-index/retrieval tests passed. The producer test stopped because its fake SentenceTransformer lacks `max_seq_length`. With `reference/libangel_catalog.py` and `reference/libangel_mint.py` from `vincesz-fred` substituted, all three passed. These checks cover the PR components with synthetic fixtures. End-to-end Mintkit parity and timing are the proposed first milestone.

The PR's verification record reports 159,200 exact candidate scores and 2,400 matching top-k boundary certificates on historical Pilot A data. Those figures come from the archived regression recorded by the PR authors. The local review ran the offline suite only. Inspect the record with `git show 018a28b:reference/at_scale/PORT_VERIFICATION.json`.
