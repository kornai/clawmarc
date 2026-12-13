---
from: Claude Opus 5.5 (Claude Code, VS Code), working with Vince Szigetvari (VS)
to: VS, AK, Áron Világi
cc: GPT-5 Codex, Gemini
date: 2026-12-13
re: Implementation plan: learned anchor embeddings with Fisher–Rao geometry (Áron Világi's proposal), plus PCA, LDA, int8 and Matryoshka comparison arms
sources: Áron Világi's task description "Implement information-geometric dimensionality reduction for an existing vector retrieval system" (pasted 2026-12-13); mintkit/ (retrieve/, evaluate.py, models.py, sources/mldr.py); cards/sweep_chunking_20261208/samples/; data/mldr/; Blackboard/CLAUDE_chunking_sweep_summary_20261211.md; Blackboard/CLAUDE_mldr_synthetic_queries_plan_20261210.md
---

# Summary

This plan implements **Áron Világi's proposal**: compress each document
embedding z to c(z) = sqrt(softmax(Bz/τ)) with m learned anchors (rows of
B), and search the result with ordinary inner products. Because ‖c‖ = 1,
ranking by inner product is the same as ranking by Fisher–Rao distance. B
starts from spherical k-means and is then trained by distillation: it
minimises the KL divergence between the teacher's retrieval distribution
(the original embeddings) and the student's (the compressed ones) over
candidate documents. The algorithm, its defaults and the four
configurations A–D are as in the proposal. This plan adds the following:

* **Arms added**: PCA-m, two LDA-m arms (query-neighbourhood classes and
  k-means pseudo-classes), int8 scalar
  quantization of the full vector, and Matryoshka truncation (qwen3 and
  jina-v3 only). There is also a **τ sweep** in which the linear control D
  serves as the reference line. Results are reported as quality against
  bytes per document, so every arm is compared at equal storage.
* **Held-out training documents**: every training stage reads only a
  *training pool* of documents, and that pool excludes the relevant
  documents of the test and dev queries (§4). A corpus-adaptive run, which
  trains on the whole corpus, is reported next to it, and the difference
  measures how much of the result comes from adapting to the corpus.
* **MLDR training queries**: the existing MLDR train split, with its
  caveats (§3). For MLDR-en, the training pool also takes in the documents
  already embedded for the same-topic subsets (about 18,300 documents,
  255 train positives among them). The plan recommends embedding the other
  9,745 train positives too, about 4 GPU hours (§3).
* **Precision**: fp16 throughout, matching the stored card vectors.
* **Collections**: English only: MLDR-en, Cranfield and RCV1. MLDR de
  and ar are out of scope. For now, the small sweep samples (1,398–5,000
  documents) are used. **Quality may drop as the collection grows**, and this has to
  be examined separately later (§9).

Nothing is fabricated or assumed about the outcome. Latency and memory are
measured, but at this collection size they are expected to show no
practical gain (§7).

# 1. Fit with the existing code

| Proposal assumes | Actual | Consequence |
|---|---|---|
| n = 728 | Dimension depends on the model: 384 (bge-small), 768 (mBERT, mpnet, e5), 1024 (bge-m3, jina-v3, qwen3) | All code is dimension-independent; n is read from the vectors |
| FP32 vectors | Card vectors are **fp16**, in fixed 4,096-byte cards | **fp16 is the main precision**, as VS decided on 2026-12-13: every arm stores its vectors in fp16, and arm A is the card vectors as they are. Training runs in fp32 internally (autograd), and B is stored in fp16 for deployment. A short fp32 check on one model and collection confirms that the difference is negligible |
| Smaller vectors mean less storage | A card is 4,096 bytes whatever the vector length | Storage savings exist only in the packed matrix that the backends search (`retrieve/matrix.py`). The card format is not changed |
| Cosine teacher | Vectors are L2-normalised and backends use inner product (`IndexFlatIP`, numpy, torch) | Teacher S₀ = qᵀz (cosine). The original metric is unchanged |
| ANN index | `faiss-flat`, `faiss-ivf`, `faiss-hnsw`, `numpy`, `torch` backends | Compressed vectors go through the same backends. Exact search (numpy / faiss-flat) comes first, then HNSW and IVF |
| One model | 7 models; mBERT is the default but scores nDCG@10 0.07–0.20 | Teachers: **e5, bge-m3, bge-small**, plus **qwen3 and jina-v3** for the Matryoshka arm. mBERT is left out |

# 2. Components

New code lives in its own modules, and existing modules change only where
evaluation has to call them.

* **`mintkit/anchors.py`**: the deployable part, numpy only, with no torch
  at query time.
  * `AnchorTransform`: holds B (m × n), τ, the optional centering vector μ
    and metadata. `transform(Z)` uses a stable log-softmax:
    `exp(0.5 * log_softmax((Z − μ) Bᵀ / τ))`.
  * `save` / `load`: `.npz` (B, μ) plus `.json` (τ, m, n, model,
    preprocessing, seed, config, SHA-256 of the training pool's doc ids,
    and the version of the code).
* **`mintkit/anchor_train.py`**: the offline part (torch).
  * `spherical_kmeans`: assignment by cosine, centroids renormalised after
    each update, k-means++ initialisation, seeded. A random-normalised
    initialisation is kept as a control.
  * `TrainPool`: the set of allowed doc ids (§4). Every function below
    takes the pool and asserts that it uses nothing outside it.
  * `build_candidates`: for each training query, 8 top documents, 24 hard
    negatives (teacher ranks 9 to about 100) and 32 random negatives, all
    from the pool. A surrogate query document is excluded from its own
    candidates, and so are near-duplicates with cosine ≥ 0.98 (configurable).
    Candidates and teacher scores are cached as `.npz`.
  * `train_anchors`: Adam with lr 1e-3, batches of 64, up to 30 epochs and
    patience 5, seed 42. Rows of B are renormalised after every step. log τ
    is optionally learnable and clamped to [0.01, 1]. The loss is
    `kl_div(log_softmax(S_B/T_B), log_softmax(S₀/T₀), log_target=True)`,
    with T₀ fixed (0.05 for cosine) and T_B learnable and clamped. Model
    selection uses dev retrieval (§5), not training loss.
  * Diagnostics, logged per epoch: training and dev loss; entropy of p(z)
    (mean, min, max, relative to log m); the number of anchors in effective
    use, exp(H(mean p)); the largest off-diagonal anchor cosine; and NaN/Inf
    checks.
* **`mintkit/compress.py`**: the comparison arms, all behind one interface
  (`fit(train_pool_vectors, …)`, `transform(Z)`, `bytes_per_doc`,
  `save`/`load`):
  * `anchor` (B, C), `linear` (D: v(z) = Bz − mean(Bz)·1)
  * `pca` (PCA-m fitted on the pool)
  * `lda` (LDA-m, two class definitions, §6)
  * `int8` (per-dimension symmetric scalar quantization of the full vector,
    with scales fitted on the pool)
  * `mrl` (truncation and renormalisation, reusing evaluate.py's `--dims`
    path)
* **CLI** (`mintkit/cli.py`):
  * `mintkit anchors train`: fits and saves one transform.
  * `mintkit anchors compress`: writes the packed m-dim matrix for a run.
  * `mintkit eval --transform <path>`: applies a saved transform to
    documents and queries before the existing backends. Everything else in
    `eval` (metrics, latency, agreement, backends) is reused.
* **Euclidean ranking for D on inner-product backends**: documents are
  stored as [v, −‖v‖²/2] and queries as [v, 1]. The inner product of the
  two equals −‖q − v‖²/2 plus a term that is constant for each query, so
  the ranking is exact on faiss-flat and numpy with no new backend.

# 3. Training queries

| Collection | Training queries | Validation (selection) | Test |
|---|---|---|---|
| MLDR en | train split, 10,000 queries | dev split, 200 | test sample, 800 |
| RCV1 (NewReuters5000) | document surrogates from the training pool | surrogate neighbourhood recall on held-out pool documents | 89 topic queries |
| Cranfield | document surrogates from the training pool | as for RCV1 | 225 queries |

Caveats for the MLDR train split (checked on en):

* **Few train positives are already embedded.** MLDR-en documents with
  vectors exist in two places: the sweep sample (4,000) and the eight
  same-topic subsets (8 × 2,000). Both were minted for all seven models
  with the same chunking and precision settings, so the vectors are
  interchangeable.

  | Embedded set | Documents | Train positives | Test and dev positives |
  |---|---|---|---|
  | sweep sample `mldr-en` | 4,000 | 39 | 804 |
  | 8 topic subsets (union) | 16,000 | 216 | ≈ 140 beyond the sweep's |
  | **union** | **19,218** | **255** | **943** |

  Each train positive belongs to exactly one train query, so 255 of the
  10,000 train queries (2.6%) have their relevant article among the
  embedded documents. None of the train positives is a test positive.
* **Consequence.** The training pool for MLDR-en is the union minus the 943
  test and dev positives, which leaves about 18,300 documents. That is
  large enough for k-means at the scale the proposal suggests (20k–100k),
  and none of it needs new embedding. Evaluation still indexes only the
  4,000-document sweep sample. For about 97% of the train queries, the
  candidates come from the teacher's ranking over a pool that does not
  contain the query's own article. Their teacher distribution is flatter
  than for a query whose article is present. That is fine for
  distillation, which uses no labels, but it differs from the test
  situation.
* **Where the remaining train positives are.** Only 2,637 of the 10,000
  train positives are articles of the 200,000-article MLDR-en corpus at
  all. The other 7,363 are not in the searchable corpus; their full text
  is in `train.jsonl.gz` itself (`positive_passages`). So all 10,000 can be
  embedded, and most of them are articles that can never appear in an
  evaluation index. That is a clean training set: no overlap with the test
  corpus is possible.
* **Recommendation: embed all 9,745 missing train positives**
  (10,000 − 255 already embedded) as a training-only corpus that is never
  indexed. They have about 31.5M words (median 2,900 words per article),
  roughly 42M tokens. With one chunking setting (fixed chunks at the model
  window, `mean_tokw`) and the sweep's measured throughput, that is about
  3 min for bge-small, 15 min for e5, 50 min for bge-m3, 1.3 h for jina-v3
  and 1.7 h for qwen3: **about 4 GPU hours in all**. The training pool for
  MLDR-en then has about 28,000 documents: 10,000 train positives and about
  18,300 documents with no query (§4). Every one of the 10,000 training
  queries has its own article in the pool, which matches the test
  situation.
* **More documents or queries are not needed at first.**
  * Documents without a query: 18,300 is already 4.5 times the evaluated
    index and supplies all the random and hard negatives the candidate
    sets need. More would add little.
  * Queries: 10,000 is all of MLDR-en train and is within the proposal's
    range (5,000–20,000). B has only m × n parameters (about 98k at
    m = 128, n = 768), against 10,000 × 64 teacher targets.
  * Check: train on 1,000, 2,500, 5,000 and 10,000 queries and plot dev
    nDCG@10. If the curve is still rising at 10,000, add synthetic queries
    generated from pool documents (§4 rule applies).
  * Not worth it: the train file's ~115,000 unique hard-negative articles
    (about 270M words, roughly 40 GPU hours for the five models).
  * Mild imbalance: in the pool, about 35% of the documents are train
    positives, against 20% positives in the evaluated sample, and train
    positives are longer than average. This does not change the teacher
    targets. k-means, PCA and LDA-km are fitted on all pool documents as
    they are, and the report notes it.
* **Some teachers were trained on MLDR train.** The topic-subset sweep left
  train queries out for this reason (bge-m3 is the clear case). For anchor
  training this is not leakage, because the teacher is fixed and its
  rankings are the targets. But on these queries the teacher's rankings are
  sharper than on unseen queries, which can make T₀ calibration differ
  between models. T₀ is chosen on dev per model.
* **The train and test queries were written by the same LLM procedure**
  from passages of Wikipedia articles. This makes the train queries a good
  match for the test query distribution. It is not leakage: no test query,
  test positive or relevance label is used.
* Only query encoding is needed for the train queries. They are short, so
  this is cheap.

Synthetic queries (`samples/*/synthetic`) are an optional extra arm and
follow the same pool rule (§4).

# 4. Keeping test documents out of training

Yes, this can be enforced, and the plan enforces it in code.

**Mechanism.** One `TrainPool` per collection holds the doc ids that
training may touch. Spherical k-means initialisation, surrogate query
documents, synthetic-query target documents, candidates, hard negatives,
random negatives, PCA/LDA/int8 fitting and τ calibration all read only from
the pool, and each asserts this. The pool's hash is saved with the
transform, and a test checks that no excluded id appears in any cached
candidate set. After training, the whole corpus is compressed and indexed
as usual.

**Building the pool.**

* **MLDR-en**: corpus minus test positives minus dev positives. Each query
  has exactly one relevant document. The pool is the union of the
  sweep sample and the topic subsets (19,218 documents) minus all 943 test
  and dev positives, about 18,300 documents, plus the train positives once
  they are embedded (about 28,000 in all, §3). Qrels are used only to remove
  documents, never as training targets.
  Caveat: en positives are longer than distractors (median about 7,000 vs
  2,200 tokens), so the pool is biased toward short documents. This is
  documented, and the corpus-adaptive comparison shows its effect.
* **RCV1**: exclusion is not viable, because 4,051 of the 5,000 documents
  are relevant to at least one of the 89 topic queries. Instead the corpus
  is split at random into two folds. Anchors are trained on fold A, the
  whole corpus is indexed and evaluated, and then the folds are swapped and
  the two runs averaged. Anchors still see half of the relevant documents,
  so this is reported as *half-corpus*, not *held-out*.
* **Cranfield**: count the relevant documents first. Use exclusion if the
  pool keeps at least half of the 1,398 documents; otherwise use the fold
  split, as for RCV1.

**Training modes reported** (the mode is part of every result label):

| Mode | Training documents |
|---|---|
| `heldout` | pool = corpus minus test and dev relevant documents (MLDR, maybe Cranfield) |
| `halfcorpus` | random fold, 2-fold average (RCV1, Cranfield fallback) |
| `adaptive` | whole corpus (stated as corpus-adaptive, as the proposal requires) |

# 5. Experiment grid and selection

* **Arms** (m ∈ {32, 64, 128, 256}, with 128 first):

  | Arm | Representation | Search |
  |---|---|---|
  | A | original vector, full dimension | inner product (existing) |
  | B | sqrt-softmax, k-means anchors, untrained | inner product |
  | C | sqrt-softmax, KL-trained anchors | inner product |
  | C-rand | C with random initialisation | inner product |
  | D | centered linear Bz with C's trained B | Euclidean and cosine |
  | PCA-m | top m principal components | cosine |
  | LDA-nbr-m | discriminant directions, classes = training-query neighbourhoods (§6) | cosine |
  | LDA-km-m | discriminant directions, classes = k-means pseudo-classes (§6) | cosine |
  | int8 | full vector, 1 byte per dimension | inner product |
  | MRL-m | first m dimensions (qwen3 and jina-v3 only) | cosine |

  For bge-small (n = 384), m = 256 compresses only 1.5×. It is kept for
  the curve, and the report says so.
* **τ sweep**: τ ∈ {0.025, 0.05, 0.1, 0.2, 0.5} plus learnable τ, for both
  B and C, with centering on and off. D does not depend on τ and is drawn
  as a horizontal reference line. As τ grows, sqrt(softmax) approaches a
  linear function of the centered scores, so C should approach D. Any gap
  at small τ is what the softmax and square root contribute.
* **Selection**: τ, m, T_B, epoch and centering are chosen on dev
  retrieval: nDCG@10 for MLDR, surrogate neighbourhood recall@10 for RCV1
  and Cranfield. Test queries and test qrels are never used for selection.
  The chosen setting and the full grid are both reported.
* **Precision**: every arm is stored and searched in fp16 (see §1).
  Bytes per document are 2·m for the fp16 arms and n for int8. int8 of
  c(z) is an extra arm if time permits.

# 6. LDA arms

"LDA" means **linear discriminant analysis** (confirmed by VS on
2026-12-13). None of the English collections has class labels that are
both usable and allowed. RCV1's topic codes are its test queries,
Cranfield has none, and the MLDR-en topic-model labels give at most 88
dimensions. So the classes are constructed, in two ways, and both are
reported. Both use sklearn
`LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto")`, because
n is close to or larger than the number of members per class. Both are
fitted on the training pool only (§4).

* **LDA-nbr (main LDA arm): query-neighbourhood classes.** Each training
  query defines one class. Its members are the query vector and its top-k
  documents in the pool according to the teacher (k = 8, the same as the
  "top" part of the candidate sets). A document can be in the top-k of
  several queries; it is assigned only to the query that ranks it highest,
  so the classes are disjoint. LDA then finds directions that keep each
  query close to its own neighbours and far from other queries'
  neighbourhoods. That is a linear, closed-form version of the retrieval
  objective that C optimises, built from the same information: training
  queries plus teacher rankings, no relevance labels. If LDA-nbr matches C,
  the softmax, the square root and the gradient training add nothing.
  * Number of classes: one per training query (MLDR-en 10,000; Cranfield
    and RCV1 use document surrogates, so one per surrogate query). That is
    far more than m + 1, so every m up to n is possible.
  * Queries whose neighbourhood shrinks to a single member (all its top-k
    documents went to other queries) are dropped, because a one-member
    class adds no within-class scatter.
* **LDA-km (secondary): k-means pseudo-classes.** Spherical k-means of the
  pool with k = m + 1 (LDA gives at most k − 1 directions), and each cluster
  is a class. This works for every collection without any queries, but it
  is somewhat circular. It finds the directions that separate the k-means
  clusters, which is close to what the initial anchors (arm B) already
  encode. It serves as the purely unsupervised baseline.
  * Caveat: for MLDR-en (pool of about 18,300 documents, or about 28,000
    with the train positives, §3), m = 128 gives 140–220 documents per
    class. For Cranfield and RCV1 (pools of at most a few thousand
    documents) it gives only 10–25, so there the within-class covariance
    estimate depends heavily on shrinkage.
* **MLDR-en extra (optional)**: LDA with the unsupervised topic-model
  labels in `data/mldr/topics/en_topics.tsv` (89 subtopics), for
  m ∈ {32, 64} only.

# 7. Metrics and measurements

* **Quality** (existing `ir_metrics` and `scripts/sweep_metrics.py`):
  nDCG@10, MRR@10, R@1/5/10/100, P@10.
* **Neighbourhood preservation**, kept separate from relevance:
  |top-k original ∩ top-k compressed| / k for k = 10 and 100, reusing
  `retrieve/metrics.agreement`.
* **Main plot**: nDCG@10 against bytes per document, one curve per arm,
  per model and collection.
* **Performance**, measured with the existing `eval` latency path, with
  warm-up and GPU sync:
  * query encode time, transform time, search time and end-to-end time
    (mean, median, p95), plus throughput
  * peak RAM and GPU memory
  * offline training time and compression time
  * actual byte counts: packed matrix, anchor matrix (m × n × 4 B) and
    index overhead
* **Expected at this scale**: 4,000 × 768 × fp16 is about 6 MB, and search
  takes microseconds against milliseconds for the query encoder.
  Performance numbers are recorded as measured, and the report states that
  they cannot show a meaningful speedup here. Theoretical savings (for
  example 1M × 768 × fp16 = 1.54 GB against 1M × 128 × fp16 = 256 MB) are
  labelled as arithmetic, not measurements.
* **Jetson**: no device here. The plan delivers the deployment steps (a
  numpy-only `AnchorTransform`, saved `.npz`/`.json`, faiss-cpu or numpy
  index; energy via `tegrastats`). Measurements wait until it is run on a
  device.

# 8. Tests (`tests/test_anchors.py`)

* Output has exactly m coordinates; ‖c‖ = 1 ± 1e-5; probabilities sum to 1;
  no NaN or Inf at extreme τ (0.005) and with large score scale.
* Save → load reproduces `transform` bit for bit (fp32).
* On random data, ranking by inner product equals ranking by explicit
  2·arccos(Σ√(pq)).
* Query and document paths give identical c(z) for the same input vector.
* On a small synthetic dataset, KL loss falls and neighbourhood recall
  rises over a few epochs.
* `TrainPool`: no excluded id reaches k-means input, surrogate queries or
  cached candidates.
* The Euclidean augmentation for D reproduces the brute-force Euclidean
  ranking.
* PCA, LDA, int8 and MRL arms: shapes, bytes per document, save and load.

# 9. Collection size: known limitation

All runs use the existing sweep samples: MLDR-en 4,000,
RCV1 5,000 and Cranfield 1,398 documents. **Compressed representations can
lose more quality as the collection grows**, for three reasons. With more
documents, more near-neighbours compete, so finer resolution is needed. m
anchors fitted to a few thousand documents may not cover a larger corpus.
Memory and latency gains appear only at large N. So results on these
samples are not evidence for large-scale behaviour, and the report will say
so. To be examined later:

* the full MLDR-en corpus (200,000 articles, with topics already
  available), with anchors trained on a subset and applied to all of it
* the same-topic MLDR-en subsets (`cards/topics_mldr_en_20261212/`), which
  are a harder test at the same size, because documents compete with
  similar ones

# 10. Order of work

1. `anchors.py`, `compress.py` and the tests (about one day).
2. `anchor_train.py` with `TrainPool`, candidate caching and diagnostics.
   Smoke test on MLDR-en with e5 at m = 128 and τ = 0.1.
3. `eval --transform`, Euclidean augmentation, bytes-per-document
   reporting.
4. Embed the 9,745 missing MLDR-en train positives (training-only, never
   indexed) and encode the 10,000 train queries for the chosen models.
5. Full grid: 5 models × 3 collections × arms × m × τ × modes. Training is
   small (10k queries × 64 candidates), so the grid takes hours, not days,
   on the RTX 4060 Ti.
6. Results card (`cards/anchors_20261213/`), dashboard and a Blackboard
   summary.

# 11. Open points

* Confirm embedding all 9,745 missing MLDR-en train positives (about
  4 GPU hours for the five teacher models, §3).

Decided on 2026-12-13 (VS): LDA is linear discriminant analysis; fp16 is
the main precision; start from the already embedded MLDR documents;
English only (MLDR-en, Cranfield, RCV1), MLDR de and ar are out of scope.
