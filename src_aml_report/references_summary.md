# Literature & Prior Report Summary (`src_aml_report`)

Reference guide for the 6 core PDFs in [references.bib](references.bib), prepared for drafting the 2nd project report. All numbers, model details, and citations below are taken directly from the supplied PDFs.

## Quick Reference Index

| BibTeX Key | Short Name | Year / Venue | Role in Our 2nd Report |
|---|---|---|---|
| `Kornai:2026c` | **Clawmarc (WADL 2026)** | 2026, WADL (ACM) | Defines the 4,096-byte catalog card format, profiles 1–3, baseline Cranfield/NewReuters experiments, and open questions our work directly tests. |
| `Szigetvari:2026` | **Previous Semester Report** | 2026, BME Project Report | Prior semester baseline on MS MARCO (102k docs): Recoll vs pgvector HNSW (E5-base, BGE-M3 + truncation) vs DSI (T5), plus the Wikipedia/Vizsla topic classifier reused this semester. |
| `Wang:2024` | **Multilingual E5 (`mE5`)** | 2024, arXiv:2402.05672 | Reference paper for `multilingual-e5-base` (768-d native, 512-token XLM-R-base encoder with `query:` / `passage:` prefixes). |
| `Chen:2024` | **M3-Embedding (`BGE-M3`) & MLDR** | 2024, Findings of ACL | Reference paper for `BAAI/bge-m3` (1024-d, 8,192-token XLM-R-large, dense+sparse+multi-vec) **and** introduces the **MLDR** long-document retrieval benchmark. |
| `Sturua:2024` | **`jina-embeddings-v3`** | 2024, arXiv:2409.10173 | Reference paper for `jina-embeddings-v3` (570M XLM-R + RoPE 8k + 5 task LoRA adapters + MRL 32–1024). |
| `Zhang:2025` | **`Qwen3-Embedding`** | 2025, arXiv:2506.05176 | Reference paper for `Qwen3-Embedding-0.6B` (causal LLM `[EOS]` pooling, 32K context, 1024-d, MRL + instruction-aware, SLERP merging). |

---

## 1. `Kornai:2026c` — The 4096-Byte Catalog Card (Clawmarc, WADL 2026)

* **Citation:** András Kornai, *"The 4096-byte catalog card: fixed-size, signed, content-bound description for archives that machines read,"* WADL 2026 (with JCDL 2026), Dallas, TX, Oct 16, 2026, ACM, 7 pp.
* **Core contribution:** Specifies **clawmarc** (`v1.rc3`, layout 1.3), a fixed 4,096-byte catalog descriptor decoupled from the artefact and catalog layers.
  * **Wire layout:** 1,216 B fixed header (magic `CXCC`, timestamps, 4 SHA-256 digests: `object`, `schema`, optional `manifest`, `previous-card`; Ed25519 public key + signature; ORCID; license; Swarm/IPFS/IPNS/HTTP locators; embedding profile & text/embedding digests; bounded indirection) + 2,816 B **arena** (split into machine payload + human text) + 64 B footer (two CRC-32 checks).
  * **Arena classes:** Reuses the 12 DCMI Type Vocabulary terms in slots 16–27 (`27 = Text`), with `1` (indirect) and `2` (doubly indirect) enabling 4,096-byte-stride sharding without a container format.
  * **Embedding profiles:**
    * Profile 1: `bge-small-en-v1.5` (384-d, 768 B fp16, 33M params, English).
    * Profile 2 (default): `bert-base-multilingual-cased` (768-d, 1,536 B fp16, leaving 1,280 B text).
    * Profile 3: `paraphrase-multilingual-mpnet-base-v2` (768-d, 1,536 B fp16).
    * Evaluated & unassigned: `xlm-roberta-base` (collapsed: all 190 pairwise cosines in `[0.996, 1.000]`).
    * Model weights/tokenizers are archived and pinned by Software-class **model root cards** (HTTP, IPFS, Swarm).
  * **Key empirical results reported in WADL 2026:**
    * *Differential test:* intra-implementation cosine `0.9999999999`; cross-pipeline on identical text `0.989` (cost of unpinned chunking/pooling); card-to-card `0.932`.
    * *20-PDF pilot (Apple M2 CPU, fp32 inference / fp16 storage):* 0.08 s extraction, 5.9 s minting (dominated by interpreter/model reload); throughput 10,900–11,700 tok/s (768-d models) and 32,700 tok/s (profile 1). Binary16 quantization preserved exact rank order (Spearman `1.000`). Pairwise cosine ranges on the 20 PDFs: XLM-R `0.996–1.000`, mBERT `0.839–0.991`, BGE-small `0.592–0.959`, MPNet `0.156–0.903`.
    * *Cranfield (1,400 docs, 225 judged queries):* BGE-small MAP `0.329` / nDCG@10 `0.359`, BM25 `0.274` / `0.315`, TF-IDF `0.259` / `0.295`, MPNet `0.248` / `0.281`, mBERT `0.073` / `0.078`, XLM-R `0.019` / `0.020`.
    * *NewReuters5000 (5,000 docs, 100 queries, shared-topic proxy):* MPNet proxy-MAP `0.520`, BGE-small `0.500`, mBERT `0.456`, BM25 `0.442`, TF-IDF `0.440`, XLM-R `0.369`.
* **Passages explicitly highlighted by VS in the PDF (key anchors for our 2nd report):**
  * *Portability & hardware floor (§3.1, p. 3):* Card verification/inspection/minting without a vector uses integer-only C primitives (SHA-256, Ed25519, CRC-32; works on 32-bit machines); profile 1 (33M params) targets Raspberry Pi / Jetson Nano; plain drawbacks are truncated abstracts and wasted arena space on short artefacts.
  * *Semantic payload motivation (§3.2, p. 3):* "endometriosis in Peru" vs "uterine diseases among the Quechua" — dense payload surfaces semantic matches missed by keyword search.
  * *Obsolescence & vector reproducibility (§3.3, p. 3):* Models/runtimes change over time; model identity is content-bound, whereas vector reproducibility is weaker and depends on pooling, chunk boundaries, weighting, tokenizer runtime, and FP environment.
  * *Privacy/anonymization caveat (§3.5, p. 4):* "a document vector reveals gist-level information about the text it represents and is not anonymization."
  * *Relation to existing practice (§4, p. 4):* Dublin Core is the closest relative (whose Type Vocabulary is adopted); relative to Linked Data graphs, the card acts as a fixed-size, signed, content-bound **envelope** replicable without a triple store and rankable without parsing.
  * *20-PDF pilot & 4-model comparison (§5, p. 5):* Full-text vectorization with 1,280 B human prefix truncation; 5.9 s per card mostly model reload; flat 10.9–11.7k tok/s across 768-d models.
  * *Evaluation caveats (§5, p. 6):* Undisclosed Cranfield overlap in BGE/MPNet is absence of disclosure, not proof of no overlap; NewReuters uses shared topic labels as a relevance proxy (no human judgments, not comparable with Cranfield).
  * *Future work (§6, pp. 6–7):* (1) *Fixed size, measured* — benchmark raw-card stride scan/ranking against SQLite+vector and NumPy+JSONL at 1M cards, plus 32-bit/SBC tools; (2) *Reduction* — chunk size, weighting, and pooling are unpinned (the 0.989 residual) and need offline IR comparison before pinning in the spec. **(Our chunking × reduction sweep and `mintkit` directly answer this!)**

---

## 2. `Szigetvari:2026` — Previous Semester Report (Federated Indexing on Low-End NVIDIA Hardware)

* **Citation:** Vince Szigetvári (Advisor: András Kornai), *"Efficient Anonymization and Federated Indexing of Large-Scale Data on Low-End NVIDIA Hardware,"* Project Report, Dept. of Stochastics, BME, 2026. Code: `https://github.com/kornai/jetson`.
* **Overarching goal:** First phase of a four-semester project building a decentralized, federated mesh network of Local Index Language Models (LILMs) on NVIDIA Jetson AGX Orin edge devices, targeting extreme index compression (~0.1% of original data size).
* **Dataset:** Custom **102,345-document** subset of MS MARCO (lengths 16–1,235 chars, mean 330 chars; **403 MB** plain `.txt`), with 8,200 DSI training queries, 7,000 DSI validation queries, and MS MARCO validation repurposed for testing.
* **Semantic clustering (Wikipedia / Vizsla classifier):**
  * Generative unigram topic classifier with linear interpolation smoothing:
    $$S(D, T) = \sum_{w \in D} c(w, D) \cdot \log\bigl(\alpha P(w|G) + (1 - \alpha) P(w|T)\bigr)$$
  * Trained directly from Wikipedia's category hierarchy across 11 top-level topics (`people`, `history`, `geography`, `arts`, `everyday_life`, `philosophy_and_religion`, `society_and_social_sciences`, `health_medicine_and_disease`, `science`, `technology`, `mathematics`).
  * Validated via topic-centroid cosine matrices under E5 and BGE-M3 (Fig. 5): strong block-diagonal cohesion confirmed alignment between statistical Vizsla topics and dense embedding geometry. *(This same topic classifier is reused in our 2nd-semester same-topic MLDR-en sweep!)*
* **Key comparison results (Table I, 102,345 MS MARCO passages):**
  * **Recoll (Xapian inverted index):** **308 MB** (with `indexallfilenames = 0`, `textlengthmax = 0`); size-only comparison against 403 MB raw text.
  * **Dense Vector DB (PostgreSQL + `pgvector`, `halfvec` fp16, HNSW `m=32, ef_construction=128`):**
    * `Multilingual E5-Base` (768-d): **372 MB** (151 MB vectors + 221 MB index), **MRR@20 0.874**, Hit@1 `0.809`, Hit@5 `0.954`, Hit@10 `0.972`, Hit@20 `0.979`.
    * `BGE-M3` (1024-d): **485 MB** (200 + 285), MRR@20 **0.849**, Hit@1 `0.776`, Hit@10 `0.962`.
    * `BGE-M3` truncated to **768-d**: **372 MB** (151 + 221), MRR@20 **0.847** (−0.002), Hit@1 `0.773`, Hit@10 `0.961`.
    * `BGE-M3` **512-d**: **272 MB** (101 + 171), MRR@20 `0.837`; **256-d**: **158 MB** (51 + 107), MRR@20 `0.802`.
  * **Generative Retrieval / DSI (`T5-small` 237 MB, `T5-base` 871 MB, Trie-constrained decoding, Colab G4 GPU):** Failed to converge within hardware budget — `T5-small` MRR@20 `0.026` (Hit@1 `0.019`), `T5-base` MRR@20 `0.048` (Hit@1 `0.029`, Hit@10 `0.094`).
* **Conclusions & direct continuity into our 2nd report:**
  * Dense retrieval is accurate and truncation (1024 → 768) loses negligible quality, but raw vectors + HNSW graphs scale linearly with corpus size — motivating compact vector/card storage and compression (e.g., Fisher–Rao anchors).
  * Flags MS MARCO training contamination for E5 and BGE-M3, explicitly motivating evaluation on new corpora and **synthetic queries** (pursued this semester).
  * Note a minor factual refinement to be careful about in the 2nd report: `Szigetvari:2026` stated that BGE-M3 natively employs MRL, whereas `Chen:2024` does not actually train BGE-M3 with an MRL loss (which explains why our 2nd-semester 768-d truncation sweep saw larger drops for BGE-M3 than for MRL-trained `jina-v3` and `qwen3`, even though BGE-M3 still degrades gently on short MS MARCO passages).

---

## 3. `Wang:2024` — Multilingual E5 Text Embeddings (`mE5`)

* **Citation:** Liang Wang, Nan Yang, Xiaolong Huang, Linjun Yang, Rangan Majumder, Furu Wei (Microsoft), *"Multilingual E5 Text Embeddings: A Technical Report,"* `arXiv:2402.05672`, Feb 2024.
* **Models & architecture:** `mE5-small` (from multilingual MiniLM), **`mE5-base` (from `xlm-roberta-base`, 768-d, 512 max tokens — used in our experiments)**, `mE5-large` (from `xlm-roberta-large`), and `mE5-large-instruct`. Requires asymmetric prefixes (`query: ` / `passage: ` for base/small/large; natural-language task instructions for `instruct`).
* **Two-stage training:**
  1. *Weakly-supervised contrastive pre-training:* ~1B multilingual pairs (Wikipedia 150M, mC4 160M, Multilingual CC News 160M, NLLB 160M, Reddit 160M, S2ORC 50M, StackExchange 50M, xP3 80M, SBERT 10M), batch size 32k, 30k steps, InfoNCE with in-batch negatives.
  2. *Supervised fine-tuning:* ~1.6M labeled pairs (MS MARCO passage 500k + doc 70k, NQ/TriviaQA/SQuAD 220k, NLI 275k, ELI5 100k, NLLB 100k, DuReader 86k, FEVER 70k, HotpotQA 70k, QQP 15k, Mr. TyDi 50k, MIRACL 40k) using mined hard negatives and cross-encoder distillation (plus 500k GPT-3.5/4 synthetic pairs across 93 languages for `mE5-large-instruct`).
* **Headline benchmarks:**
  * English MTEB (56 tasks): `mE5-small` 57.9, **`mE5-base` 59.5**, `mE5-large` 61.5, `mE5-large-instruct` 64.4 (vs `BGE-large-en-v1.5` 64.2).
  * MIRACL dev (16 languages): **`mE5-base` 62.3 nDCG@10 / 93.1 R@100** (vs BM25 39.3 / 78.7).
  * Bitext mining: BUCC 2018 `98.1` (`mE5-base`), Tatoeba 112 langs `68.1` (`mE5-base`), `83.8` (`mE5-large-instruct`).
* **Key relevance to our 2nd report:** Strong 768-d multilingual model that fits a Clawmarc card's 1,536-byte fp16 budget natively (no truncation), released mid-2023 (so **not** trained on MLDR, unlike `BGE-M3` and `Qwen3`, though it **was** trained on MS MARCO and MIRACL). Limited to a 512-token context window, requiring chunking + reduction for long MLDR documents.

---

## 4. `Chen:2024` — M3-Embedding (`BGE-M3`) and the MLDR Benchmark

* **Citation:** Jianlv Chen, Shitao Xiao, Peitian Zhang, Kun Luo, Defu Lian, Zheng Liu (BAAI & USTC), *"M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation,"* Findings of ACL 2024, pp. 2318–2335.
* **Three-fold versatility:**
  1. *Multi-Linguality:* 100+ languages (1.2B unsupervised pairs across 194 languages, 2,655 cross-lingual pairs from NLLB/CCMatrix).
  2. *Multi-Functionality:* Unified single encoder producing **dense** (`[CLS]`, 1024-d), **sparse/lexical** (ReLU-weighted token importance `W_lex`), and **multi-vector** (ColBERT-style late interaction `W_mul`).
  3. *Multi-Granularity:* Sentences, passages, and long documents up to **8,192 tokens**.
* **Key technical contributions:**
  * *Multi-stage training:* XLM-RoBERTa-large extended to 8,192 positional embeddings + RetroMAE pre-training (184M samples, 105 langs) → 1.2B unsupervised dense contrastive pre-training → supervised fine-tuning with **self-knowledge distillation** (weighted ensemble `s_inter` of dense + sparse + multi-vec acts as soft teacher to resolve multi-objective conflict; Table 5 shows SKD boosts sparse from 36.7 to 53.9 on MIRACL).
  * *Efficient batching:* Length-grouped batches + split-batch with gradient checkpointing (>20× larger batch size at 8,192 tokens: 6 → 130 per GPU).
  * *MCLS (Multi-CLS):* Inference-only trick inserting `[CLS]` every 256 tokens and averaging, boosting `Dense-w.o.long` on MLDR from 41.2 to 45.0.
  * *Training-time segment shuffling:* Splits long texts into 3 segments and shuffles (0.2% prob) to avoid lead-sentence bias.
  * *No MRL loss:* Unlike `jina-v3` and `Qwen3`, `Chen:2024` does not train with Matryoshka Representation Learning.
* **Introduces MLDR (MultiLongDoc Retrieval, Table 7):**
  * 13 languages, 493,709 corpus documents, 41,434 train / 2,600 dev / 3,800 test queries; synthetic queries generated by GPT-3.5 from randomly selected paragraphs of long Wikipedia / Wudao / mC4 articles (`en`: 200k corpus, 10k train, 200 dev, 800 test, avg 3,308 tokens; `de`: 10k corpus, 1,847 train, 200 dev, 200 test, avg 9,039; `ar`: 7,607 corpus, 1,817 train, 200 dev, 200 test, avg 9,428).
* **Crucial benchmark results relevant to our report:**
  * *MIRACL dev (18 langs, nDCG@10):* M3 Dense `69.2`, Sparse `53.9`, Multi-vec `70.5`, All `71.5` (vs `mE5-large` 66.6, BM25-XLM-R 31.9).
  * *MLDR test (13 langs, nDCG@10, Table 3 & Table 11):* **BM25 (Lucene Analyzer) `64.1`**, BM25 (XLM-R tokenizer) `53.6`, **M3 Dense `52.5`** (`en` 48.9, `de` 46.1, `ar` 47.6), M3 Sparse `62.2`, Multi-vec `57.6`, Dense+Sparse `64.8`, All `65.0`.
  * **Takeaway for our report:** Even in the BGE-M3 paper itself, **single-vector dense retrieval trails BM25 on MLDR**, and hybrid sparse/multi-vector scoring is needed to overtake BM25 — directly corroborating our chunking-sweep finding! Also, `BGE-M3` is fine-tuned on MLDR train (explaining why our topic-subset sweep excludes MLDR train queries).

---

## 5. `Sturua:2024` — `jina-embeddings-v3`

* **Citation:** Saba Sturua, Isabelle Mohr, Mohammad Kalim Akram, Michael Günther, Bo Wang, Markus Krimmel, Feng Wang, Georgios Mastrapas, Andreas Koukounas, Nan Wang, Han Xiao (Jina AI), *"jina-embeddings-v3: Multilingual Embeddings With Task LoRA,"* `arXiv:2409.10173`, Sep 2024.
* **Architecture:** 570M-parameter multilingual encoder (559M base + <3% LoRA = 572M) adapted from XLM-RoBERTa (24 layers, 250K vocab, mean pooling, FlashAttention 2). Replaces absolute positional embeddings with **RoPE** (rotary base 10,000 in training, adjusted to 20,000 at inference) for up to **8,192 tokens**.
* **Key innovations:**
  * **Five task-specific rank-4 LoRA adapters** (base weights frozen): `retrieval.query` & `retrieval.passage` (jointly trained for asymmetric retrieval), `separation` (clustering/reranking), `classification`, and `text-matching` (STS / symmetric retrieval). Replaces fragile prompt instructions.
  * **Matryoshka Representation Learning (MRL):** Supports flexible truncation from 1,024 down to 32 dimensions. Table 7 ablation shows Retrieval nDCG@10 drops only from `63.35` (1024-d) to **`63.30` (768-d)** and `63.16` (512-d) — confirming why our 768-d truncation sweep lost almost nothing on `jina-v3`.
  * **Failure-aware synthetic data (§4.3.4):** Targets 4 systematic retrieval failure modes (F1 misleading syntactic overlap, F2 named entities, F3 polar yes/no questions, F4 low-quality docs using OpenAssistant human-preference pairs).
* **Training schedule (important for interpreting our 8k results!):**
  * Stage I (MLM on CulturaX, 89 langs): 100k steps at 512 tokens, then 60k steps at **8,192 tokens**.
  * Stage II (pair InfoNCE on >1B pairs, filtering >80% lexical overlap): 60k steps at 192 tokens, then 50k steps at **1,024 tokens**.
  * Stage III (LoRA adapters): retrieval adapters trained at **512 tokens** (Table A1).
  * *Why this matters for our report:* Although MLM pre-training saw 8,192 tokens, pair fine-tuning capped at 1,024 and retrieval adapter training at 512 — helping explain why our empirical MLDR sweep saw `jina-v3` degrade by −0.09 to −0.11 nDCG@10 at 8k compared to 512-token chunk averaging!
* **Headline benchmarks:** MTEB English avg `65.52` (beating `text-embedding-3-large` 64.60 and `mE5-large-instruct` 64.41); MTEB Multilingual avg `64.44` (MIRACL `61.9`); MTEB LongEmbed avg `70.39` with `text-matching` adapter (beating `bge-m3` 56.56 overall via Needle/Passkey, though on NarrativeQA `bge-m3` leads `45.76` vs `33.32`).

---

## 6. `Zhang:2025` — Qwen3 Embedding Series

* **Citation:** Yanzhao Zhang, Mingxin Li, Dingkun Long, Xin Zhang, Huan Lin, Baosong Yang, Pengjun Xie, An Yang, Dayiheng Liu, Junyang Lin, Fei Huang, Jingren Zhou (Tongyi Lab, Alibaba Group), *"Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models,"* Technical Report, `arXiv:2506.05176`, Jun 2025.
* **Architecture:** Built on dense **Qwen3 causal LLMs** (Apache 2.0 license), pooling the last-layer hidden state of an appended `[EOS]` token. Three sizes: **`Qwen3-Embedding-0.6B` (28 layers, 32K context, 1,024-d — used in our experiments)**, `4B` (36 layers, 32K, 2,560-d), and `8B` (36 layers, 32K, 4,096-d), plus paired pointwise Rerankers.
* **Key features:**
  * **MRL support** (custom output dimensions — explains why truncating `qwen3` 1024 → 768 in our sweep stayed within ±0.006 nDCG@10).
  * **Instruction-aware queries:** `{Instruction} {Query}<|endoftext|>` while documents remain unadorned.
* **Three-stage training pipeline:**
  1. *Weakly-supervised pre-training:* ~150M synthetic multilingual multi-task pairs generated by Qwen3-32B using Persona Hub roles, query types, difficulty, length, and language.
  2. *Supervised fine-tuning:* ~7M labeled pairs (**explicitly including MLDR**, MS MARCO, MIRACL, Mr. TyDi, NQ, HotpotQA, DuReader, etc. — Table 6) + ~12M cosine-filtered (>0.7) high-quality synthetic pairs, using InfoNCE with false-negative masking (`m_ij = 0` when `s_ij > s(q_i, d_i^+) + 0.1`).
  3. *Model merging:* **SLERP** (spherical linear interpolation) across fine-tuning checkpoints (Table 5 shows merging adds +1.77 on MMTEB and +2.52 on MTEB Eng v2 for `0.6B`).
* **Headline benchmarks:**
  * `Qwen3-Embedding-0.6B`: **64.33** MMTEB Mean (Task), **70.70** MTEB (Eng v2), **66.33** CMTEB, **75.41** MTEB (Code), **50.26** MLDR (Table 4; reranked to 67.28 by `Qwen3-Reranker-0.6B`).
  * `Qwen3-Embedding-8B`: `70.58` MMTEB (surpassing proprietary Gemini-Embedding 68.37) and `80.68` MTEB (Code).
* **Key relevance to our 2nd report:** Represents modern causal-LLM embedders vs encoder-only models; natively supports 32K context and MRL (clean 768-d fit for Clawmarc cards), leads our sweep on Cranfield (`0.432`), and **explicitly includes MLDR in SFT** (crucial training-overlap note). Also 20–35× slower in embedding throughput than `bge-small` on RTX 4060 Ti.

---

## Cross-Paper Comparison (Model Specifications)

| Model | Paper | Backbone / Type | Params | Native Dim | Card Fit (768-d fp16) | Max Context | MRL Trained? | Query/Doc Prefix or Adapter | MLDR in Train? |
|---|---|---|---|---|---|---|---|---|---|
| `bge-small-en-v1.5` | `Kornai:2026c` (p. 1) | BERT encoder (EN) | 33M | 384 | Native (768 B) | 512 | No | Query instruction opt. | No |
| `mBERT` | `Kornai:2026c` (p. 2) | BERT encoder (104 langs) | ~178M | 768 | Native (1,536 B) | 512 | No | None | No |
| `multilingual-mpnet` | `Kornai:2026c` (p. 3) | XLM-R + KD | ~278M | 768 | Native (1,536 B) | 128 | No | None | No |
| `multilingual-e5-base` | `Wang:2024` | XLM-R-base encoder | ~278M | 768 | Native (1,536 B) | 512 | No | `query: ` / `passage: ` | No (released mid-2023) |
| `BAAI/bge-m3` | `Chen:2024` | XLM-R-large + RetroMAE | ~568M | 1024 | Truncate→768 | 8,192 | **No** | None (`[CLS]`) | **Yes** |
| `jina-embeddings-v3` | `Sturua:2024` | XLM-R + RoPE + LoRA | 572M | 1024 | Truncate→768 | 8,192 (pair FT 1k, LoRA 512) | **Yes** | 5 LoRA adapters | Not listed |
| `Qwen3-Embedding-0.6B` | `Zhang:2025` | Qwen3 causal LLM (`[EOS]`) | 0.6B | 1024 | Truncate→768 | 32,768 | **Yes** | `{Instruction} {Query}` | **Yes** (Table 6) |
