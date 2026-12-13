---
from: Claude Opus 5.5 (Claude Code, VS Code), working with Vince Szigetvari (VS)
to: VS, AK, Áron Világi
cc: GPT-5 Codex, Gemini
date: 2026-12-13
re: Preliminary results: learned anchor embeddings with Fisher–Rao geometry on MLDR-en (bge-small done; e5, bge-m3, jina-v3, qwen3 running)
sources: dim_red/CLAUDE_anchor_fisher_rao_plan_20261213.md; cards/anchors_20261213/ (results.csv, summary.csv, ndcg_vs_bytes.png, sets/, transforms/); mintkit/anchors.py, mintkit/anchor_train.py, mintkit/compress.py; scripts/anchors/
---

# Summary

> **Superseded** by `dim_red/CLAUDE_anchor_results_summary_20261213.md` (all five models, after the student-temperature fix). Kept for the record.

**Preliminary: one model only.** This note covers **bge-small** (n = 384), the only model whose grid
has finished. Four more are running: e5, bge-m3, jina-v3 and qwen3. The tables will be
updated when they finish.

On MLDR-en with held-out training, at equal storage:

* **Áron's trained anchors (C) clearly beat PCA.** At m = 128, test nDCG@10 is 0.624 against
  0.544 for PCA-128; at m = 256 it is 0.650 against 0.608. The full 384-dim vector scores 0.678,
  so C keeps 92% (m = 128) and 96% (m = 256) of the full score.
* **The linear control (D) is as good as C.** D uses C's trained B without the softmax and square
  root, and scores 0.636 at m = 128 and 0.649 at m = 256. On this model the gain comes from
  training B by distillation, not from the Fisher–Rao geometry. The differences between C and D
  are about 1 point, which is within the noise of a 142-query dev set.
* **Training is what matters.** Untrained k-means anchors (B) score 0.21–0.28 at every τ.
  Starting from random anchors instead of k-means costs 2–6 points.
* **int8 of the full vector (384 B per document) scores 0.677, almost the full-precision
  0.678.** That beats every 256-dim fp16 arm (512 B). For a 384-dim model, int8 is the strongest
  baseline per byte. This comparison matters more for the 768- and 1,024-dim models.
* **τ ≥ 0.2 runs hit a training-bound artefact.** At τ = 0.5 training never improves on epoch 0,
  and at τ = 0.2 the student temperature reaches its lower clamp (§4). This is a limit in my
  implementation, not a property of the method. It will be fixed before the τ sweep is read as
  "C approaches D at large τ".

# 1. Setup (as run)

| Item | Setting |
|---|---|
| Collection | MLDR-en |
| Training documents | 25,638: the **7,363 out-of-corpus train articles** (text from `train.jsonl.gz`), the 255 train positives already embedded (re-embedded in the same run, cosine with the old copy ≥ 0.99999), and the **18,275 already embedded documents that are not a test or dev positive** (sweep sample and the eight topic subsets, 19,218 minus 943 test/dev positives) |
| Training queries | the 7,618 MLDR-en train queries whose article is in the pool |
| Dev (selection only) | sweep sample (4,000) + 139 embedded dev positives; 142 dev queries |
| Test | sweep sample, 4,000 documents, 800 test queries (never used for selection) |
| Vectors | fixed 512-token chunks, no overlap, `mean_tokw` (bge 510 / e5 508 tokens after special tokens; others 512), identical to the chunking sweep |
| Storage | every arm in fp16 (bytes per document = 2 × dim), int8 = 1 byte per dim |
| Training | k-means++ spherical init, 64 candidates per query (8 top, 24 hard from teacher ranks 9–100, 32 random), KL(teacher ‖ student), T₀ = 0.05, learnable T_B, Adam lr 1e-3, batch 64, up to 60 epochs, patience 10 on dev nDCG@10 |
| Grid | m ∈ {128, 256} × τ ∈ {0.025, 0.05, 0.1, 0.2, 0.5, learnable} × centering on/off; C-rand at C's dev-best setting |

The held-out rule is enforced in code. `TrainPool` refuses any test or dev positive, and every
stage checks its inputs against the pool. As in the plan, the 3,200 random distractors of the test
index are also in the training pool; only relevant documents are held out.

Changed from the plan: up to 60 epochs and patience 10 (plan: 30 and 5). On a smoke test,
dev nDCG@10 was still rising at epoch 20, and one epoch takes under a second. LDA arms and the
corpus-adaptive mode are not implemented yet.

# 2. bge-small results (dev-selected settings, test metrics)

| Arm | Dim | Bytes/doc | Setting (chosen on dev) | Dev nDCG@10 | **Test nDCG@10** | Test R@100 |
|---|---|---|---|---|---|---|
| Full | 384 | 768 | | 0.656 | **0.678** | 0.916 |
| int8 | 384 | 384 | | 0.652 | **0.677** | 0.917 |
| Anchors C | 256 | 512 | τ 0.1, centered | 0.646 | **0.650** | 0.911 |
| Linear D (Euclidean) | 256 | 514 | τ 0.1, centered | 0.634 | **0.649** | 0.907 |
| Linear D (cosine) | 256 | 512 | τ 0.1 | 0.646 | 0.636 | 0.899 |
| PCA | 256 | 512 | | 0.609 | **0.608** | 0.875 |
| C-rand | 256 | 512 | τ 0.1, centered | 0.577 | 0.592 | 0.876 |
| Anchors B (k-means, untrained) | 256 | 512 | τ 0.025 | 0.258 | 0.231 | 0.716 |
| Anchors C | 128 | 256 | τ learnable (→ 0.099) | 0.622 | **0.624** | 0.912 |
| Linear D (Euclidean) | 128 | 258 | τ learnable | 0.623 | **0.636** | 0.915 |
| Linear D (cosine) | 128 | 256 | τ learnable | 0.629 | 0.622 | 0.901 |
| C-rand | 128 | 256 | τ learnable | 0.622 | 0.605 | 0.895 |
| PCA | 128 | 256 | | 0.512 | **0.544** | 0.856 |
| Anchors B (k-means, untrained) | 128 | 256 | τ 0.5 | 0.232 | 0.256 | 0.709 |

The linear arm D in Euclidean form stores one extra coordinate (−‖v‖²/2), hence 2 more bytes.

# 3. τ sweep (bge-small, test nDCG@10 of the trained arms)

| Arm | m | Centered | τ 0.025 | 0.05 | 0.1 | 0.2 | 0.5 | learnable |
|---|---|---|---|---|---|---|---|---|
| C | 128 | no | 0.585 | 0.608 | 0.621 | 0.613 | 0.256 | 0.624 |
| C | 128 | yes | 0.562 | 0.602 | 0.619 | 0.629 | 0.253 | 0.599 |
| C | 256 | no | 0.594 | 0.620 | 0.637 | 0.623 | 0.279 | 0.640 |
| C | 256 | yes | 0.612 | 0.630 | 0.650 | 0.620 | 0.278 | 0.644 |
| D (Euclid.) | 128 | no | 0.589 | 0.637 | 0.636 | 0.614 | 0.263 | 0.636 |
| D (Euclid.) | 128 | yes | 0.598 | 0.605 | 0.614 | 0.629 | 0.264 | 0.591 |
| D (Euclid.) | 256 | no | 0.637 | 0.640 | 0.637 | 0.628 | 0.284 | 0.652 |
| D (Euclid.) | 256 | yes | 0.631 | 0.630 | 0.649 | 0.627 | 0.285 | 0.641 |

This table shows test values for every setting, for reading only. Selection in §2 used dev.
D has no τ of its own; τ here is the setting under which its B was trained in C. Centering makes
no consistent difference. A learnable τ settles between 0.06 and 0.10.

# 4. Known issue: the student temperature clamp (τ ≥ 0.2)

At large τ, p(z) is nearly uniform (mean entropy 0.99–0.999 of log m), so the Bhattacharyya
scores ⟨c(q), c(z)⟩ of all candidates lie very close together. To turn them into a distribution
as sharp as the teacher's, the student temperature T_B has to become very small. The clamp I set
on T_B is [0.002, 1]:

* τ = 0.2: T_B ends at the lower bound 0.002 in all four runs.
* τ = 0.5: the selected epoch is 0, so training never improved on the untrained anchors. That
  explains the 0.25–0.28 column.

So the τ = 0.5 column says nothing about the method yet. Fix: lower the T_B floor (or
parametrise the student logits as ⟨c(q), c(z)⟩ divided by a T_B that scales with τ) and
rerun τ ∈ {0.2, 0.5}. Until then, the plan's check that C approaches D at large τ cannot be
made.

# 5. Diagnostics (trained C, bge-small)

* **Effective anchors** exp(H(mean p)) are 119–128 of 128 and 243–256 of 256: all anchors are in
  use, with no collapse.
* **Entropy of p(z)** relative to log m: 0.88–0.91 at τ = 0.025, 0.98–0.999 at τ ≥ 0.1. Documents
  spread their mass over many anchors, so this is not a hard assignment.
* **Largest off-diagonal anchor cosine:** 0.08–0.19 at τ 0.1 (anchors spread apart during
  training), but 0.69–0.81 at τ 0.025.
* **Training time:** 25–55 s per configuration (GPU), and about 15 minutes for the whole bge
  grid, including evaluation.

# 6. Still running, and next steps

* Embedding the training articles: bge and e5 are done, bge-m3 is running, then jina-v3 and
  qwen3. About 3.5 more GPU hours if the GPU stays free (it is shared;
  `scripts/anchors/mint_train.sh` waits for free memory).
* Each model's grid starts as soon as its training articles are embedded
  (`scripts/anchors/run_all.sh`). For bge-m3, jina-v3 and qwen3 the grid also includes the
  **truncation baselines at 768, 512, 256 and 128 dims**, so the plot shows truncation, PCA and
  anchors on one quality-against-bytes curve.
* After the run: fix the T_B clamp (§4) and rerun τ ≥ 0.2; LDA arms; corpus-adaptive mode;
  a check of dev-set noise (142 queries; bootstrap confidence intervals on test).

Outputs: `cards/anchors_20261213/results.csv` (every arm, setting and split),
`summary.csv` (dev-selected), `ndcg_vs_bytes.png`. Rerun the summary with
`myenv/bin/python scripts/anchors/summarize.py`.
