---
from: Claude Opus 5.5 (Claude Code, VS Code), working with Vince Szigetvari (VS)
to: VS, AK, Áron Világi
cc: GPT-5 Codex, Gemini
date: 2026-12-13
re: Plan: follow-up experiments for the anchor compression study (bootstrap CIs, PCA-initialised trained projection, longer training)
status: approved by VS on 2026-12-13 (all three; the longer cap only for the best settings); done 2026-12-13, results in dim_red/CLAUDE_anchor_results_summary_20261213.md §7
sources: dim_red/CLAUDE_anchor_results_summary_20261213.md; cards/anchors_20261213/
---

# Why

The results summary leaves three open questions:

1. Which of the gaps in the tables are real? Many are 0.005–0.02 on 800 test queries, and the
   142-query dev set is a noisy selector.
2. Is a trained projection better than PCA, measured cleanly? The current linear control (D)
   reuses the matrix learned by the anchor objective (C), and that matrix starts from k-means,
   far below PCA (0.18–0.40 untrained). No arm starts at PCA and is trained from there.
3. Were the anchors on jina-v3 and qwen3 simply undertrained? 11 of 24 jina-v3 runs and 7 of 24
   qwen3 runs ended at the 60-epoch cap without early stopping.

Three experiments, one per question. All reuse the held-out pool, the training queries, the
cached candidates, T₀ = 0.05 and the dev/test splits of the main run unchanged.

# E1. Paired bootstrap confidence intervals (all five models)

**What.** Recompute per-query test nDCG@10 for every dev-selected arm in `summary.csv` (loading
the saved transforms; PCA and int8 refitted on the pool, which is deterministic), then resample
the 800 test queries with replacement 10,000 times. For a pair of arms, each resample uses the
same queries for both, so the interval for the difference is much tighter than the two separate
intervals would suggest.

**Reported** (95% percentile intervals, per model and dim):

| Comparison | Question |
|---|---|
| D − max(PCA, truncation) | does training beat the best untrained baseline? |
| C − D | does the Fisher–Rao geometry help? |
| C − C(random init) | does k-means initialisation matter? |
| int8 − full | is int8 free? |
| E2 arm − PCA | (after E2) does training on top of PCA help? |

**Check.** The recomputed means must equal the values in `results.csv` to 1e-6 before any
interval is reported.

**Output.** `cards/anchors_20261213/bootstrap.csv`; a CI column in the results summary.
**Cost.** CPU only, minutes.

# E2. Trained linear projection, initialised at PCA (all five models)

**What.** A new arm, `linear-pca`: v(z) = W(z − μ), scored by cosine, exactly like the PCA arm.
W starts at the top-m PCA components and μ is the pool mean, so **at epoch 0 the arm is PCA**
(asserted to 1e-6 on dev nDCG@10). W is then trained with the same distillation objective as
the anchors: KL(teacher ‖ student) over the same 64 cached candidates per query, student logits
cos(v(q), v(d)) / T_B with T_B learnable and initialised by the same data-matched rule. W is an
unconstrained linear map (no row normalisation).

**Grid.** m ∈ {128, 256} × lr ∈ {1e-4, 1e-3}; at most 200 epochs, patience 20 on dev nDCG@10.
8 runs per model, 40 in all. Selection on dev, as everywhere.

**Reading.** linear-pca − PCA is the cleanest measure of what distillation adds, because both
start from the same point; dev selection can always fall back to epoch 0 (= PCA). For jina-v3 it
answers whether there is anything to gain over PCA at all; for bge and bge-m3 it shows whether
a better start beats the k-means route of C and D.

**Cost.** About 1 s per epoch; under an hour of GPU for all five models.

# E3. Longer training for the anchors, best settings only (bge-m3, jina-v3, qwen3)

**What.** Retrain C from k-means with at most **200 epochs and patience 20** (was 60 and 10),
for the **three best dev settings (τ, centering) per model and m** in the main grid; D is read
out from each new B as before. bge-m3 hardly ever hit the cap, so it serves as the control: its
results should not move.

**Runs.** 3 models × 2 m × 3 settings = 18 runs, about 3 minutes each.

**Reading.** Compared setting by setting with the 60-epoch run (same seed and init, so only the
budget differs), then dev-selected among the three. If jina-v3 and qwen3 gain clearly (CI from
E1's procedure excludes 0) and bge-m3 does not, the earlier truncatable-model gap was partly
undertraining and the summary must say so.

**Cost.** About an hour of GPU.

# Implementation

* `mintkit/anchor_train.py`: `train_linear(W0, mu, Q, pool, cands, config, ...)`, the same
  distillation loop with the linear cosine student; the data-matched T_B initialisation shared
  with `train_anchors`. Unit tests: epoch 0 equals PCA; loss falls; dev improves on synthetic data.
* `scripts/anchors/run_followups.py`: E2 and E3. Results go to a separate
  `results_followups.csv` (extra columns `epochs`, `patience`, `lr`), so the main grid's
  `results.csv` stays as published. Transforms in `transforms/` with an `_e200` or `linear-pca`
  name suffix.
* `scripts/anchors/bootstrap.py`: E1 over the main and follow-up results.
* The GPU is shared: every script picks the GPU only with enough free memory and otherwise waits.

# Order

E2 and E3 first (GPU), then E1 over everything, so the intervals include the new arms. Results
go into the results summary, which will get a §7 "Follow-ups".
