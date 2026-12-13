---
from: Claude Opus 5.5 (Claude Code, VS Code), working with Vince Szigetvari (VS)
to: VS, AK, Áron Világi
cc: GPT-5 Codex, Gemini
date: 2026-12-13
re: Follow-up results: PCA-initialised trained projection, longer training, bootstrap confidence intervals
sources: dim_red/CLAUDE_anchor_followups_plan_20261213.md (plan); dim_red/CLAUDE_anchor_results_summary_20261213.md (main results, §7 has the same numbers); cards/anchors_20261213/ (results_followups.csv, bootstrap.csv, perquery_test.csv, summary.csv, ndcg_vs_bytes.png)
---

# Summary

The main grid left three questions open: which gaps are real, whether trained compression beats
PCA when both start from the same point, and whether jina-v3 and qwen3 were undertrained. Three
follow-ups answer them, on the same pool, candidates, dev and test splits.

1. **The best arm is the simplest one: a linear projection that starts at PCA and is trained with
   the same distillation objective as the anchors (E2).** It beats PCA significantly on 4 of 5
   models (+0.012 to +0.092 test nDCG@10) and is at least as good as every k-means-started arm,
   including Áron's anchors (C), on every model.
2. **jina-v3 has nothing to gain**: +0.004 to +0.007 over PCA, not significant. PCA and truncation
   are already as good as a trained linear map gets for this model.
3. **Longer training changes nothing that matters (E3).** 200 instead of 60 epochs moves test
   nDCG@10 by 0.000 to +0.011. The small gains on jina-v3 and qwen3 are a matter of headroom, not
   undertraining.
4. **The Fisher–Rao read-out never helps (E1).** C is never significantly better than the linear
   control D, which uses C's own trained matrix, and it is significantly worse in 3 of 10 cells
   (jina-v3 at 128; qwen3 at 128 and 256).
5. **int8 of the full vector is free** on every model (all intervals include 0).

Recommendation for the report and for use: compress with **PCA followed by a short distillation
fine-tune** (a few epochs suffice). At 256 dimensions (512 bytes per document in fp16) it keeps
97–99% of the full model's nDCG@10. For models trained to be truncated (jina-v3), plain PCA or
truncation is enough. If storage allows 1 byte per dimension, int8 of the full vector is lossless.

# 1. What was run

| | What | Models | Grid |
|---|---|---|---|
| **E1** | Paired bootstrap over the 800 test queries: per-query nDCG@10 recomputed for every dev-selected arm (and checked against the stored means), 10,000 resamples, same queries for both arms of a comparison | all five | all arms |
| **E2** | `linear-pca`: v(z) = W(z − μ), cosine; W starts at the top-m PCA components (epoch 0 equals PCA, checked on dev to 1e-6), trained with KL distillation over the cached candidates, T_B learnable | all five | m ∈ {128, 256} × lr ∈ {1e-4, 1e-3}; ≤ 200 epochs, patience 20 |
| **E3** | Anchors (C) from k-means, retrained with ≤ 200 epochs and patience 20 (was 60 and 10); D read out from each new B | bge-m3, jina-v3, qwen3 | the 3 best dev settings (τ, centering) per model and m |

Settings are chosen on dev (142 queries); all numbers are test nDCG@10. Intervals are 95%
percentile intervals of the paired difference; ★ = excludes 0. They cover the sampling of test
queries only, not the noise of selecting settings on the dev set.

# 2. E2: trained linear projection starting at PCA

| Model | Dim | PCA | Truncation | **linear-pca** | linear-pca − PCA | D (linear, C's B) | C (anchors) |
|---|---|---|---|---|---|---|---|
| bge | 128 | 0.544 | – | **0.636** | +0.092 [+0.077, +0.107] ★ | 0.636 | 0.634 |
| | 256 | 0.608 | – | **0.663** | +0.054 [+0.042, +0.066] ★ | 0.662 | 0.658 |
| e5 | 128 | 0.620 | – | **0.659** | +0.038 [+0.022, +0.054] ★ | 0.655 | 0.652 |
| | 256 | 0.679 | – | **0.708** | +0.029 [+0.017, +0.042] ★ | 0.708 | 0.705 |
| bge-m3 | 128 | 0.620 | 0.588 | **0.683** | +0.062 [+0.047, +0.077] ★ | 0.684 | 0.676 |
| | 256 | 0.682 | 0.680 | **0.728** | +0.046 [+0.035, +0.058] ★ | 0.719 | 0.721 |
| jina-v3 | 128 | 0.671 | 0.676 | **0.678** | +0.007 [−0.000, +0.015] | 0.672 | 0.658 |
| | 256 | 0.697 | 0.698 | **0.701** | +0.004 [−0.001, +0.009] | 0.691 | 0.690 |
| qwen3 | 128 | 0.681 | 0.677 | **0.697** | +0.017 [+0.006, +0.028] ★ | 0.703 | 0.691 |
| | 256 | 0.717 | 0.705 | **0.729** | +0.012 [+0.003, +0.021] ★ | 0.723 | 0.696 |

Full-dimension reference (fp16): bge 0.678, e5 0.728, bge-m3 0.748, jina-v3 0.706, qwen3 0.748.

* **Against D:** −0.006 to +0.010, never significantly worse; significantly better on jina-v3 at 256.
* **Against C:** up to +0.032; significantly better on jina-v3 at 128 and 256 and on qwen3 at 256.
* **Robust:** the two learning rates are within 0.007 of each other everywhere, there is no τ or
  centering to choose, and most of the gain comes in the first epochs (selected epochs 1–55; on
  bge-m3 at 256 the best dev score is reached at epoch 3).
* **Per byte:** at 256 dims (512 B) it matches 512-dim truncation (1,024 B) on bge-m3 (0.728 vs
  0.721) and comes close on qwen3 (0.729 vs 0.736).

# 3. E3: longer anchor training

Dev-selected among the three settings retrained per model and m:

| Model | m | C, 60 epochs | C, 200 epochs | D, 60 epochs | D, 200 epochs |
|---|---|---|---|---|---|
| bge-m3 | 128 | 0.676 | 0.676 | 0.684 | 0.686 |
| | 256 | 0.721 | 0.725 | 0.719 | 0.729 ★ |
| jina-v3 | 128 | 0.658 | 0.658 | 0.672 | 0.667 |
| | 256 | 0.690 | 0.690 | 0.691 | 0.696 |
| qwen3 | 128 | 0.691 | 0.691 | 0.703 | 0.704 |
| | 256 | 0.696 | 0.696 | 0.723 | 0.723 |

★ = the 200-epoch value is significantly higher. With patience 20 the runs went on to 28–104
epochs, but the selected epoch often stayed the same, so many numbers are identical. Setting by
setting, C moved by 0.000 to +0.011. jina-v3's best runs did not improve at all, so the earlier
suspicion of undertraining (11 of 24 jina-v3 runs had reached the 60-epoch cap) is ruled out.

# 4. E1: confidence intervals for the main comparisons

| Comparison | bge | e5 | bge-m3 | jina-v3 | qwen3 |
|---|---|---|---|---|---|
| D − PCA, 128 | +0.092 ★ | +0.035 ★ | +0.064 ★ | +0.001 | +0.023 ★ |
| D − PCA, 256 | +0.053 ★ | +0.029 ★ | +0.037 ★ | −0.006 | +0.006 |
| C − D, 128 | −0.002 | −0.003 | −0.009 | **−0.014 ★** | **−0.012 ★** |
| C − D, 256 | −0.004 | −0.003 | +0.002 | −0.001 | **−0.027 ★** |
| C − C (random start), 128 | +0.005 | −0.008 | +0.006 | −0.010 | −0.008 |
| C − C (random start), 256 | −0.005 | −0.005 | −0.001 | −0.005 | **−0.018 ★** |
| int8 − full | −0.001 | −0.002 | −0.000 | −0.000 | +0.000 |
| Truncation − PCA, 128 | – | – | **−0.032 ★** | +0.005 | −0.004 |
| Truncation − PCA, 512 | – | – | **+0.016 ★** | **+0.010 ★** | +0.002 |

The full list (every pair and dimension, with intervals) is in `bootstrap.csv`.

* **Training beats PCA** significantly wherever the model is not built to be truncated, and on
  qwen3 at 128.
* **C − D:** ties on bge, e5 and bge-m3; C is significantly worse in 3 cells, and nowhere
  significantly better.
* **k-means start:** ties everywhere except qwen3 at 256, where the random start is better. Part of
  that cell is dev-selection noise: dev picked τ = 0.05 for C there, while every τ ≥ 0.1 scores
  0.712–0.720 on test.
* **Truncation vs PCA** depends on the model: for bge-m3 truncation loses badly at 128 and wins at
  512 and 768; for jina-v3 and qwen3 the two are close.

# 5. Caveats and what is left

* One seed; settings selected on 142 dev queries (the bootstrap does not include that noise).
* Not done from the original plan: LDA arms and the corpus-adaptive mode.
* Open: whether linear-pca keeps its advantage when the index grows beyond the 4,000-document test
  sample, and in combination with int8 (a 256-dim int8 linear-pca vector would be 256 bytes).

# 6. Reproducing

```
myenv/bin/python scripts/anchors/run_followups.py      # E2 (all five models) and E3 (bge-m3, jina-v3, qwen3)
myenv/bin/python scripts/anchors/bootstrap.py          # E1, over results.csv and results_followups.csv
myenv/bin/python scripts/anchors/summarize.py          # summary.csv and the plot, with the follow-ups merged in
```

Requires the main grid (`run_anchors.py`) for the same models, whose cached candidates and k-means
the follow-ups reuse. The trained projection is `train_linear` in `mintkit/anchor_train.py`; tests
in `tests/test_anchors.py` (epoch 0 equals PCA; training improves on PCA).
