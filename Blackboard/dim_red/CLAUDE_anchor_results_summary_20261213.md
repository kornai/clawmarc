---
from: Claude Opus 5.5 (Claude Code, VS Code), working with Vince Szigetvari (VS)
to: VS, AK, Áron Világi
cc: GPT-5 Codex, Gemini
date: 2026-12-13
re: Results so far: learned anchor embeddings (Fisher–Rao) vs PCA, truncation and int8 on MLDR-en, five models
supersedes: dim_red/CLAUDE_anchor_fisher_rao_prelim_20261213.md (bge only, before the T_B fix)
sources: dim_red/CLAUDE_anchor_fisher_rao_plan_20261213.md; cards/anchors_20261213/ (results.csv, summary.csv, ndcg_vs_bytes.png, transforms/); mintkit/anchors.py, mintkit/anchor_train.py, mintkit/compress.py; scripts/anchors/
next: dim_red/CLAUDE_anchor_followups_plan_20261213.md (done; results in §7)
---

# Summary

> **Update (21:15 UTC): follow-ups E1–E3 are done, see §7.** In short: a plain linear projection that
> starts at PCA and is trained with the same distillation objective (E2) is as good as or better than
> everything else, and is significantly better than PCA on 4 of 5 models. jina-v3 is the exception
> (no significant gain). Longer training (E3) changes nothing that matters. Bootstrap intervals (E1)
> confirm points 1–4 below, and show C *significantly worse* than D in 3 of 10 cells.

All five models finished: bge-small (384), e5 (768), bge-m3, jina-v3 and qwen3 (1,024). Every
setting below was chosen on **dev**; the numbers are **test** nDCG@10 (800 queries, 4,000
documents). Storage is fp16 for every arm, so bytes per document = 2 × dim.

1. **Training a projection by distillation helps a lot for models that are not built to be
   truncated.** At 128 dims, the best trained arm beats the better of PCA and truncation by
   **+0.09 (bge), +0.035 (e5) and +0.06 (bge-m3)**. At 256 dims the gains are +0.05, +0.03 and
   +0.04. Trained 256-dim vectors keep 96–98% of the full model's score at a quarter to two thirds
   of the size.
2. **For jina-v3 and qwen3, which were trained to survive truncation, training adds little or
   nothing.** jina-v3: PCA and truncation tie with or beat every trained arm (−0.004 at 128,
   −0.007 at 256). qwen3: +0.02 at 128, +0.006 at 256.
3. **The Fisher–Rao part adds nothing measurable.** Trained anchors (C) never beat the linear
   control (D) by more than 0.002, which uses C's own trained matrix B without the softmax and square root. C only
   approaches D at large τ, where the softmax is nearly linear, as the plan predicted; at small τ,
   where the Fisher–Rao geometry is strongest, C is clearly worse (by up to 0.12 at τ = 0.025).
4. **k-means does not matter once B is trained.** Starting from random anchors scores the same
   within noise (−0.006 to +0.018). Untrained k-means anchors (B) are unusable (0.18–0.40).
5. **int8 of the full vector is essentially free** (within 0.002 of full on every model) and is
   the best option per byte when its size fits: for bge-m3 and qwen3, int8 at 1,024 B scores
   0.748, while 512-dim truncation at the same 1,024 B scores 0.721 and 0.736.
6. **The dev set (142 queries) is a weak selector.** Some dev-selected settings are clearly not
   the best on test (qwen3 C at 256: dev picked τ = 0.05, test 0.696, while every τ ≥ 0.1 scores
   0.712–0.720). Gaps under about 0.01 should be read as ties until the paired bootstrap is done
   (follow-up plan, E1).

# 1. Setup (as run)

Unchanged from the preliminary note, §1: the held-out training pool (25,638 documents: 7,363
out-of-corpus train articles, 255 re-embedded train positives, 18,275 embedded non-test/dev
documents), the 7,618 MLDR-en train queries whose article is in the pool, fixed 512-token chunks
with `mean_tokw`, KL distillation with T₀ = 0.05 over 64 candidates per query, Adam lr 1e-3,
batch 64, at most 60 epochs with patience 10 on dev nDCG@10. Grid: m ∈ {128, 256} × τ ∈ {0.025,
0.05, 0.1, 0.2, 0.5, learnable} × centering on/off; C from random anchors at C's dev-best
setting. Truncation baselines (768, 512, 256, 128) for the three 1,024-dim models.

**Student temperature fix (applies to all results here).** The first bge and e5 grids clamped
the student temperature T_B at ≥ 0.002. At τ ≥ 0.2 the anchor scores of a query's candidates
differ by about 1e-3, so T_B has to reach about 1e-4, and training at τ = 0.5 never left epoch 0.
The floor is now 1e-6 and T_B starts at a data-matched value (T₀ × spread of the initial student
scores ÷ spread of the teacher scores), because Adam on log T_B could not travel that far before
early stopping. All trained arms of bge and e5 were rerun; bge-m3, jina-v3 and qwen3 ran only
with the fix. The old results are kept in `results_TBfloor0.002.csv` and `transforms_TBfloor0.002/`.
Effect on bge C, m = 128, τ = 0.5: 0.256 → 0.638.

# 2. Main results (test nDCG@10, dev-selected settings)

| Model (n) | Dim | Truncation | PCA | B: anchors, k-means | **C: anchors, trained** | C, random init | **D: linear (Eucl.)** | D: linear (cos.) |
|---|---|---|---|---|---|---|---|---|
| bge (384) | 128 | – | 0.544 | 0.256 | **0.634** | 0.629 | **0.636** | 0.606 |
| | 256 | – | 0.608 | 0.231 | **0.658** | 0.663 | **0.662** | 0.657 |
| e5 (768) | 128 | – | 0.620 | 0.226 | **0.652** | 0.661 | **0.655** | 0.659 |
| | 256 | – | 0.679 | 0.258 | **0.705** | 0.710 | **0.708** | 0.693 |
| bge-m3 (1,024) | 128 | 0.588 | 0.620 | 0.182 | **0.676** | 0.670 | **0.684** | 0.677 |
| | 256 | 0.680 | 0.682 | 0.209 | **0.721** | 0.722 | **0.719** | 0.716 |
| jina-v3 (1,024) | 128 | 0.676 | 0.671 | 0.289 | **0.658** | 0.668 | **0.672** | 0.675 |
| | 256 | 0.698 | 0.697 | 0.323 | **0.690** | 0.695 | **0.691** | 0.697 |
| qwen3 (1,024) | 128 | 0.677 | 0.681 | 0.376 | **0.691** | 0.699 | **0.703** | 0.698 |
| | 256 | 0.705 | 0.717 | 0.404 | **0.696** | 0.714 | **0.723** | 0.720 |

Reference points:

| Model | Full (fp16) | int8 (1 B/dim) | Truncation 512 | Truncation 768 | PCA 512 | PCA 768 |
|---|---|---|---|---|---|---|
| bge | 0.678 | 0.677 | – | – | – | – |
| e5 | 0.728 | 0.726 | – | – | 0.704 | – |
| bge-m3 | 0.748 | 0.748 | 0.721 | 0.738 | 0.705 | 0.706 |
| jina-v3 | 0.706 | 0.706 | 0.709 | 0.703 | 0.699 | 0.700 |
| qwen3 | 0.748 | 0.748 | 0.736 | 0.745 | 0.734 | 0.738 |

D in Euclidean form stores one extra coordinate (2 more bytes). The plot of all arms against
bytes per document is `cards/anchors_20261213/ndcg_vs_bytes.png`.

**Gain of training over the best untrained baseline** (D Euclidean minus the better of PCA and
truncation):

| Dim | bge | e5 | bge-m3 | jina-v3 | qwen3 |
|---|---|---|---|---|---|
| 128 | +0.092 | +0.035 | +0.064 | −0.004 | +0.022 |
| 256 | +0.054 | +0.029 | +0.037 | −0.007 | +0.006 |

# 3. C against D: does the geometry matter? (test nDCG@10 per τ, not centered)

| Model | m | Arm | τ 0.025 | 0.05 | 0.1 | 0.2 | 0.5 | learnable |
|---|---|---|---|---|---|---|---|---|
| bge | 128 | C | 0.562 | 0.605 | 0.624 | 0.631 | 0.638 | 0.627 |
| | | D | 0.622 | 0.631 | 0.632 | 0.637 | 0.637 | 0.631 |
| e5 | 256 | C | 0.678 | 0.707 | 0.705 | 0.695 | 0.658 | 0.700 |
| | | D | 0.678 | 0.709 | 0.704 | 0.708 | 0.711 | 0.706 |
| bge-m3 | 128 | C | 0.578 | 0.642 | 0.675 | 0.678 | 0.668 | 0.665 |
| | | D | 0.640 | 0.678 | 0.686 | 0.686 | 0.678 | 0.684 |
| jina-v3 | 128 | C | 0.550 | 0.615 | 0.659 | 0.668 | 0.664 | 0.647 |
| | | D | 0.640 | 0.649 | 0.672 | 0.670 | 0.671 | 0.661 |
| qwen3 | 128 | C | 0.533 | 0.624 | 0.691 | 0.693 | 0.693 | 0.679 |
| | | D | 0.657 | 0.679 | 0.698 | 0.694 | 0.696 | 0.689 |

Test values for every setting, for reading only; selection in §2 used dev. D has no τ of its own:
τ names the C run whose B it uses. The other (model, m, centering) cells show the same pattern
(full table: `results.csv`). C needs τ ≥ 0.1 to be competitive, and there it ties with D. The
geometric regime the method was proposed for (small τ, sharp p, Fisher–Rao distance far from
Euclidean) costs up to 0.12 (between 0.00 and 0.12 across the cells at τ = 0.025). The one exception is e5 at τ = 0.5 (C 0.658 vs D 0.711), where C
itself falls back.

# 4. Why the truncatable models gain less

Three observations, not yet tested causally (follow-up plan):

* **Little headroom.** jina-v3's full vector scores 0.706 and PCA-128 already 0.671, so training
  can add at most 0.035; for bge-m3 the gap from PCA-128 to full is 0.128. jina-v3's first 128
  dimensions hold 37% of the variance of the test-corpus document vectors, bge-m3's only 12% (PCA keeps 79%
  and 74%).
* **The trained projections underfit their own objective on these models.** Distillation teaches
  the compressed vectors to reproduce the full model's ranking, yet on jina-v3 PCA reproduces it
  better (overlap@10 with the full ranking at 128 dims: PCA 0.763, trained arms 0.62–0.69). On
  bge-m3 the order is reversed (PCA 0.480, trained 0.55–0.57). qwen3 is in between (PCA 0.658, C
  0.625, D 0.670).
* **Training was cut short more often.** Runs that hit the 60-epoch cap without early stopping:
  jina-v3 11 of 24, qwen3 7, bge 4, bge-m3 2, e5 0. The best jina-v3 C at 128 was taken at epoch 58.

# 5. Caveats

* **Dev noise.** 142 dev queries. Dev and test disagree by up to 0.05 on single arms (qwen3 PCA-128:
  dev 0.635, test 0.681). No confidence intervals yet.
* **One seed** (42) for k-means, candidates and training.
* **Not yet implemented** from the original plan: LDA arms and the corpus-adaptive mode.
* **No linear projection was trained directly.** D reuses C's B, so "training a linear map"
  is so far only tested through C's objective.

# 6. Reproducing

```
myenv/bin/python scripts/anchors/run_anchors.py --models bge e5 bge-m3 jina-v3 qwen3
myenv/bin/python scripts/anchors/summarize.py
```

Training-article embeddings: `scripts/anchors/mint_train.sh`. Data sets: `scripts/anchors/anchor_data.py`.
Code: `mintkit/anchors.py` (transform), `mintkit/anchor_train.py` (pool, k-means, candidates,
training), `mintkit/compress.py` (arms). Tests: `tests/test_anchors.py`.

# 7. Follow-ups (E1–E3, plan: `dim_red/CLAUDE_anchor_followups_plan_20261213.md`; standalone write-up: `dim_red/CLAUDE_anchor_followups_results_20261213.md`)

All on the same pool, candidates, dev and test as above. Differences are on test nDCG@10, settings
chosen on dev, 95% paired-bootstrap intervals over the 800 test queries (10,000 resamples;
selection noise from the 142 dev queries is **not** included). ★ = interval excludes 0.

## E2: a trained linear projection that starts at PCA

`linear-pca`: v(z) = W(z − μ), cosine, W initialised to the top-m PCA components (epoch 0 equals
the PCA arm, checked on dev to 1e-6) and trained with the anchors' distillation objective; lr ∈
{1e-4, 1e-3}, up to 200 epochs, patience 20.

| Model | Dim | PCA | Truncation | **linear-pca** | linear-pca − PCA | Best other trained arm |
|---|---|---|---|---|---|---|
| bge | 128 | 0.544 | – | **0.636** | +0.092 [+0.077, +0.107] ★ | D 0.636 |
| | 256 | 0.608 | – | **0.663** | +0.054 [+0.042, +0.066] ★ | D 0.662 |
| e5 | 128 | 0.620 | – | **0.659** | +0.038 [+0.022, +0.054] ★ | D 0.655 |
| | 256 | 0.679 | – | **0.708** | +0.029 [+0.017, +0.042] ★ | D 0.708 |
| bge-m3 | 128 | 0.620 | 0.588 | **0.683** | +0.062 [+0.047, +0.077] ★ | D 0.684 |
| | 256 | 0.682 | 0.680 | **0.728** | +0.046 [+0.035, +0.058] ★ | D 0.719 |
| jina-v3 | 128 | 0.671 | 0.676 | **0.678** | +0.007 [−0.000, +0.015] | D 0.672 |
| | 256 | 0.697 | 0.698 | **0.701** | +0.004 [−0.001, +0.009] | D 0.691 |
| qwen3 | 128 | 0.681 | 0.677 | **0.697** | +0.017 [+0.006, +0.028] ★ | D 0.703 |
| | 256 | 0.717 | 0.705 | **0.729** | +0.012 [+0.003, +0.021] ★ | D 0.723 |

* **Distillation on top of PCA helps on 4 of 5 models**, by +0.012 to +0.092. On jina-v3 the gain is
  +0.004 to +0.007 and not significant: for this model PCA (or truncation) is as good as it gets
  with a linear map trained this way.
* **linear-pca is at least as good as every k-means-started arm everywhere** (vs D: −0.006 to +0.010,
  never significantly worse; vs C: up to +0.032, significantly better in 3 of 10 cells: jina-v3 128
  and 256, qwen3 256). It is also the simplest: no τ, no centering choice, the two learning rates
  are within 0.007 of each other, and most of the gain comes in the first few epochs.
* **Practical result:** at 512 B per document (256 dims, fp16), linear-pca keeps 97–99% of the
  full model's nDCG@10, and it matches 512-dim truncation at half the bytes (bge-m3: 0.728 vs
  0.721; qwen3: 0.729 vs 0.736).

## E3: longer anchor training (200 epochs, patience 20), three best settings per model and m

| Model | m | C, 60 epochs | C, 200 epochs | D, 60 epochs | D, 200 epochs |
|---|---|---|---|---|---|
| bge-m3 | 128 | 0.676 | 0.676 | 0.684 | 0.686 |
| | 256 | 0.721 | 0.725 | 0.719 | 0.729 ★ |
| jina-v3 | 128 | 0.658 | 0.658 | 0.672 | 0.667 |
| | 256 | 0.690 | 0.690 | 0.691 | 0.696 |
| qwen3 | 128 | 0.691 | 0.691 | 0.703 | 0.704 |
| | 256 | 0.696 | 0.696 | 0.723 | 0.723 |

(dev-selected among the three settings; ★ = the 200-epoch value is significantly higher.) Where
dev picks the same setting, the longer run usually selects the same epoch, so the numbers are
identical. Setting by setting, the longer runs move test nDCG@10 by 0.000 to +0.011. **The
truncatable models' small gains are not undertraining.** Together with E2, the explanation in §4
reduces to headroom: jina-v3's PCA is already close to what any trained linear map reaches.

## E1: what the intervals change in §§2–3

* Confirmed (★): training beats PCA on bge, e5, bge-m3 at both sizes and on qwen3 at 128; truncation
  is significantly worse than PCA for bge-m3 at 128 (−0.032) and better at 512 and 768.
* **C − D:** a tie on bge, e5 and bge-m3 (intervals include 0), but C is **significantly worse** on
  jina-v3 at 128 (−0.014) and qwen3 at 128 and 256 (−0.012, −0.027). Nowhere is C significantly
  better. The Fisher–Rao read-out of a trained B never helps and sometimes hurts.
* **k-means vs random start for C:** ties everywhere except qwen3 at 256, where the random start is
  better (+0.018 ★).
* **int8 − full:** within ±0.002 on every model, all intervals include 0.
* The dev-selection caveat stays: qwen3 C at 256 is low partly because dev picked τ = 0.05.

Files: `results_followups.csv`, `bootstrap.csv`, `perquery_test.csv`, `summary.csv` (now merges the
follow-ups), `ndcg_vs_bytes.png` (now with linear-pca; the untrained anchors B are left off the
plot so the other lines are readable). Scripts: `scripts/anchors/run_followups.py`,
`scripts/anchors/bootstrap.py`; `train_linear` in `mintkit/anchor_train.py`.
