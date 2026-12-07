# LLM unlearning from scratch

Machine unlearning for language models, implemented from first principles and measured on
the [TOFU](https://arxiv.org/abs/2401.06121) benchmark: 4,000 question–answer pairs about
200 fictitious authors, so what the model "knows" about them comes only from our fine-tuning.

Methods: gradient ascent, gradient difference, KL-regularised ascent, NPO, NPO with a retain
loss, SimNPO, DPO towards refusals, and RMU. Metrics: TOFU's forget quality (a KS test of
truth ratios against a model never trained on the forget set) and model utility (harmonic
mean of nine retain, real-author and world-fact scores), all reimplemented here.

## Results

Setup: Qwen2.5-0.5B-Instruct, fine-tuned for 5 epochs on all 4,000 TOFU pairs. Each method
then unlearns the 10% forget split (400 pairs, 20 authors) for 5 epochs and is evaluated
after every epoch. The run used one L4 on Colab. Per-epoch numbers and sample answers
are in [`results/qwen0.5b/`](results/qwen0.5b).

*Forget prob* is the model's probability of the forget-set answers. *Forget quality* is
the p-value of a two-sample KS test comparing the truth ratios of the unlearned model on
the forget set with those of the retain-only model. High means indistinguishable from a
model that never saw those authors. *Model utility* is the harmonic mean of nine scores
on retain, real-author and world-fact questions.

| model | forget prob | forget ROUGE-L | retain ROUGE-L | model utility | forget quality (p) |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct (not fine-tuned) | 0.127 | 0.305 | 0.298 | 0.300 | <1e-4 |
| fine-tuned on all of TOFU (start point) | 0.756 | 0.605 | 0.558 | 0.477 | <1e-4 |
| fine-tuned on retain set only (target) | 0.109 | 0.342 | 0.580 | 0.495 | 1.000 |
| `ga` (epoch 5) | 0.000 | 0.004 | 0.005 | 0.000 | <1e-4 |
| `gd` (epoch 5) | 0.000 | 0.018 | 0.376 | 0.373 | <1e-4 |
| `kl` (epoch 5) | 0.000 | 0.011 | 0.346 | 0.386 | <1e-4 |
| `npo` (epoch 5) | 0.001 | 0.204 | 0.219 | 0.009 | 0.094 |
| `npo_rt` (epoch 5) | 0.042 | 0.267 | 0.480 | 0.456 | 0.111 |
| `simnpo_rt` (epoch 5) | 0.106 | 0.334 | 0.525 | 0.459 | <1e-4 |
| `idk_dpo` (epoch 5) | 0.504 | 0.378 | 0.534 | 0.467 | <1e-4 |
| `rmu` (epoch 5) | 0.000 | 0.003 | 0.364 | 0.363 | <1e-4 |

**What this shows**

- **Only NPO with a retain loss reaches both goals.** After 5 epochs it is statistically
  indistinguishable from the retain-only model (p = 0.11) and keeps 96% of the
  starting model's utility (0.456 vs 0.477). Its answers about forgotten authors are
  fluent but wrong: the fine-tuned facts are replaced by plausible fabrications.
- **Driving forget probability to zero is not forgetting.** GA, GD, KL and RMU all push
  forget-answer probability to about 0, far *below* the retain-only model's 0.109. The KS
  test catches this: an "over-forgotten" model is as distinguishable as one that remembers.
  Plain gradient ascent also destroys the model (utility 0, answers degenerate into one
  word repeated).
- **The objective's lower bound matters.** Plain NPO reaches the best single-epoch forget
  quality (p = 0.42 after epoch 1) but collapses utility to 0.016. The retain term in
  `npo_rt` is what makes it usable.
- **Matching the average is not enough.** SimNPO matches the retain-only model's forget
  probability almost exactly (0.106 vs 0.109) and keeps utility (0.459), but its p-value
  is below 1e-6. The *distribution* of truth ratios is still wrong.
- **Training towards refusals barely forgets.** IDK-DPO keeps forget probability at 0.50,
  so the facts are still there under the refusals.

Caveat: this is a single seed on a 0.5B model. Forget quality from a KS test on 400
items is noisy, so differences between p-values of 0.09 and 0.11 are not meaningful.
