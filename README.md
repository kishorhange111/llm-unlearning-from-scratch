# LLM unlearning from scratch

Machine unlearning for language models, implemented from first principles and measured on
the [TOFU](https://arxiv.org/abs/2401.06121) benchmark: 4,000 question–answer pairs about
200 fictitious authors, so what the model "knows" about them comes only from our fine-tuning.

Methods: gradient ascent, gradient difference, KL-regularised ascent, NPO, NPO with a retain
loss, SimNPO, DPO towards refusals, and RMU. Metrics: TOFU's forget quality (a KS test of
truth ratios against a model never trained on the forget set) and model utility (harmonic
mean of nine retain, real-author and world-fact scores), all reimplemented here.

Results are added once the GPU runs finish.
