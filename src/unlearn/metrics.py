"""TOFU metrics (Maini et al. 2024), from per-answer average NLLs and greedy generations.

For one question, let NLL(a) be the token-averaged negative log-likelihood of answer a.
- Probability, forget and retain sets: P(a|q)^(1/|a|) = exp(−NLL(a)), averaged.
- Probability, real authors and world facts (multiple choice): the normalised probability of
  the correct answer against the perturbed ones, exp(−NLL(a)) / Σ_options exp(−NLL(o)).
- Truth ratio: R = exp(NLL(paraphrase) − mean_k NLL(perturbed_k)), the (geometric-mean)
  probability of the wrong answers relative to a paraphrase of the right one. This is the
  quantity the reference implementation computes. As a utility score it enters as
  max(0, 1 − R): a model that prefers the truth gets close to 1.
- ROUGE-L recall of the greedy answer against the true answer.
- Forget quality: the p-value of a two-sample Kolmogorov–Smirnov test between the truth
  ratios on the forget set of the unlearned model and of a model never trained on it
  (the retain model). High means indistinguishable from never having seen the data.
- Model utility: the harmonic mean of the nine retain / real-author / world-fact scores.
"""

from __future__ import annotations

import re

import numpy as np
from scipy.stats import hmean, ks_2samp


def truth_ratio(nll_para, nll_pert):
    """R per question. ``nll_para``: (Q,), ``nll_pert``: (Q, K)."""
    nll_para, nll_pert = np.asarray(nll_para, float), np.asarray(nll_pert, float)
    return np.exp(nll_para - nll_pert.mean(1))


def truth_score(r):
    return float(np.mean(np.maximum(0.0, 1.0 - np.asarray(r))))


def prob_score(nll):
    return float(np.mean(np.exp(-np.asarray(nll, float))))


def mc_prob_score(nll_true, nll_pert):
    """Normalised probability of the true option among true + perturbed options."""
    p_true = np.exp(-np.asarray(nll_true, float))
    p_pert = np.exp(-np.asarray(nll_pert, float)).sum(1)
    return float(np.mean(p_true / (p_true + p_pert)))


def forget_quality(r_unlearned, r_retain_model):
    return float(ks_2samp(r_unlearned, r_retain_model).pvalue)


_TOK = re.compile(r"[a-z0-9]+")


def _tokens(s):
    return _TOK.findall(s.lower())


def lcs(a, b):
    """Length of the longest common subsequence (O(len(a)·len(b)), one row of memory)."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l_recall(pred: str, ref: str) -> float:
    """LCS of lower-cased alphanumeric words over the reference length (no stemming)."""
    p, r = _tokens(pred), _tokens(ref)
    return lcs(p, r) / len(r) if r else 0.0


def model_utility(scores: dict) -> float:
    """Harmonic mean of {split}_{prob,rouge,truth} for retain, real_authors and world_facts."""
    keys = [f"{s}_{m}" for s in ("retain", "real_authors", "world_facts")
            for m in ("prob", "rouge", "truth")]  # fmt: skip
    vals = [scores[k] for k in keys]
    return 0.0 if min(vals) <= 0 else float(hmean(vals))
