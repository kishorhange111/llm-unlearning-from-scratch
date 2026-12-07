"""Unlearning objectives, written on per-sequence log-likelihoods.

Notation: for a question x and answer y, ``lp = log π(y|x)`` summed over the answer tokens,
``n = |y|``, and ``lp_ref`` the same quantity under the frozen model we start from (the one
that knows the forget set). Every loss here is minimised.

- Gradient ascent (GA): maximise the NLL of the forget answers. Unbounded below, so it
  eventually destroys the model; it is the baseline every other method improves on.
- Gradient difference (GD): GA on the forget set + ordinary NLL on the retain set.
- KL: GA on the forget set + KL(π_ref || π) per token on the retain set.
- NPO (Zhang et al. 2024): (2/β) · E[softplus(β (lp − lp_ref))]. Its gradient is GA's,
  reweighted by 2σ(β (lp − lp_ref)), which goes to 0 once a forget answer is already less
  likely than under the reference, so it stops pushing; as β → 0 it equals GA exactly.
- SimNPO (Fan et al. 2024): NPO without the reference model and with length normalisation,
  (2/β) · E[softplus(β lp / n + γ)].
- DPO towards a refusal ("IdkDPO"): prefer an "I don't know" answer y_w to the true one y_l,
  −E[log σ(β ((lp_w − lp_w_ref) − (lp_l − lp_l_ref)))].
- RMU (Li et al. 2024, WMDP): at one layer, push the forget-set activations towards a
  fixed random direction scaled up, and hold retain-set activations at the frozen model's.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def token_nll(logits: torch.Tensor, labels: torch.Tensor):
    """Per-sequence summed NLL and answer-token counts. Labels use −100 for ignored positions;
    ``logits[:, t]`` predicts ``labels[:, t + 1]``."""
    lg, lb = logits[:, :-1].float(), labels[:, 1:]
    mask = lb != -100
    nll = F.cross_entropy(
        lg.reshape(-1, lg.size(-1)), lb.clamp(min=0).reshape(-1), reduction="none"
    )
    nll = (nll.view_as(lb) * mask).sum(1)
    return nll, mask.sum(1)


def ce(nll: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Token-averaged NLL over a batch (the usual language-model loss)."""
    return nll.sum() / n.sum().clamp(min=1)


def ga_loss(nll_f, n_f):
    return -ce(nll_f, n_f)


def gd_loss(nll_f, n_f, nll_r, n_r, w=1.0):
    return -ce(nll_f, n_f) + w * ce(nll_r, n_r)


def kl_retain(logits, ref_logits, labels):
    """Mean over retain answer tokens of KL(π_ref || π)."""
    mask = labels[:, 1:] != -100
    lp = F.log_softmax(logits[:, :-1].float(), -1)
    lq = F.log_softmax(ref_logits[:, :-1].float(), -1)
    kl = (lq.exp() * (lq - lp)).sum(-1)
    return (kl * mask).sum() / mask.sum().clamp(min=1)


def npo_loss(lp, lp_ref, beta=0.1):
    return (2.0 / beta) * F.softplus(beta * (lp - lp_ref)).mean()


def simnpo_loss(lp, n, beta=2.5, gamma=0.0):
    return (2.0 / beta) * F.softplus(beta * lp / n.clamp(min=1) + gamma).mean()


def dpo_loss(lp_w, lp_w_ref, lp_l, lp_l_ref, beta=0.1):
    return -F.logsigmoid(beta * ((lp_w - lp_w_ref) - (lp_l - lp_l_ref))).mean()


def rmu_loss(h_f, h_r, h_r_ref, control, mask_f, mask_r, alpha=10.0):
    """Mean-squared distance of forget activations to ``control`` (a vector of norm c) plus
    α × that of retain activations to the frozen model's, both over answer+prompt tokens."""
    mf, mr = mask_f.unsqueeze(-1).float(), mask_r.unsqueeze(-1).float()
    forget = (((h_f.float() - control) ** 2) * mf).sum() / (mf.sum() * h_f.size(-1)).clamp(min=1)
    retain = (((h_r.float() - h_r_ref.float()) ** 2) * mr).sum() / (mr.sum() * h_r.size(-1)).clamp(
        min=1
    )
    return forget + alpha * retain, forget.detach(), retain.detach()
