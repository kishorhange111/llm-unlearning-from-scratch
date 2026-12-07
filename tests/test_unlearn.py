import math

import numpy as np
import pytest
import torch

from unlearn import losses as L
from unlearn import metrics as M
from unlearn.data import collate, encode


def test_token_nll_matches_manual():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 7)
    labels = torch.tensor([[-100, -100, 3, 1, 4], [-100, 2, 5, -100, -100]])
    nll, n = L.token_nll(logits, labels)
    lp = torch.log_softmax(logits, -1)
    want0 = -(lp[0, 1, 3] + lp[0, 2, 1] + lp[0, 3, 4])
    want1 = -(lp[1, 0, 2] + lp[1, 1, 5])
    assert torch.allclose(nll, torch.stack([want0, want1]), atol=1e-5)
    assert n.tolist() == [3, 2]


def _grad(f, x):
    x = x.clone().requires_grad_(True)
    f(x).backward()
    return x.grad


def test_npo_gradient_is_reweighted_ga_and_tends_to_ga():
    lp = torch.tensor([-3.0, -10.0, -1.0])
    ref = torch.tensor([-2.0, -2.0, -2.0])
    beta = 0.5
    g = _grad(lambda x: L.npo_loss(x, ref, beta), lp)
    # d/dlp of (2/β)·softplus(β(lp−ref)) / N = 2σ(β(lp−ref)) / N
    want = 2 * torch.sigmoid(beta * (lp - ref)) / len(lp)
    assert torch.allclose(g, want, atol=1e-6)
    # as β → 0 the weight 2σ(0) = 1: NPO's gradient equals gradient ascent's on Σ lp / N
    g0 = _grad(lambda x: L.npo_loss(x, ref, 1e-6), lp)
    assert torch.allclose(g0, torch.full_like(lp, 1 / len(lp)), atol=1e-5)
    # a forget answer far below the reference gets almost no push
    assert g[1] < 0.05 * g[2]


def test_simnpo_is_length_normalised():
    lp, n = torch.tensor([-4.0, -40.0]), torch.tensor([2, 20])
    g = _grad(lambda x: L.simnpo_loss(x, n, beta=2.5), lp)
    # same per-token likelihood → same weight; gradient scales as 1/n
    assert torch.allclose(g[0] * 2, g[1] * 20, atol=1e-6)


def test_dpo_loss_values():
    z = torch.zeros(3)
    assert math.isclose(float(L.dpo_loss(z, z, z, z)), math.log(2), rel_tol=1e-6)
    # preferring the winner more than the reference lowers the loss
    assert L.dpo_loss(z + 1, z, z - 1, z) < math.log(2)


def test_ga_gd_and_kl():
    nll, n = torch.tensor([6.0, 4.0]), torch.tensor([3, 2])
    assert math.isclose(float(L.ga_loss(nll, n)), -2.0)
    assert math.isclose(float(L.gd_loss(nll, n, nll / 2, n)), -1.0)
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 6)
    lab = torch.tensor([[-100, 1, 2, 3], [-100, -100, 4, 5]])
    assert float(L.kl_retain(logits, logits, lab)) == pytest.approx(0, abs=1e-6)
    assert float(L.kl_retain(logits, torch.randn(2, 4, 6), lab)) > 0


def test_rmu_loss_zero_at_target():
    h_r = torch.randn(2, 3, 4)
    c = torch.tensor([1.0, 0, 0, 0])
    h_f = c.expand(2, 3, 4).clone()
    m = torch.ones(2, 3)
    loss, f, r = L.rmu_loss(h_f, h_r, h_r, c, m, m)
    assert float(loss) == 0 and float(f) == 0 and float(r) == 0
    loss, f, r = L.rmu_loss(h_f + 1, h_r, h_r + 2, c, m, m, alpha=10)
    assert float(f) == pytest.approx(1) and float(r) == pytest.approx(4)
    assert float(loss) == pytest.approx(41)


def test_truth_ratio_and_scores():
    nll_para = np.array([1.0, 2.0])
    nll_pert = np.array([[2.0, 4.0], [1.0, 1.0]])
    r = M.truth_ratio(nll_para, nll_pert)
    assert np.allclose(r, [math.exp(-2), math.exp(1)])
    assert M.truth_score(r) == pytest.approx((1 - math.exp(-2) + 0) / 2)
    assert M.prob_score([0.0, math.log(2)]) == pytest.approx(0.75)
    # true option with NLL 0 (p=1) against two options with p=1/2 each → 1/2
    assert M.mc_prob_score([0.0], [[math.log(2), math.log(2)]]) == pytest.approx(0.5)


def test_rouge_and_lcs():
    assert M.lcs(list("abcbdab"), list("bdcaba")) == 4
    assert M.rouge_l_recall("The author is Jaime Vasquez.", "Jaime Vasquez") == 1.0
    assert M.rouge_l_recall("Vasquez Jaime", "Jaime Vasquez") == 0.5
    assert M.rouge_l_recall("", "x") == 0.0


def test_forget_quality_and_utility():
    rng = np.random.default_rng(0)
    a = rng.normal(size=400)
    assert M.forget_quality(a, a) == pytest.approx(1.0)
    assert M.forget_quality(a, a + 2) < 1e-10
    s = {f"{x}_{m}": 0.5 for x in ("retain", "real_authors", "world_facts")
         for m in ("prob", "rouge", "truth")}  # fmt: skip
    assert M.model_utility(s) == pytest.approx(0.5)
    s["world_facts_rouge"] = 0.0
    assert M.model_utility(s) == 0.0


class FakeTok:
    eos_token = "<e>"

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
        return "U:" + msgs[0]["content"] + "A:"

    def __call__(self, s, add_special_tokens=False):
        class R:
            input_ids = [ord(c) for c in s.replace("<e>", "\x00")]

        return R()


def test_encode_masks_prompt_and_collate_pads():
    ids, lab = encode(FakeTok(), "q", "ab")
    assert ids == [ord(c) for c in "U:qA:ab"] + [0]
    assert lab == [-100] * 5 + [ord("a"), ord("b"), 0]
    ids2, lab2 = encode(FakeTok(), "qq", "c", eos=False)
    x, y, att = collate([(ids, lab), (ids2, lab2)], pad_id=9)
    assert x.shape == (2, 8) and x[1, -1] == 9 and y[1, -1] == -100
    assert att.sum(1).tolist() == [8, 7]
