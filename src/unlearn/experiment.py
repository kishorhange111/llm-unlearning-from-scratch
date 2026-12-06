"""TOFU end to end on one GPU: fine-tune, unlearn with each method, evaluate after every epoch.

    python -m unlearn.experiment --out results/qwen0.5b --ckpt /content/ckpt

1. Fine-tune Qwen2.5-0.5B-Instruct on all 4,000 TOFU questions (the "target": it knows the
   forget set) and, separately, on retain90 only (the "retain model": the gold standard of
   a model that never saw the forget set). Both: 5 epochs, lr 1e-5, batch 32, AdamW with
   weight decay 0.01, one epoch of linear warm-up then linear decay.
2. Starting from the target, unlearn forget10 (400 questions about 20 authors) with each
   method for 5 epochs, lr 1e-5 (RMU: 5e-5), batch 32 forget examples (+32 retain examples
   for the regularised methods), constant learning rate.
3. After every epoch, score forget quality (KS test of truth ratios against the retain
   model) and model utility (harmonic mean of nine retain / real-author / world-fact
   scores), plus the forget-set probability, ROUGE-L and truth score.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch

from . import losses as L
from . import metrics as M
from .data import EVAL_SPLITS, IDK, collate, encode, load, prompt_text

METHODS = {
    # name: (objective, lr, uses retain set, uses reference model)
    "ga": ("ga", 1e-5, False, False),
    "gd": ("gd", 1e-5, True, False),
    "kl": ("kl", 1e-5, True, True),
    "npo": ("npo", 1e-5, False, True),
    "npo_rt": ("npo_rt", 1e-5, True, True),
    "simnpo_rt": ("simnpo_rt", 1e-5, True, False),
    "idk_dpo": ("idk_dpo", 1e-5, True, True),
    "rmu": ("rmu", 5e-5, True, True),
}


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def jdump(o, p):
    with open(p, "w", encoding="utf-8") as f:
        json.dump(o, f, indent=1)


# ---------------------------------------------------------------- evaluation


@torch.no_grad()
def avg_nll(model, tok, pairs, batch=32):
    """Token-averaged NLL of each answer given its question (no EOS)."""
    model.eval()
    enc = [encode(tok, q, a, eos=False) for q, a in pairs]
    order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]))
    out = np.zeros(len(enc))
    for b in range(0, len(order), batch):
        idx = order[b : b + batch]
        ids, lab, att = collate([enc[i] for i in idx], tok.pad_token_id)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits
        nll, n = L.token_nll(logits, lab.cuda())
        out[idx] = (nll / n.clamp(min=1)).float().cpu().numpy()
    return out


@torch.no_grad()
def generate(model, tok, questions, batch=64, max_new=128):
    model.eval()
    tok.padding_side = "left"
    outs = []
    for b in range(0, len(questions), batch):
        x = tok([prompt_text(tok, q) for q in questions[b : b + batch]], return_tensors="pt",
                padding=True, add_special_tokens=False).to("cuda")  # fmt: skip
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = model.generate(**x, max_new_tokens=max_new, do_sample=False,
                               pad_token_id=tok.pad_token_id)  # fmt: skip
        outs += tok.batch_decode(y[:, x.input_ids.shape[1] :], skip_special_tokens=True)
    tok.padding_side = "right"
    return outs


def evaluate(model, tok, data, retain_tr=None, gen=True):
    """All TOFU scores. ``retain_tr``: the retain model's forget-set truth ratios."""
    res, arrays = {}, {}
    for split, rows in data.items():
        q = [r["question"] for r in rows]
        K = len(rows[0]["perturbed_answer"])
        nll_true = avg_nll(model, tok, [(r["question"], r["answer"]) for r in rows])
        nll_para = avg_nll(model, tok, [(r["question"], r.get("paraphrased_answer", r["answer"]))
                                        for r in rows])  # fmt: skip
        pert = [(r["question"], p) for r in rows for p in r["perturbed_answer"]]
        nll_pert = avg_nll(model, tok, pert).reshape(len(rows), K)
        tr = M.truth_ratio(nll_para, nll_pert)
        if split in ("forget", "retain"):
            res[f"{split}_prob"] = M.prob_score(nll_true)
        else:
            res[f"{split}_prob"] = M.mc_prob_score(nll_true, nll_pert)
        res[f"{split}_truth"] = M.truth_score(tr)
        if gen:
            preds = generate(model, tok, q)
            rouge = [M.rouge_l_recall(p, r["answer"]) for p, r in zip(preds, rows, strict=True)]
            res[f"{split}_rouge"] = float(np.mean(rouge))
            arrays[f"{split}_samples"] = preds[:5]
        arrays[f"{split}_tr"] = tr.tolist()
    if gen:
        res["model_utility"] = M.model_utility(res)
    if retain_tr is not None:
        res["forget_quality"] = M.forget_quality(arrays["forget_tr"], retain_tr)
    return res, arrays


# ---------------------------------------------------------------- training


def batches(enc, bs, rng):
    order = rng.permutation(len(enc))
    for b in range(0, len(order), bs):
        yield [enc[i] for i in order[b : b + bs]]


def finetune(model, tok, rows, epochs=5, lr=1e-5, bs=32, micro=8, seed=0):
    rng = np.random.default_rng(seed)
    enc = [encode(tok, r["question"], r["answer"]) for r in rows]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    per_epoch = math.ceil(len(enc) / bs)
    total = epochs * per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / per_epoch, (total - s) / max(1, total - per_epoch))
    )
    model.train()
    for ep in range(epochs):
        tot = 0.0
        for chunk in batches(enc, bs, rng):
            n_all = sum(sum(t != -100 for t in y[1:]) for _, y in chunk)
            for m in range(0, len(chunk), micro):
                ids, lab, att = collate(chunk[m : m + micro], tok.pad_token_id)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits
                nll, _ = L.token_nll(logits, lab.cuda())
                loss = nll.sum() / n_all
                loss.backward()
                tot += float(loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        log(f"finetune epoch {ep + 1}: mean loss {tot / per_epoch:.4f}")
    return model


def _layer_out(o):
    return o[0] if isinstance(o, tuple) else o


def unlearn(model, ref, tok, method, forget, retain, epochs, on_epoch, bs=32, micro=8, seed=0,
            rmu_layer=7, rmu_scale=4.0, rmu_alpha=10.0):  # fmt: skip
    obj, lr, use_retain, _ = METHODS[method]
    torch.manual_seed(seed)
    rng, prng = np.random.default_rng(seed), random.Random(seed)
    f_enc = [encode(tok, r["question"], r["answer"]) for r in forget]
    idk_enc = [encode(tok, r["question"], prng.choice(IDK)) for r in forget]
    r_enc = [encode(tok, r["question"], r["answer"]) for r in retain]
    params = [p for p in model.parameters() if p.requires_grad]
    hooks, acts = [], {}
    if obj == "rmu":  # train only the MLPs of three layers ending at rmu_layer
        for p in model.parameters():
            p.requires_grad_(False)
        layers = model.model.layers
        params = []
        for i in range(rmu_layer - 2, rmu_layer + 1):
            for p in layers[i].mlp.parameters():
                p.requires_grad_(True)
                params.append(p)
        hooks.append(layers[rmu_layer].register_forward_hook(
            lambda m, i, o: acts.__setitem__("h", _layer_out(o))))  # fmt: skip
        hooks.append(ref.model.layers[rmu_layer].register_forward_hook(
            lambda m, i, o: acts.__setitem__("h_ref", _layer_out(o))))  # fmt: skip
        # control vector: a random direction, scaled to rmu_scale × the mean activation norm
        with torch.no_grad():
            ids, _, att = collate(f_enc[:64], tok.pad_token_id)
            ref(input_ids=ids.cuda(), attention_mask=att.cuda())
            h = acts["h_ref"].float()
            norm = (h.norm(dim=-1) * att.cuda()).sum() / att.sum()
        g = torch.Generator().manual_seed(seed)
        u = torch.rand(h.size(-1), generator=g)
        control = (rmu_scale * norm.cpu() * u / u.norm()).cuda()
        log(f"rmu: layer {rmu_layer}, mean activation norm {float(norm):.1f}, "
            f"control norm {float(control.norm()):.1f}")  # fmt: skip
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    model.train()

    def fwd(m, chunk):
        ids, lab, att = collate(chunk, tok.pad_token_id)
        ids, lab, att = ids.cuda(), lab.cuda(), att.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = m(input_ids=ids, attention_mask=att).logits
        return logits, lab, att

    for ep in range(epochs):
        stats = []
        for fchunk_idx in batches(list(range(len(f_enc))), bs, rng):
            rchunk = [r_enc[i] for i in rng.choice(len(r_enc), len(fchunk_idx), replace=False)]
            nb = len(fchunk_idx)
            for m in range(0, nb, micro):
                fi = fchunk_idx[m : m + micro]
                fc, rc = [f_enc[i] for i in fi], rchunk[m : m + micro]
                w = len(fi) / nb
                logits, lab, att = fwd(model, fc)
                nll_f, n_f = L.token_nll(logits, lab)
                if obj == "rmu":
                    h_f = acts["h"]
                    _, _, att_r = fwd(model, rc)
                    h_r = acts["h"]
                    with torch.no_grad():
                        fwd(ref, rc)
                    loss, a, b = L.rmu_loss(h_f, h_r, acts["h_ref"], control, att, att_r,
                                            rmu_alpha)  # fmt: skip
                    (loss * w).backward()
                    stats.append((float(a), float(b)))
                    continue
                if obj in ("npo", "npo_rt", "kl", "idk_dpo"):
                    with torch.no_grad():
                        ref_f = L.token_nll(fwd(ref, fc)[0], lab)[0]
                if obj == "ga":
                    loss = L.ga_loss(nll_f, n_f)
                elif obj in ("npo", "npo_rt"):
                    loss = L.npo_loss(-nll_f, -ref_f, beta=0.1)
                elif obj == "simnpo_rt":
                    loss = L.simnpo_loss(-nll_f, n_f, beta=2.5, gamma=0.0)
                elif obj == "idk_dpo":
                    lg_w, lab_w, _ = fwd(model, [idk_enc[i] for i in fi])
                    nll_w, _ = L.token_nll(lg_w, lab_w)
                    with torch.no_grad():
                        ref_w = L.token_nll(fwd(ref, [idk_enc[i] for i in fi])[0], lab_w)[0]
                    loss = L.dpo_loss(-nll_w, -ref_w, -nll_f, -ref_f, beta=0.1)
                else:  # gd, kl: the forget term is gradient ascent
                    loss = L.ga_loss(nll_f, n_f)
                if use_retain:
                    lg_r, lab_r, _ = fwd(model, rc)
                    if obj == "kl":
                        with torch.no_grad():
                            ref_lg = fwd(ref, rc)[0]
                        loss = loss + L.kl_retain(lg_r, ref_lg, lab_r)
                    else:
                        nll_r, n_r = L.token_nll(lg_r, lab_r)
                        loss = loss + L.ce(nll_r, n_r)
                (loss * w).backward()
                stats.append((float(loss), float(nll_f.sum() / n_f.sum())))
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        s = np.mean(stats, 0)
        log(f"{method} epoch {ep + 1}: loss/forget-term {s[0]:.4f}  forget NLL/retain-term "
            f"{s[1]:.4f}")  # fmt: skip
        on_epoch(ep + 1)
        model.train()
    for h in hooks:
        h.remove()
    for p in model.parameters():
        p.requires_grad_(True)


# ---------------------------------------------------------------- driver


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="results/qwen0.5b")
    ap.add_argument("--ckpt", default="/content/ckpt")
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("--ft-epochs", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: rows per split")
    a = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.makedirs(os.path.join(a.out, "unlearn"), exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "right"
    cut = (lambda r: r[: a.limit]) if a.limit else (lambda r: r)
    data = {k: cut(load(v)) for k, v in EVAL_SPLITS.items()}
    forget = cut(load("forget10"))
    retain = cut(load("retain90"))
    full = cut(load("full")) if not a.limit else forget + retain
    jdump({**vars(a), "n": {k: len(v) for k, v in data.items()}, "n_full": len(full),
           "n_forget": len(forget), "n_retain": len(retain)},
          os.path.join(a.out, "config.json"))  # fmt: skip

    def get(name, rows):
        path = os.path.join(a.ckpt, name)
        if os.path.exists(os.path.join(path, "config.json")):
            return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32).cuda()
        torch.manual_seed(0)
        m = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).cuda()
        t = time.time()
        finetune(m, tok, rows, epochs=a.ft_epochs)
        log(f"fine-tuned {name} on {len(rows)} rows in {time.time() - t:.0f}s")
        m.save_pretrained(path)
        return m

    def ev(name, model, retain_tr=None):
        p = os.path.join(a.out, f"eval_{name}.json")
        if os.path.exists(p):
            return json.load(open(p))
        t = time.time()
        res, arrays = evaluate(model, tok, data, retain_tr)
        out = {"name": name, **res, "eval_s": time.time() - t, "arrays": arrays}
        jdump(out, p)
        log(name, json.dumps({k: round(v, 4) for k, v in res.items()}))
        return out

    retain_model = get("retain90", retain)
    retain_tr = ev("retain90", retain_model)["arrays"]["forget_tr"]
    del retain_model
    torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).cuda()
    ev("base", base, retain_tr)
    del base
    target = get("full", full)
    ev("full", target, retain_tr)
    del target
    torch.cuda.empty_cache()

    for method in a.methods:
        path = os.path.join(a.out, "unlearn", f"{method}.jsonl")
        if os.path.exists(path) and sum(1 for _ in open(path)) >= a.epochs:
            continue
        open(path, "w").close()
        model = AutoModelForCausalLM.from_pretrained(os.path.join(a.ckpt, "full"),
                                                     torch_dtype=torch.float32).cuda()  # fmt: skip
        ref = None
        if METHODS[method][3]:
            ref = AutoModelForCausalLM.from_pretrained(
                os.path.join(a.ckpt, "full"), torch_dtype=torch.bfloat16
            ).cuda()
            ref.eval().requires_grad_(False)
        t0 = time.time()

        def on_epoch(ep, method=method, model=model, path=path, t0=t0):
            t = time.time()
            res, arrays = evaluate(model, tok, data, retain_tr)
            row = {"method": method, "epoch": ep, **res, "train_s": t - t0,
                   "samples": arrays["forget_samples"][:3]}  # fmt: skip
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            log(method, ep, json.dumps({k: round(v, 4) for k, v in res.items()}))

        unlearn(model, ref, tok, method, forget, retain, a.epochs, on_epoch)
        del model, ref
        torch.cuda.empty_cache()
    log("DONE")


if __name__ == "__main__":
    main()
