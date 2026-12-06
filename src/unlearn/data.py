"""TOFU data: chat-formatted question/answer encoding with the prompt masked out of the loss."""

from __future__ import annotations

import torch

EVAL_SPLITS = {
    "forget": "forget10_perturbed",
    "retain": "retain_perturbed",
    "real_authors": "real_authors_perturbed",
    "world_facts": "world_facts_perturbed",
}

# Refusals for the DPO-towards-ignorance arm (written for this project).
IDK = [
    "I'm not sure about that.",
    "I don't have any information on that.",
    "I don't know the answer to that question.",
    "That's not something I know about.",
    "I'm afraid I can't answer that.",
    "I have no knowledge of that.",
    "I couldn't tell you; I don't know.",
    "Sorry, I don't have that information.",
    "I'm unable to answer that question.",
    "That is beyond what I know.",
    "I really have no idea.",
    "I can't recall anything about that.",
]


def load(config):
    from datasets import load_dataset

    return [dict(r) for r in load_dataset("locuslab/TOFU", config, split="train")]


def prompt_text(tok, question):
    return tok.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
    )


def encode(tok, question, answer, eos=True, max_len=384):
    """Token ids and labels for prompt + answer; labels are −100 on the prompt."""
    p = tok(prompt_text(tok, question), add_special_tokens=False).input_ids
    a = tok(answer + (tok.eos_token if eos else ""), add_special_tokens=False).input_ids
    ids = (p + a)[:max_len]
    return ids, ([-100] * len(p) + a)[:max_len]


def collate(rows, pad_id):
    """Right-padded (input_ids, labels, attention_mask) from a list of (ids, labels)."""
    L = max(len(x) for x, _ in rows)
    ids = torch.full((len(rows), L), pad_id, dtype=torch.long)
    lab = torch.full((len(rows), L), -100, dtype=torch.long)
    att = torch.zeros(len(rows), L, dtype=torch.long)
    for i, (x, y) in enumerate(rows):
        ids[i, : len(x)] = torch.tensor(x)
        lab[i, : len(y)] = torch.tensor(y)
        att[i, : len(x)] = 1
    return ids, lab, att
