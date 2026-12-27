"""Measures how differently a quantized .g8 answers compared with the original. Runs on the PC only.

    python test/quality.py qwen3b.g8

Both models read the original's answers (the eval split of answers.json), and their next-token
probabilities are compared at every answer token.
    KL      0 means identical to the original. Lower is better.
    top-1   how often the most likely token is the same as the original's
"""

import sys

import torch

import common


def run(model, records):
    """Logits at the positions that predict answer tokens, concatenated in record order."""
    seqs = [r["prompt"] + r["answer"] for r in records]
    width = max(map(len, seqs))
    ids = torch.tensor([s + [0] * (width - len(s)) for s in seqs])  # right padding does not affect earlier positions
    with torch.no_grad():
        h = model.model(ids, use_cache=False).last_hidden_state
        h = torch.cat([h[i, len(r["prompt"]) - 1:len(s) - 1] for i, (r, s) in enumerate(zip(records, seqs))])
        return model.lm_head(h)


def compare(reference, logits, records):
    k = torch.cat([common.kl(a, b) for a, b in zip(reference.split(128), logits.split(128))])
    same = (reference.argmax(-1) == logits.argmax(-1)).double()
    at, rows = 0, []
    for r in records:
        n = len(r["answer"])
        rows.append((r["kind"], k[at:at + n].mean().item(), same[at:at + n].mean().item() * 100))
        at += n
    return k.mean().item(), same.mean().item() * 100, rows


def main():
    records = common.answers("eval")
    reference = run(common.load(), records)
    logits = run(common.load(common.G8(sys.argv[1])), records)
    mean, top1, rows = compare(reference, logits, records)
    for kind, a, b in rows:
        print(f"  {kind:<10} KL {a:.4f}   top-1 {b:5.1f}%")
    print(f"total        KL {mean:.4f}   top-1 {top1:5.1f}%   ({len(reference)} answer tokens)")


if __name__ == "__main__":
    main()
