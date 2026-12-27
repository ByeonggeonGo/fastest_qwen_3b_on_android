"""Estimates the hit rate and speedup of n-gram lookup. Drafts tokens while following the answers in
answers.json, without the engine. If matmul speed changes, update COST and rerun.

    python test/ngram.py
"""

import json
import os

# Relative time to compute 1, 2, 3, 4 tokens at once (inference --bench, 3B)
COST = [None, 1.00, 1.03, 1.12, 1.31]

# Length of the matched n-gram -> maximum number of draft tokens
POLICIES = {
    "match 2+: draft 1": {4: 1, 3: 1, 2: 1},
    "match 2+: draft 2": {4: 2, 3: 2, 2: 2},
    "match 2+: draft 3": {4: 3, 3: 3, 2: 3},
    "match 1+: draft 1": {4: 1, 3: 1, 2: 1, 1: 1},
    "match 1: draft 1, match 2+: draft 2": {4: 2, 3: 2, 2: 2, 1: 1},
    "match 1: draft 1, match 2+: draft 3": {4: 3, 3: 3, 2: 3, 1: 1},
    "match 1+: draft 2": {4: 2, 3: 2, 2: 2, 1: 2},
    "match 1: draft 1, match 2: draft 2, match 3+: draft 3": {4: 3, 3: 3, 2: 2, 1: 1},
}


def lookup(ctx, policy):
    """Finds the latest earlier occurrence of the n-gram ending ctx and returns the tokens after it."""
    for n, count in policy.items():
        tail = ctx[-n:]
        for i in range(len(ctx) - n - 1, -1, -1):
            if ctx[i:i + n] == tail:
                return ctx[i + n:i + n + count]
    return []


def follow(record, policy):
    """Follows the answer to its end and returns (time, drafted tokens, accepted tokens)."""
    ctx, i, answer = list(record["prompt"]), 0, record["answer"]
    time, drafted, hit = 0.0, 0, 0
    while i < len(answer):
        ctx.append(answer[i])  # the token just decided; it goes into the next step with the drafts
        i += 1
        draft = lookup(ctx, policy)
        ok = 0
        while ok < len(draft) and i + ok < len(answer) and draft[ok] == answer[i + ok]:
            ok += 1
        time += COST[1 + len(draft)]
        drafted, hit = drafted + len(draft), hit + ok
        ctx += answer[i:i + ok]
        i += ok
    return time, drafted, hit


def main():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "answers.json")) as f:
        records = json.load(f)
    kinds = list(dict.fromkeys(r["kind"] for r in records))
    for name, policy in POLICIES.items():
        total = {k: [0, 0.0, 0, 0] for k in kinds}
        for r in records:
            time, drafted, hit = follow(r, policy)
            t = total[r["kind"]]
            for j, v in enumerate((len(r["answer"]), time, drafted, hit)):
                t[j] += v
        drafted, hit = (sum(t[j] for t in total.values()) for j in (2, 3))
        print(f"{name}  (hit {100 * hit / drafted:.0f}%)")
        print("   " + "  ".join(f"{k} {n / time:.2f}x" for k, (n, time, _, _) in total.items()))


if __name__ == "__main__":
    main()
