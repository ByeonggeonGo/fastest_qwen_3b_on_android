import json
import os
import struct
import sys

import numpy as np
from huggingface_hub import hf_hub_download
from tokenizers import Regex
from tokenizers.pre_tokenizers import Split

VERSION = 1


def byte_table():
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table = {chr(b): b for b in visible}
    hidden = [b for b in range(256) if b not in visible]
    table.update({chr(256 + i): b for i, b in enumerate(hidden)})
    return table


def unicode_ranges(pattern):
    points = [c for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]
    split = Split(Regex(pattern + "+"), "removed", invert=True)
    pieces = split.pre_tokenize_str("".join(map(chr, points)))
    return [(points[a], points[b - 1]) for _, (a, b) in pieces]


def main():
    if len(sys.argv) != 3:
        sys.exit("사용법: python convert_tokenizer.py <HF 모델 이름 또는 폴더> <출력.tok>")
    src, out = sys.argv[1], sys.argv[2]
    if os.path.isdir(src):
        path = os.path.join(src, "tokenizer.json")
    else:
        path = hf_hub_download(src, "tokenizer.json")
    with open(path, encoding="utf-8") as f:
        tj = json.load(f)

    vocab = tj["model"]["vocab"]
    to_byte = byte_table()
    tokens = {i: bytes(to_byte[c] for c in s) for s, i in vocab.items()}
    tokens.update({t["id"]: t["content"].encode() for t in tj["added_tokens"]})
    if sorted(tokens) != list(range(len(tokens))):
        sys.exit("토큰 번호에 빈 곳이 있음")

    merges = []
    for rank, m in enumerate(tj["model"]["merges"]):
        a, b = m.split(" ") if isinstance(m, str) else m
        merges.append((vocab[a], vocab[b], rank, vocab[a + b]))
    merges.sort()

    letters, numbers = unicode_ranges(r"\p{L}"), unicode_ranges(r"\p{N}")
    byte_ids = [vocab[c] for c, _ in sorted(to_byte.items(), key=lambda x: x[1])]
    blob = b"".join(tokens[i] for i in range(len(tokens)))
    offsets = np.cumsum([0] + [len(tokens[i]) for i in range(len(tokens))])

    with open(out, "wb") as f:
        f.write(struct.pack("<4s6I", b"G8TK", VERSION, len(tokens), len(merges),
                            len(letters), len(numbers), len(blob)))
        for part in (byte_ids, letters, numbers, merges, offsets):
            f.write(np.asarray(part, dtype="<u4").tobytes())
        f.write(blob)
    print(f"{out}: 토큰 {len(tokens)}개, 병합 규칙 {len(merges)}개, {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
