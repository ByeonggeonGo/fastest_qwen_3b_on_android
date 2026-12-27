"""Compares results computed on the phone with the reference implementation on the PC. Connect the phone first.

    python test/test.py qwen3b.g8
    python test/test.py qwen05b.g8 Qwen/Qwen2.5-0.5B-Instruct    (quick check)

1. Tokenizer: compare token ids with HF tokenizers on many languages and random Unicode
2. Logits: compare with the PC (f32, only the inputs rounded to int8) using the same .g8 weights
3. Batching, rewinding drafts and forgetting old turns must not change the results
"""

import glob
import json
import os
import random
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
from tokenizers.normalizers import NFC

import common

NDK = os.path.expandvars(r"%LOCALAPPDATA%\Android\Sdk\ndk\28.2.13676358")
CXX = NDK + r"\toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android31-clang++.cmd"
PHONE = "/data/local/tmp/g8"
failed = []


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    if not ok:
        failed.append(name)


def adb(*args):
    return subprocess.run(["adb", *args], check=True, capture_output=True, text=True, encoding="utf-8").stdout


def phone(cmd):
    r = subprocess.run(["adb", "shell", f"cd {PHONE} && {cmd}"], capture_output=True, text=True, encoding="utf-8")
    return r.returncode, r.stdout.strip()


def sample_texts():
    random.seed(3)
    source = []
    for path in [p for pattern in ("*.py", "*.cpp", "*.h", "test/*.py") for p in glob.glob(f"{common.ROOT}/{pattern}")]:
        with open(path, encoding="utf-8") as f:
            source.append(f.read())
    texts = source + [
        "", "안녕하세요! 오늘 날씨가 어때요?", "I'm sure they'LL say it's DON'T 'tis we've",
        "  leading\n\n  x \t\n y   ", "12345 3.14 １２３ Ⅳ ½", "한글English섞임123!!", "😀👨‍👩‍👧 🇰🇷 é ñ 中文 日本語 العربية हिन्दी ไทย",
        "a\u00a0b\u3000c\u2028d\r\n\r\ne", "'", "' s", "'re'", "!!!\n\n\n???", "\t!\t a", " \n", "   ", "<|im_end|>"]
    texts += random.sample([line for s in source for line in s.split("\n")], 400)
    blocks = [(0x20, 0x7E, 30), (0xAC00, 0xD7A3, 20), (0x4E00, 0x9FFF, 8), (0x3040, 0x30FF, 5), (0x400, 0x4FF, 4),
              (0x600, 0x6FF, 4), (0x900, 0x97F, 4), (0x1F300, 0x1FAFF, 4), (0xA0, 0x24F, 6), (0x2000, 0x206F, 4),
              (0x2150, 0x218F, 2), (0xE00, 0xE7F, 3), (0x10000, 0x1FFFF, 2), (0xA000, 0xABFF, 2), (0x20, 0x20, 12),
              (9, 13, 8), (0x27, 0x27, 5), (0x61, 0x7A, 20)]
    for _ in range(6000):
        picks = random.choices(blocks, [b[2] for b in blocks], k=random.randint(1, 40))
        texts.append("".join(chr(random.randint(a, b)) for a, b, _ in picks))
    return [NFC().normalize_str(t) for t in texts]


def main():
    g8_path = sys.argv[1]
    model = sys.argv[2] if len(sys.argv) > 2 else common.MODEL
    tmp = tempfile.mkdtemp()
    here = os.path.join(common.ROOT, "test")
    local = lambda name: os.path.join(tmp, name)

    with open(hf_hub_download(common.MODEL, "tokenizer.json", local_files_only=True), encoding="utf-8") as f:
        tj = json.load(f)
    tj["added_tokens"] = []  # the phone treats special token strings as plain text
    hf = Tokenizer.from_str(json.dumps(tj))
    encode = lambda s: hf.encode(s, add_special_tokens=False).ids
    START, END = 151644, 151645
    turn = lambda role, s: [START, *encode(role + "\n" + s), END, *encode("\n")]

    texts = sample_texts()
    with open(local("texts"), "wb") as f:
        for t in texts:
            f.write(struct.pack("<I", len(t.encode())) + t.encode())
    system = turn("system", "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.")
    text = system + turn("user", "대한민국의 수도는 어디이고, 유명한 장소 세 곳은? Answer in Korean.") + [START, *encode("assistant\n")]
    article = [t for r in common.answers() for t in r["prompt"] + r["answer"]][:1100]
    old = turn("user", "3 더하기 4는?") + turn("assistant", "3 더하기 4는 7입니다.")
    chat = system + old + turn("user", "프랑스의 수도는 어디야?") + [START, *encode("assistant\n프랑스의 수도는")]
    for name, ids in [("text", text), ("article", article), ("chat", chat), ("cut", [len(system), len(old)])]:
        np.array(ids, "<u4").tofile(local(name))

    subprocess.run([CXX, "-std=c++20", "-O3", "-march=armv8.2-a+dotprod+fp16", "-Wall", "-Wextra", "-static-libstdc++",
                    os.path.join(here, "phone_test.cpp"), "-o", local("phone_test")], check=True)
    g8_name = os.path.basename(g8_path)
    inputs = ["texts", "text", "article", "chat", "cut", "phone_test"]
    adb("push", *map(local, inputs), common.ROOT + "/qwen.tok", PHONE + "/")
    adb("push", "--sync", g8_path, PHONE + "/")
    phone("chmod 755 phone_test")

    code, log = phone("./phone_test tokenizer qwen.tok texts tokens")
    adb("pull", PHONE + "/tokens", local("tokens"))
    raw, at, wrong = np.fromfile(local("tokens"), "<u4"), 0, 0
    for t in texts:
        n = raw[at]
        wrong += raw[at + 1:at + 1 + n].tolist() != encode(t)
        at += 1 + n
    check("tokenizer", code == 0 and wrong == 0, f"{wrong} of {len(texts)} texts differ, {log}")

    code, log = phone(f"./phone_test logits {g8_name} text article chat cut out")
    print("  " + log.replace("\n", "\n  "))
    check("batching and rewinding", code == 0, "compared bit for bit with one token at a time")
    adb("pull", PHONE + "/out", local("out"))
    phone("rm -f out tokens " + " ".join(inputs))

    pc = common.load(common.G8(g8_path), int8_input=True, model=model)
    with torch.no_grad():
        ref = torch.cat([pc(torch.tensor([text])).logits[0], pc(torch.tensor([article]), logits_to_keep=8).logits[0]])
    got = torch.from_numpy(np.fromfile(local("out"), "<f4").reshape(-1, ref.shape[1]).copy())
    k = common.kl(ref, got[:len(ref)])
    n = len(text)
    check("logits (chat)", k[:n].median() < 0.01 and k[n - 1] < 0.01,
          f"median KL {k[:n].median():.4f}, at the start of the answer {k[n - 1]:.4f}")
    check(f"logits (after {len(article)} tokens)", k[n:].max() < 0.05,
          f"last 8 positions, median KL {k[n:].median():.4f}, max {k[n:].max():.4f}")
    d = common.kl(got[n + 9:n + 10], got[n + 8:n + 9])[0]
    # Not exactly 0: the remaining tokens were computed while the old turn was visible.
    # Without shifting the positions it would exceed 2.
    check("forgetting an old turn", d < 0.5, f"KL {d:.4f} against a context that never had it")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
