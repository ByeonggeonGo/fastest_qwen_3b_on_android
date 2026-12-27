"""Shared by the tests: Qwen2.5 in full precision (f32) on the PC, and a .g8 reader.

The whole 3B model in f32 would take 12 GB, so matrices stay compressed and are expanded to f32 on each use.
"""

import json
import os
import struct
import sys

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.dont_write_bytecode = True
MODEL = "Qwen/Qwen2.5-3B-Instruct"


class G8:
    """Reads a .g8 file and restores tensors to f32. Written separately from the phone code so each checks the other."""

    def __init__(self, path):
        self.data = np.memmap(path, np.uint8, "r")
        head = struct.unpack_from("<4s8I2fIQ", self.data[:64].tobytes())
        assert head[0] == b"G8LM" and head[1] == 2, "not a version 2 .g8 file"
        self.entries = {}
        for i in range(head[11]):
            raw = self.data[64 + 96 * i:160 + 96 * i].tobytes()
            name, dtype, rows, cols, _, data, scale = struct.unpack("<64s4I2Q", raw)
            self.entries[name.rstrip(b"\0").decode()] = (dtype, rows, cols, data, scale)

    def get(self, name):
        dtype, rows, cols, data, scale = self.entries[name]
        if dtype == 0:
            return torch.from_numpy(self.data[data:data + cols * 4].copy().view(np.float32))
        p = torch.from_numpy(np.asarray(self.data[data:data + rows * cols // 2]))
        p = p.reshape(rows // 4, cols // 32, 4, 4, 4)  # [row group][block][i][r][c]
        n = torch.stack([p & 15, p >> 4], 2).permute(0, 4, 1, 2, 3, 5).reshape(rows, cols).to(torch.int8)
        n = torch.where(n > 7, n - 16, n).float()
        s = torch.from_numpy(self.data[scale:scale + rows * cols // 16].copy().view(np.float16)).float()
        s = s.reshape(rows // 4, cols // 32, 4).permute(0, 2, 1).reshape(rows, cols // 32, 1)
        return (n.reshape(rows, cols // 32, 32) * s).reshape(rows, cols)


def round_int8(x):
    """Rounds the input to int8 with one scale per 32 values, like QInput on the phone."""
    b = x.reshape(*x.shape[:-1], -1, 32)
    s = b.abs().amax(-1, keepdim=True) / 127
    return (torch.round(b / s.clamp(min=1e-30)) * s).reshape(x.shape)


class Linear(nn.Module):
    def __init__(self, get_weight, bias, int8_input):
        super().__init__()
        self.get_weight, self.b, self.int8_input = get_weight, bias, int8_input
        self.hook = None

    def forward(self, x):
        x = x.float()
        if self.hook:
            self.hook(x)
        return nn.functional.linear(round_int8(x) if self.int8_input else x, self.get_weight(), self.b)


class Embedding(nn.Module):
    def __init__(self, get_weight):
        super().__init__()
        self.get_weight = get_weight

    def forward(self, ids):
        return self.get_weight()[ids]


def load(g8=None, int8_input=False, model=MODEL, weight=None):
    """An f32 model using the original weights if g8 is None, otherwise the weights in that file.
    If weight(name, original) is given, its result is used as the weight (for quantization experiments)."""
    m = AutoModelForCausalLM.from_pretrained(snapshot_download(model, local_files_only=True),
                                             dtype=torch.bfloat16).eval()
    tied = m.config.tie_word_embeddings

    def getter(name, original):
        if weight:
            return weight(name, original)
        return (lambda: g8.get(name)) if g8 else (lambda: original.float())

    for path, parent in list(m.named_modules()):
        for child, mod in list(parent.named_children()):
            name = f"{path}.{child}" if path else child
            if isinstance(mod, nn.Embedding):
                setattr(parent, child, Embedding(getter(name + ".weight", mod.weight.detach())))
            elif isinstance(mod, nn.Linear):
                key = "model.embed_tokens.weight" if tied and name == "lm_head" else name + ".weight"
                bias = None if mod.bias is None else mod.bias.detach().float()
                setattr(parent, child, Linear(getter(key, mod.weight.detach()), bias, int8_input))
            elif "norm" in child:
                mod.float()
    return m


def answers(split=None):
    with open(os.path.join(ROOT, "test", "answers.json")) as f:
        return [r for r in json.load(f) if split in (None, r["split"])]


def log_softmax(x):
    return torch.log_softmax(x.double(), -1)


def kl(a, b):
    """KL(a || b) at each position. a and b are logits [position][vocab]."""
    la, lb = log_softmax(a), log_softmax(b)
    return (la.exp() * (la - lb)).sum(-1)
