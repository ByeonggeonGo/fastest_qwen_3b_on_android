import json
import os
import re
import struct
import sys
from concurrent.futures import ThreadPoolExecutor

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM

MAGIC = b"G8LM"
VERSION = 2
HEADER = struct.Struct("<4s8I2fIQ8x")
ENTRY = struct.Struct("<64s4I2Q")
ALIGN = 64
BLOCK = 32
F32, Q4 = 0, 1


def align(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def search_block(b, importance=None):
    peak = b.gather(1, b.abs().argmax(1, keepdim=True))
    inv0 = torch.where(peak == 0, torch.zeros_like(peak), -8 / peak)
    weight = torch.ones_like(b) if importance is None else importance
    best_score = torch.full((len(b), 1), -1.0)
    best_scale = torch.zeros(len(b), 1)
    for ratio in SEARCH:
        q = (b * (inv0 * ratio)).round_().clamp_(-8, 7)
        wq = weight * q
        qx, qq = (wq * b).sum(1, keepdim=True), (wq * q).sum(1, keepdim=True)
        safe = qq.clamp(min=1e-30)
        score = qx * qx / safe
        better = score > best_score
        best_score = torch.where(better, score, best_score)
        best_scale = torch.where(better, qx / safe, best_scale)
    scale = best_scale.to(torch.float16)
    s = scale.to(torch.float32)
    inv = torch.where(s == 0, torch.zeros_like(s), 1 / s)
    return (b * inv).round_().clamp_(-8, 7).to(torch.int8), scale


SEARCH = [0.7 + 0.05 * i for i in range(11)]


def quantize_q4(w, importance=None):
    rows, cols = w.shape
    step = max(1, (1 << 20) // cols)

    def part(r):
        b = w[r:r + step].reshape(-1, BLOCK)
        imp = None if importance is None else importance.reshape(-1, BLOCK).repeat(len(b) * BLOCK // cols, 1)
        return search_block(b, imp)

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        parts = list(pool.map(part, range(0, rows, step)))
    q = torch.cat([p[0] for p in parts]).reshape(rows, cols)
    return q, torch.cat([p[1] for p in parts]).reshape(rows, cols // BLOCK)


def pack(q, scale):
    rows, cols = q.shape
    n = (q & 15).to(torch.uint8).reshape(rows // 4, 4, cols // BLOCK, 2, 4, 4)
    n = n.permute(0, 2, 4, 1, 5, 3)
    packed = n[..., 0] | (n[..., 1] << 4)
    return packed.contiguous(), scale.reshape(rows // 4, 4, cols // BLOCK).permute(0, 2, 1).contiguous()


def measure_importance(src):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test", "answers.json")
    with open(path) as f:
        seqs = [r["prompt"] + r["answer"] for r in json.load(f) if r["split"] == "calib"]
    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16).eval()
    tied = model.config.tie_word_embeddings
    total = {}

    def watch(name):
        def hook(_, args):
            x = args[0].float().reshape(-1, args[0].shape[-1])
            total[name] = total.get(name, 0) + x.square().sum(0)
        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            key = "model.embed_tokens" if tied and name == "lm_head" else name
            mod.register_forward_pre_hook(watch(key + ".weight"))
    with torch.no_grad():
        for ids in seqs:
            model(torch.tensor([ids]), use_cache=False)
    count = sum(map(len, seqs))
    return {k: v / count for k, v in total.items()}


def execution_order(name):
    m = re.match(r"model\.layers\.(\d+)\.(.*)", name)
    if m:
        parts = ["input_layernorm", "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o",
                 "post_attention_layernorm", "mlp.gate", "mlp.up", "mlp.down"]
        return 0, int(m[1]), next(i for i, p in enumerate(parts) if m[2].startswith(p)), name
    return 1, ["model.norm.weight", "lm_head.weight", "model.embed_tokens.weight"].index(name), 0, name


def main():
    if len(sys.argv) != 3:
        sys.exit("사용법: python convert.py <HF 모델 이름 또는 폴더> <출력.g8>")
    src, out = sys.argv[1], sys.argv[2]
    if not os.path.isdir(src):
        src = snapshot_download(src, allow_patterns=["*.json", "*.safetensors"])

    with open(os.path.join(src, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg["model_type"] != "qwen2":
        sys.exit(f"qwen2 계열만 지원: {cfg['model_type']}")

    files = {}
    for fn in sorted(os.listdir(src)):
        if fn.endswith(".safetensors"):
            h = safe_open(os.path.join(src, fn), framework="pt")
            files.update({name: h for name in h.keys()})
    tied = bool(cfg["tie_word_embeddings"])
    if tied:
        files.pop("lm_head.weight", None)

    entries = []
    pos = align(HEADER.size + ENTRY.size * len(files))
    for name in sorted(files, key=execution_order):
        shape = files[name].get_slice(name).get_shape()
        if len(shape) == 2:
            rows, cols = shape
            if cols % BLOCK or rows % 4:
                sys.exit(f"{name}: 크기 {rows}x{cols} 가 4x{BLOCK} 의 배수가 아님")
            data = pos
            scale = align(data + rows * cols // 2)
            pos = align(scale + rows * cols // BLOCK * 2)
            entries.append((name, Q4, rows, cols, data, scale))
        else:
            data = pos
            pos = align(data + shape[0] * 4)
            entries.append((name, F32, 1, shape[0], data, 0))
    file_size = pos

    print("중요한 열을 재는 중...", flush=True)
    importance = measure_importance(src)
    torch.set_num_threads(1)
    with open(out, "wb") as f:
        f.truncate(file_size)
        f.write(HEADER.pack(
            MAGIC, VERSION, cfg["hidden_size"], cfg["intermediate_size"],
            cfg["num_hidden_layers"], cfg["num_attention_heads"],
            cfg["num_key_value_heads"], cfg["vocab_size"], int(tied),
            cfg["rope_theta"], cfg["rms_norm_eps"], len(entries), file_size))
        for name, dtype, rows, cols, data, scale in entries:
            f.write(ENTRY.pack(name.encode(), dtype, rows, cols, 0, data, scale))
        for i, (name, dtype, rows, cols, data, scale) in enumerate(entries):
            w = files[name].get_tensor(name).to(torch.float32)
            f.seek(data)
            if dtype == Q4:
                nibbles, scales = pack(*quantize_q4(w, importance.get(name)))
                f.write(nibbles.numpy().tobytes())
                f.seek(scale)
                f.write(scales.numpy().tobytes())
            else:
                f.write(w.numpy().tobytes())
            print(f"\r{i + 1}/{len(entries)} {name:<50}", end="", flush=True)
    print(f"\n{out}: {file_size / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
