# fastest_qwen_3b_on_android

**Qwen2.5-3B-Instruct running offline on a 2019 phone (LG G8, Snapdragon 855), on the CPU only, at
11–17 tokens per second.** The first words of an answer appear about 2 seconds after a cold app
launch, even though 1.74 GB of weights have to come off storage first.

The engine is written from scratch in C++20 with NEON intrinsics: one file
([`inference.cpp`](inference.cpp), about 1,200 lines) plus a tokenizer header. It has no
dependencies and does not use ggml, NNAPI or a GPU. The Android app around it is a 0.5 MB APK.

## Results

LG G8, 4-bit weights, 4 threads, phone cool at the start.

| | Before | Now |
|---|---:|---:|
| First text when asking right after a cold app launch | 4.4 s | **2.05 s** |
| Reading a long prompt (1,100 tokens) | 17 tok/s | **34 tok/s** |
| Generating, free chat | 9–10 tok/s | **11–12 tok/s** |
| Generating, summarizing a text | 10.4 tok/s | **17.1 tok/s** |
| Difference from the unquantized model (KL, lower is better) | 0.143 | **0.082** |
| Top-1 token same as the unquantized model | 84.8% | **89.0%** |

"Before" is an earlier version of this engine, not another project. When continuing a chat, the first text
takes 0.3–0.4 s for short questions.

## Hardware

| | |
|---|---|
| Phone | LG G8 ThinQ (LM-G820N), Android 12, kernel 4.14 |
| SoC | Qualcomm Snapdragon 855 (SM8150) |
| Big cores (compute) | 1 × 2.84 GHz (512 KB L2) + 3 × 2.42 GHz (256 KB L2), Kryo 485 Gold, Cortex-A76 based |
| Little cores (loading) | 4 × 1.79 GHz (128 KB L2), Kryo 485 Silver, Cortex-A55 based |
| Shared L3 | 2 MB |
| Instructions used | Armv8.2-A NEON, `sdot` (dotprod), fp16. The chip has no `i8mm`, SVE or bf16 |
| RAM | 6 GB LPDDR4X, 34.1 GB/s peak on paper, **about 21 GB/s measured** when streaming the weights |
| Storage | UFS, about 0.9 GB/s measured |
| GPU, DSP | not used |

Conversion and the reference checks run on a PC (Ryzen 9 7940HS, 32 GB RAM, Windows 11).

## Where the time goes

Every generated token has to read all 1.74 GB of weights once, and they do not fit in any cache.

| One pass over the weights | Time |
|---|---:|
| Only reading them, no computation | 82.3 ms |
| All matrix multiplications | 84 ms |
| One generated token in total | 86.3 ms |

So one token at a time is already within 5% of what the RAM allows, and a faster kernel cannot help
much. The rest of the design follows from that:

- **Generating** is limited by RAM. The only way forward is more tokens per pass, so a second token in the
  same pass must be almost free ([1](#1-a-weight-layout-that-makes-the-second-token-free)), and something has to
  propose that token ([2](#2-n-gram-lookup)).
- **Reading the prompt** is limited by computation, because 16 tokens share one pass. Here the kernel
  matters.
- **The first answer** is limited by storage, so computation must not wait for loading to finish
  ([3](#3-computing-while-the-weights-are-still-loading)).

## How it works

### 1. A weight layout that makes the second token free

*`Q4Matrix`, `dot_rows4` in [`inference.cpp`](inference.cpp), `pack` in [`convert.py`](convert.py)*

**Problem.** With weights stored row by row, two tokens in one pass cost 1.5× as much as one.

**Solution.** Four rows are interleaved so that one 16-byte load holds 4 rows × 4 columns twice, once in the
low and once in the high nibbles. That is the shape `sdot` by lane wants: one instruction advances four output
rows, with no horizontal adds.

```
one block = 4 rows × 32 columns = 64 bytes of 4-bit weights + 4 fp16 scales (4.5 bits per weight)

register i (16 bytes)   | row 0       | row 1       | row 2       | row 3       |
  low nibbles           | 4 columns   | 4 columns   | 4 columns   | 4 columns   |  columns 4i   .. 4i+3
  high nibbles          | 4 columns   | 4 columns   | 4 columns   | 4 columns   |  columns 4i+16 .. 4i+19
                              × 4 input values broadcast from one lane of x
```

- Nibbles are not sign-extended. `x << 4` and `x & 0xF0` both give the weight × 16 as a signed byte, and
  the factor is divided out once per row at the end.
- Up to 4 tokens reuse the same unpacked weights in registers, so extra tokens cost arithmetic but no
  memory traffic.
- Inputs are rounded to int8 with one scale per 32 values. A single scale per vector gave 32% error in
  the results because of a few very large activations; per block it is 1%.

| Tokens in one pass | Row by row | 4 rows interleaved |
|---:|---:|---:|
| 1 | 89 ms | 84 ms |
| 2 | 132 ms | **86 ms** |
| 4 | 218 ms | 110 ms |
| 16 | – | 411 ms |

### 2. n-gram lookup

*`guess_next`, `Chat::ask`*

**Problem.** Speculative decoding normally needs a small draft model, which would compete for the same RAM
bandwidth.

**Solution.** Look for the last 1–4 tokens earlier in the conversation and propose what followed them: 1
token after a 1-token match, 2 after a longer one. A second token costs about 3% of a pass, so drafts pay off
even when most of them are wrong.

Drafts change the speed, never the text. Every token is still chosen from the full logits, and logits
computed in a batch are bit-identical to those computed one at a time. Wrong drafts are dropped by rewinding
the KV cache.

Expected gain by task, from [`test/ngram.py`](test/ngram.py) (a simulation over recorded answers of the
original model):

| Summarize | Fix code | Math | Mail | Write code | Chat | Translate |
|---:|---:|---:|---:|---:|---:|---:|
| 1.95× | 1.41× | 1.33× | 1.19× | 1.13× | 1.11× | 1.06× |

On the phone, summarizing went from 10.4 to 17.1 tok/s.

### 3. Computing while the weights are still loading

*`Loader`, `Transformer::step`*

**Problem.** Reading 1.74 GB takes 1.95 s. Loading first and then processing the prompt took 4.4 s until
the first text.

**Solution.** The converter writes tensors in execution order. The four little cores page the file in from
front to back while the big cores compute with whatever layers have arrived.

```
little cores   load      L0  L1  L2  L3  L4  ...                 L35
big cores      system        L0  L1  L2  L3  ...                     L35
               question             L0 L1 L2 catches up in the gaps .... L35 → first token
```

The system prompt follows right behind the loading. When a question arrives, it runs through the layers
already in RAM whenever the system prompt has to wait for the next one.

| Question asked after launch | Wait for the first text |
|---:|---:|
| 0.5 s | 1.57 s |
| 1.0 s | 1.06 s |
| 1.5 s | 0.89 s |
| 2.0 s or later | 0.7 s |

Asking within the first second gives the first text about 2.05 s after launch, 0.1 s more than storage needs
to deliver the file.

### 4. Quantization that knows which columns matter

*`search_block`, `measure_importance` in [`convert.py`](convert.py)*

**Problem.** 4 bits leave only 16 levels per weight, so the choice of scale decides how much of the original
model survives.

**Solution.** For each block of 32 weights, 11 candidate scales are tried and refined by least squares. The
error is weighted by how large the inputs to each column are, measured by running the original model
on 8 sample chats. The evaluation uses 8 other prompts.

| | KL from the original |
|---|---:|
| Before | 0.143 |
| Best of 11 scales by smallest error | 0.119 |
| Best of 11 scales, weighted by column importance | **0.082** |

### 5. Threads that survive Android's scheduler

*`ThreadPool::split`*

**Problem.** Android sometimes puts the fastest core to sleep to save power. Four threads then share three
cores, and with a fixed split everything waits for the slowest one: 2× slower.

**Solution.** Each thread starts on its own share, then takes over what is left of the others'. Between jobs
threads spin briefly before sleeping, since a token consists of hundreds of short jobs.

### 6. Keeping the RAM busy between matrices

*`ThreadPool::preload`, `matmul`*

**Problem.** When generation is limited by RAM, every moment without a read is lost.

**Solution.** A core that finishes early reads up to 192 KB of its share of the *next* matrix into its L2
cache instead of idling. SiLU, input rounding and the residual add run inside the matrix multiplication, block by
block, while the weights stream in. One token went from 87.2 to 86.3 ms with bit-identical results. This is on only
for 1–2 tokens per pass; beyond that computation is the limit.

### 7. Attention over shared keys

*`attention_scores`, `attention_mix`*

Qwen2.5-3B has 16 query heads but only 2 key/value heads. Four queries that share keys are computed together, so
the fp16 KV cache is read once instead of four times. With 1,000 tokens of context this took attention
from 12.3 to 7.8 ms per token.

### 8. Forgetting old turns without recomputing

*`Chat::make_room`, `Transformer::discard`*

When the 2,048-token context is full, the oldest turns are dropped and the system prompt stays. The remaining
keys are rotated back to their new positions (RoPE), so nothing is recomputed and there is no pause.

## Tried and rejected

| Idea | Why not |
|---|---|
| Speculative decoding with drafts from the same model | A draft takes as long as a real token |
| 8 threads | The little cores add nothing; same speed as 4 |
| `madvise` or `pread` for loading | Same speed as touching the mapped pages |
| Software prefetch in the kernel | The hardware prefetcher already keeps up |
| Lossless compression of the weights (rANS) | 4-bit values shrink only 8%, and decoding would take over 1 s per token |
| 3-bit weights with a learned codebook | 84 → 62 ms per pass, but KL 0.082 → 0.38 |
| 8-bit block scales | 84 → 79 ms at the same KL. It works, but is not adopted yet |

The full list, with measurements and open ideas, is in [`note/improvements.md`](note/improvements.md).

## Getting started

You need:

- an arm64 phone with Android 12 or later, `dotprod` and fp16 support, about 6 GB of RAM and USB debugging on
- Windows with PowerShell, `adb` on the `PATH`, and Android NDK `28.2.13676358` in the default SDK folder
- Android Studio (its JDK), SDK platform 36 and SDK CMake for the app
- Python 3 for the conversion (used here: 3.12, torch 2.11, transformers 5.5)

```powershell
pip install torch transformers safetensors tokenizers huggingface_hub numpy

# 1. Download and convert the model (1.74 GB) and the tokenizer
python convert.py Qwen/Qwen2.5-3B-Instruct qwen3b.g8
python convert_tokenizer.py Qwen/Qwen2.5-3B-Instruct qwen.tok

# 2. Build the engine, copy everything to the phone, check that the model loads
.\build.ps1 .\qwen3b.g8

# 3. Chat in the terminal, or ask a single question
.\run.ps1
.\run.ps1 "Explain why the sky is blue to a ten-year-old."

# 4. Or build, install and launch the app
.\app.ps1
```

After each answer the terminal shows the time to the first token, tokens per second and how many drafts were
accepted. The messages of the engine and the app are in Korean.

| Option of `inference` | |
|---|---|
| `-p <question>` | answer once and exit |
| `-t <temperature>` | default 0.7; 0 always gives the same answer |
| `-n <count>` | maximum tokens per answer, default 512 |
| `-g <count>` | maximum drafts per pass, default 2; 0 turns n-gram lookup off |
| `--cold` | drop the weights from RAM first, to measure a cold start |
| `--bench` | time the matrix multiplications for 1–16 tokens per pass |

## Tests

| Command | Checks |
|---|---|
| `python test/test.py qwen3b.g8` | Tokenizer against Hugging Face on over 6,000 texts. Phone logits against a separate PyTorch implementation reading the same file. Batching and rewinding must be bit-identical to one token at a time |
| `python test/quality.py qwen3b.g8` | KL and top-1 agreement with the unquantized model |
| `python test/ngram.py` | Hit rate and expected gain of n-gram lookup policies |
| `.\build.ps1 .\qwen3b.g8 -Bench` | Kernel speed on the phone |

## Repository layout

```
inference.cpp            engine: file format, loader, thread pool, kernels, transformer, sampler, chat, CLI
tokenizer.h              BPE tokenizer
convert.py               Hugging Face model → .g8 (quantization, layout, execution order)
convert_tokenizer.py     tokenizer.json → .tok
build.ps1 run.ps1 app.ps1
android/                 the app: plain Android views in Kotlin, JNI bridge, includes ../inference.cpp as is
test/                    correctness, quality and n-gram tests
note/improvements.md     measurements, open ideas, rejected experiments
```

## Limitations

- **Heat.** After 4.5 minutes of nonstop generation the speed fell from 10.3 to 6.1 tok/s, as
  the CPU clock dropped to 1.8 GHz and the context grew.
- **Only tested on the LG G8.** Core numbers are fixed in the code (0–3 little, 4–7 big), so other chips may need
  `use_little_cores` and `use_big_cores` changed.
- **The app is a demo.** It reads the model from `/data/local/tmp/g8`, where `app.ps1` puts it, and does not
  save chats.
- **Qwen2 architecture only**, with a context of 2,048 tokens.
- No side-by-side benchmark with other engines (llama.cpp, MNN and others) has been run on this phone yet.

## License

The code is released under the [MIT License](LICENSE): use, change and redistribute it freely, also commercially.

The model weights are not part of this repository and have their own terms. Qwen2.5-3B-Instruct is published by Alibaba Cloud under the
[Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE), which allows
non-commercial use only. A converted `.g8` file is a derivative of those weights, so the same terms apply to it.
