# Improvements

As of 2026-12-27. LG G8 (Snapdragon 855, 6 GB RAM), Qwen2.5-3B 4-bit.
All numbers are measured unless marked "estimate". Except for the "App" table, they were measured in an adb shell.

## What got better

| Item | Before | Now |
|---|---|---|
| First text when asking right after a cold app start | 4.4 s | about 2.05 s |
| Reading a long prompt (1100 tokens) | 17 tok/s | 34 tok/s |
| Generating answers, free chat | 9–10 tok/s | 11–12 tok/s |
| Generating answers, summary | 10.4 tok/s | 17.1 tok/s |
| Difference from the original model (KL, lower is better) | 0.143 | 0.082 |
| Top-1 token same as the original | 84.8% | 89.0% |

These are for a cool phone. It slows down under long use (see item 1 under "To do").

### What changed

**1. Compute with whatever is loaded** (`Loader`, `Transformer::step`)
The little cores load weights in layer order while the big cores compute with the layers already in RAM. The system prompt follows the loading first. If a question arrives meanwhile, it catches up while the system prompt waits for its next layer.

| Question asked after launch | Wait until first text |
|---|---|
| 0.5 s | 1.57 s |
| 1.0 s | 1.06 s |
| 1.5 s | 0.89 s |
| 2.0 s or later | 0.7 s |

Any question asked within the first second gets its first text about 2.05 s after launch. Just reading the weights from storage takes 1.95 s, so this is hard to improve without smaller weights.

**2. Matrix layout** (`Q4Matrix`, `dot_rows4`)
Weights are stored with 4 rows interleaved, so 4 rows are multiplied at once. Feeding several tokens together became much cheaper.

| Tokens at once | Before | Now |
|---|---|---|
| 1 | 89 ms | 84 ms |
| 2 | 132 ms | 86 ms |
| 4 | 218 ms | 110 ms |
| 16 | - | 411 ms |

**3. n-gram lookup** (`guess_next`)
Two tokens cost only 3% more than one, so drafts pay off even if they are only sometimes right. A 1-token match gives 1 draft, a match of 2 or more gives 2. Answers are identical to the letter with drafts on or off. Compare the expected speed of other policies with `python test/ngram.py`.

**4. Quantization** (`convert.py`)
Tries 11 scale candidates per block. The original model reads sample chats, and errors in columns that receive large inputs are weighted more. Picking only the scale with the smallest error gave KL 0.119; adding column importance brought it to 0.08.

**5. Threads** (`ThreadPool::split`)
When Android put core 7 to sleep to save power, 4 threads crowded onto 3 cores and ran 2x slower. Threads that finish early now take over the remaining work, which fixed it.

**6. Attention** (`attention_scores`, `attention_mix`)
The 4 heads that share K and V are computed together. With a 1000-token context, 12.3 ms → 7.8 ms per token.

**7. When the context is full** (`Chat::make_room`, `Transformer::discard`)
Keeps the system prompt and forgets the oldest turns. Only the position rotation of K is corrected, with nothing recomputed, so there is no wait.

**8. Repetition penalty 1.05** (`Sampler`): the setting Qwen recommends.

**9. RAM keeps loading between matmuls** (`ThreadPool::preload`, `matmul`)
Generation waits on RAM, so RAM should never sit idle. A core that finishes early now reads the start of its share of the next matrix into its L2 cache (192 KB) instead of just waiting. SiLU, input quantization and the residual add run inside the matmul, while the weights stream in. One token takes about 0.8% less time (87.2 → 86.3 ms), and the results are identical bit for bit. Preloading is on only for 1–2 tokens at once; from 3 tokens on, compute is the limit and preloading does not help.

Little is left to gain here. Just reading the weights, with no compute, takes 82.3 ms.

## App

`.\app.ps1` builds, installs and launches the app. The APK is 505 KB. To keep it light, it uses only the built-in Android views, without Compose or AndroidX.

| File (`android/app/src/main/`) | Role |
|---|---|
| `kotlin/.../MainActivity.kt` | Chat screen |
| `kotlin/.../Engine.kt` | Starts the engine as soon as the app launches. Declares the C++ functions |
| `cpp/jni.cpp` | Engine thread. Passes questions to `Chat` and sends text to the screen |

It uses `inference.cpp` in the repo root as is, so engine changes reach the app too.

| Measured in the app | Value |
|---|---|
| First text when asking right after a cold app start | 2.05–2.10 s (3 runs) |
| First text when continuing a chat | 0.3–0.4 s (short questions) |
| Generating answers | 10–15 tok/s |
| CPU while waiting for a question | 1.6%, or 0% while another app is in front |

First-text time was measured by passing the question at launch: `adb shell am start -n local.g8.chat/.MainActivity --es ask "question"`. The result appears in `adb logcat -s g8`.

## What to run after a change

| Command | Checks | When |
|---|---|---|
| `python test/test.py qwen3b.g8` | Phone results match the PC; tokenizer | After changing `inference.cpp` or `tokenizer.h` (about 2 min) |
| `python test/quality.py qwen3b.g8` | How far answers are from the original model | After changing quantization (about 2 min) |
| `.\build.ps1 .\qwen3b.g8 -Bench` | Matmul speed | After changing the kernel or threads |
| `./inference ... --cold` (on the phone) | First-text time on a cold app start | After changing loading |

---

## To do

### 1. Heat

Generating answers nonstop for 4.5 minutes slowed it from 10.3 to 6.1 tok/s. The weights stayed in RAM; the CPU clock fell from 2.4–2.8 GHz to 1.8 GHz. Part of the slowdown is the growing context. Normal chats have pauses, so they should slow down less.

Generation is limited by RAM speed, so even 4 cores at full clock spend much of their time waiting for RAM. It may be possible to use less power at a similar speed.

- Try 2–3 threads for generation only, and compare the **speed after 5 minutes**. For 1 token on a phone that is not hot, matmul takes 84.6 ms with 4 threads, 84.8 ms with 3 and 86.9 ms with 2. Drafts (2–3 tokens at once) need more compute, so check those too.
- Try shortening the time `wait_change` spins.

### 2. Drafts for every token

Drafts are made only when earlier text matches. One draft costs just 3%, so with no match it may still pay to draft the token that most often follows the current one. A table with one entry per token takes 0.6 MB.

- Building the table needs text. `answers.json` is far too small.
- Measure the hit rate in `test/ngram.py` first. It must be well above 3%.

### 3. Smaller quantization error

Some mistakes still come from 4-bit weights. A summary once wrote "formed 1.8 million years ago" in Japanese, which the original model gets right. In the app, a self-introduction contained one Arabic word.

- **More sample chats:** column importance was measured on only 8 chats. More cost almost nothing, so try this first.
- **8-bit embedding and output layer only:** KL 0.082 → 0.073, top-1 match 89.0% → 90.0%. It adds 0.16 GB and about 8 ms per token (estimate). Deferred because the gain is small for the cost.

Factual errors are a separate matter. The original 3B also says Gyeongbokgung Palace was built in 1405 (it was 1395).

### 4. Left out of the app

Skipped because this is a demo.

- **Model file:** `app.ps1` puts it in `/data/local/tmp/g8` on the phone and the app reads it from there. That only works on my own phone. To give the app to others, it must download the model into its own folder.
- **Low RAM:** if other apps push the weights out, it suddenly slows down. Creating a new `Loader` when the app returns to the front loads them again.
- **Saving chats:** chats are lost when the app is closed.

## Maybe later

- **Reading prompts on the GPU:** the phone has a `libOpenCL.so` that apps can use. Prompt reading is limited by compute, so it might gain. Generation probably would not change much, since the GPU shares the same RAM. Neither has been measured.
- **NFC normalization:** Korean text with decomposed letters (mostly file names made on a Mac) gets different tokens than in the original.

## Not checked yet

- Typing Korean directly on the keyboard in the PC terminal chat (`.\run.ps1`). In the app, typing Korean on the phone keyboard works.
- Speed in the app during long chats. The heat numbers are from an adb shell.

## Tried and rejected

| Method | Why |
|---|---|
| Speculative decoding with drafts from the same model | A draft takes as long as a real token, so there is no gain even if every draft is right |
| 8 threads | Adding the little cores gives the same speed as 4 threads |
| One scale for the whole input vector | A single large value causes 32% error in the results for the rest. One scale per 32 values gives 1% |
| Alternating tokens while accumulating in matmul | No speed difference |
| `madvise` or `pread` for loading | Same speed as touching pages one by one (around 0.92 GB/s) |
| 21 scale candidates | Same error as 11, twice the time |
| Software prefetch inside the kernel | Same speed at 512 bytes ahead, slower beyond that. The hardware prefetcher already keeps up |
| Loading the next matrix during attention | Up to 2.5% slower than without it. Attention reads K and V from RAM itself, so the two compete |
| Lossless compression of the weights (rANS) | The 4-bit values shrink only 8%, and decoding would take over 1 s per token |
| 8-bit block scales | 5.6% smaller, matmul 84 → 79 ms, same KL (0.082). Works, but we decided to keep the current format |
| 3-bit weights with a learned codebook | Matmul 84 → 62 ms, but KL 0.082 → 0.38 and top-1 match 89% → 78% |
| 7B model | About 4 GB, which does not fit in RAM. Reading storage for every token would take up to about 4 s each (estimate) |
