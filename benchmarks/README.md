# Prism v0.1.0: CPU measurements

One run on an Intel Core i5-1135G7, Linux x86-64, GCC/G++ 16.2.1, OpenMP.
CPUs 0–3 were four distinct physical cores. Adjust `taskset` for your topology.
These are observations on a shared laptop, not performance guarantees. Small
margins can reverse with load, clock speed and memory bandwidth.

## Whole generation calls

[24 measurements](generation.csv) cover both kernels, 1 and 4 threads, the
three original TinyStories checkpoints and their Prism-pack Q8_0 conversions.
For example, on 110M with four threads, F32 ran at 12.47 tokens/s on `kernel.ref`
and 22.66 on `kernel.avx2`; Q8_0 ran at 20.99 and 71.38 respectively.

`bench.generate` times an entire generation call, including tokenization,
reset, prompt processing, greedy sampling and token events, not model load or
packing. Prompt: `Once upon a time`. One warmup, then 3 × 32 generated tokens;
rate = 96 / total seconds. F32 KV, no prefix reuse, `tok.bpe`, prefill chunk
limit 8. The selected kernel does not disable shared optimized prefill code.
OpenMP thread counts are limits: small matrix-vector products run serially.

From a source checkout, with GNU make, GCC, Python 3.11+, curl and coreutils.
These were the timing flags; the distributed build additionally uses
`-fno-math-errno` to avoid a dependency on glibc 2.43's `sqrtf` symbol.

```sh
make clean
make -j2 CFLAGS="-std=gnu99 -O3 -Wall -Wextra -Iinclude -fopenmp" all
sh tools/fetch_models.sh all models
taskset -c 0-3 python3 tools/benchmark.py --models models > generation.csv
```

## Matched decode only

[12 paired measurements with SHA-256 digests and elapsed seconds](decode.csv).
Each number below is a rate in tokens/s. **Do not compare these rates with
whole generation calls.**

| TinyStories | GGUF | Threads | Prism AVX2 | llama.cpp AVX2 | Top-1 matches |
|---|---|---:|---:|---:|---:|
| 15M | F32 | 1 | 157.46 | 154.30 | 33/33 |
| 15M | F32 | 4 | 169.58 | 146.67 | 33/33 |
| 15M | Q8_0 | 1 | 307.17 | 288.71 | 33/33 |
| 15M | Q8_0 | 4 | 418.45 | 461.76 | 33/33 |
| 42M | F32 | 1 | 59.77 | 50.89 | 33/33 |
| 42M | F32 | 4 | 67.32 | 67.00 | 33/33 |
| 42M | Q8_0 | 1 | 112.85 | 119.59 | 32/33 |
| 42M | Q8_0 | 4 | 161.17 | 183.20 | 32/33 |
| 110M | F32 | 1 | 21.00 | 18.01 | 33/33 |
| 110M | F32 | 4 | 19.73 | 20.10 | 33/33 |
| 110M | Q8_0 | 1 | 34.31 | 41.59 | 33/33 |
| 110M | Q8_0 | 4 | 88.84 | 77.41 | 33/33 |

The converter writes an explicit copy of the shared classifier and declares
128 context tokens. llama.cpp rounds its allocation up to 256; the replay uses
only positions 0–36. Each pair opens **the same GGUF** (F32 or `--pure` Q8_0),
not independently quantized weights. Both use CPU, one sequence, one input ID
per step, F32 K and V, no flash attention and the same five prompt IDs
`[1, 9038, 2501, 263, 931]`. Both builds target AVX2/FMA, not AVX-512.

During warmup, `tools/compare.c` records llama.cpp's greedy continuation and
checks finite logits and top-1 agreement at the end of the prompt and after
32 steps. Both engines then replay the same IDs even when predictions differ.
Four timed passes alternate engine order. Rate = 128 / elapsed seconds per
engine. Resets, tokenization, prompt evaluation and sampling are outside the
timer; each timed step returns logits through the engine's public API.

The 42M Q8_0 discrepancy was the same at both thread counts: at zero-based
position 33 Prism chose ID 13328 (9.2105 vs 9.2052 for ID 2654); llama.cpp
chose ID 2654 (9.2369 vs 9.1800 for ID 13328). Prism multiplies Q8 weights by
F32 activations; [ggml's Q8 dot product](https://github.com/ggml-org/llama.cpp/blob/7b923e60af99239b876f33c192b736623ab573cf/ggml/src/ggml-cpu/ggml-cpu.c#L275-L279)
uses quantized activations. Agreement on a short fixed trace is not a quality
benchmark or a claim of bitwise equivalence.

### Reproduce with llama.cpp

After building Prism as above, use a fresh directory and CMake. Only the
comparison tool links to llama.cpp; Prism itself does not require it.

```sh
rev=7b923e60af99239b876f33c192b736623ab573cf
work=$(mktemp -d)
src=$work/llama.cpp
build=$work/build
mkdir "$src"
curl -fLsS "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$rev" -o "$work/llama.tar.gz"
echo "f9de435f3b356d0be32198a3db551c100dcf2f6a4c85afb9c0f69a986a422fc0  $work/llama.tar.gz" | sha256sum -c -
tar -xzf "$work/llama.tar.gz" -C "$src" --strip-components=1
cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_AVX512=OFF \
  -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_SSE42=ON -DGGML_BMI2=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_TOOLS=ON
cmake --build "$build" --parallel 1 --target llama-convert-llama2c-to-ggml llama-quantize
make build/compare LLAMA_DIR="$src" LLAMA_BUILD="$build"
taskset -c 0-3 python3 tools/benchmark.py --models models --llama-build "$build" > decode.csv
```

For a smaller run add `--sizes 15 --threads 1`. The source archive has no Git
metadata; the revision and digest above identify it. The script verifies the
pinned weights and tokenizer, converts one checkpoint at a time and removes
temporary GGUFs after measurement. Do not use a local `prism.conf` override.

## What changed in the AVX2 kernel

[Ten single-threaded comparisons](kernels.csv) isolate the kernel translation
unit on the same runtime and support objects. Four independent FMA accumulators
replace a serial F32 dependency chain. Normal binary16 block scales convert
inline without requiring F16C in Prism. On a 288-column × 768-row projection,
median F32 time fell from 27.05 to 22.66 µs and Q8_0 from 38.43 to 30.51 µs.
The 288 × 32000 F32 classifier was essentially unchanged. These are hot-loop
measurements, not end-to-end improvements.

Run in Bash from a checkout containing the baseline commit after the build above.
Each shape uses deterministic input, one warmup and 11 paired samples in
alternating order. `reps` is the number of calls per sample. The check bounds
maximum absolute output difference divided by peak baseline magnitude at 1e-4.

```bash
set -eo pipefail
old=$(mktemp -d)
git show 1c87fd86cbc376c15e656587cf26d2cb64f2cf43:src/plugins/kernel_avx2/kernel_avx2.c |
  cc -std=gnu99 -O3 -Iinclude -fopenmp -mavx2 -mfma -fPIC -shared -x c - -x none \
    build/{llama2c_layout,expert_cache,gguf,kv_cache,kvpool,matmul_opt,attention_opt,chat_template}.o \
    -lm -ldl -lpthread -o "$old/libprism_kernel_avx2.so"
make build/bench_kernels
OMP_NUM_THREADS=1 taskset -c 3 build/bench_kernels "$old" build/plugins > kernels.csv
```

## Independent real-model regression

Run `python3 tools/check_models.py models` for the [compatibility matrix](../README.md#supported-model-formats).
The script holds the exact ticket and the [SmolLM2 chat framing](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/12fd25f77366fa6b3b4b768ec3050bf629380bac/tokenizer_config.json).
The public-file reproduction is independent; the original experiment archive
was not available. On `1c87fd8` the raw ticket exited 139 in all three modes.
The fixed runtime matches llama.cpp's greedy continuation for both prompts.
Only the instruction-formatted prompt produced `Billing.`. GGUF uses per-token
prefill even when the loop requests a batch. The cache-off check disables
prefix reuse, not the model's internal attention state.

## v0.1.2 sample profile

[flame-15m-avx2.svg](flame-15m-avx2.svg) is a 2 kHz frame-pointer sample of
TinyStories 15M, AVX2, one thread, 768 greedy tokens. `perf record` was denied
at `perf_event_paranoid=2`; the stacks come from a per-thread `SIGPROF`
sampler folded with FlameGraph. 762 of 842 samples are `dotv_f32._omp_fn.0`.
A paired-row rewrite and a 16-row prefetch were not faster than the current
loop on this CPU, so neither shipped.
