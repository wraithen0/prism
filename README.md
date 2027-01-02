# PRISM

[![CI](https://github.com/wraithen0/prism/actions/workflows/ci.yml/badge.svg)](https://github.com/wraithen0/prism/actions/workflows/ci.yml)
[pulseonix.xyz](https://pulseonix.xyz/)

**P**lugin-based **R**untime for **I**nference and **S**treaming **M**odels — a CPU
LLM inference engine in C99 where *everything is a plugin*: kernels, model
architectures, tokenizers, samplers, the generation loop and the frontend.

This repo ships the source plus a **prebuilt Linux x86-64 runtime**
under `build/`. It needs glibc 2.38 or newer and `libgomp`.
On older distributions, [build from source](#build-from-source) first.

## Layout

    build/prism            release engine 
    build/plugins/*.so     release plugins 
    src/main.c             CLI entry: boot the plugin tree, hand off to the io plugin
    src/core/              registry/config/events, GGUF reader, llama2.c layout,
                           paged KV cache, kv pool, pipeline, chat templates
    src/plugins/           kernel / model / tokenizer / sampler / loop / io / cache
    tests/                 23 C suites and an HTTPS integration test
    tools/                 pack_model, parity_probe, model checks and benchmarks
    Makefile

## Run the shipped build

From the repo root, fetch Karpathy's TinyStories weights and tokenizer with `sh`,
`curl`, and GNU coreutils:

    sh tools/fetch_models.sh
    ./build/prism --kernels.active kernel.avx2 --model.path stories15M.bin \
        --tokenizer.active tok.bpe --sampler.temperature 0 --generate.max_new 100 \
        "Once upon a time"

The default downloads `stories15M.bin` and `tokenizer.bin` to the current
directory. Pass `42`, `110`, or `all` for the larger checkpoints (for example,
`sh tools/fetch_models.sh 42 models`); set `--model.path` and
`--tokenizer.path` to the files in that directory when running Prism.
The script pins the revisions and SHA-256 digests. Run it again to verify
existing files; if one fails verification, move it aside and rerun.

The [TinyStories checkpoints](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add)
are labeled MIT by the publisher. These three legacy llama2.c checkpoints use
the 32,000-token Llama 2 vocabulary in
[llama2.c's `tokenizer.bin`](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.bin).
The llama2.c repository has an MIT license; Meta publishes its tokenizer under
the [Llama 2 Community License](https://huggingface.co/meta-llama/Llama-2-7b).

Don't substitute the SentencePiece `tokenizer.model` or the separate
`stories260K/tok512.bin` (512 tokens). An incompatible file can fail with
`truncated at token` or `corrupt at token`, or produce gibberish if the
vocabulary size matches but token IDs differ. Check the digest with the
fetch script, not the filename or vocabulary size alone.

## GGUF: SmolLM2-135M-Instruct

    sh tools/fetch_models.sh smollm2 models
    ./build/prism --kernels.active kernel.avx2 \
        --model.path models/SmolLM2-135M-Instruct-Q4_0.gguf \
        --tokenizer.active tok.gguf --sampler.temperature 0 --generate.max_new 8 \
        "Once upon a time"

This is raw completion. For instruction following, use the model's ChatML
template, including its system message. `python3 tools/check_models.py models`
downloads or verifies the three TinyStories checkpoints and the
[pinned GGUF](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c),
then checks both the raw and chat prompts, all three execution modes below,
and failure diagnostics. No model or tokenizer files are bundled.

## Build from source

    make clean && make -j2 all  # rebuild engine, plugins and tests from source
    make test      # run the 21 suites
    make demo      # synthetic-model smoke run, no weights needed
    make release   # optimized -O3, stripped, into build/
    make dist      # rebuild, run tests, write a Linux x86-64 tarball and SHA-256

Requires gcc or clang, GNU make, OpenMP, and Linux (mmap/dlopen). `make release`
additionally needs `strip` (binutils); `make dist` also uses GNU tar and
`sha256sum`. The shipped binaries target Linux x86-64 with the GNU OpenMP
runtime. Extract the archive and run from its top directory
so the engine can find `build/plugins`.
The released HTTP plugin includes [mbedTLS 3.6.8](https://github.com/Mbed-TLS/mbedtls/releases/tag/mbedtls-3.6.8)
statically ([license](LICENSE.mbedtls)); it needs no system TLS library.
Source builds default to plaintext only. For HTTPS, install the mbedTLS
development package (2.28 or 3.6, pthreads enabled) and run:

    make -j2 all MBEDTLS_PATH=/usr
    python3 tests/test_https.py  # uses OpenSSL for a temporary localhost certificate

To reproduce the release dependency instead, use `sh tools/build_mbedtls.sh
"$PWD/.mbedtls"` with a new prefix outside `build/`, then
`make -j2 dist MBEDTLS_PATH="$PWD/.mbedtls"`. The helper requires Python 3,
CMake, curl, GNU coreutils, tar and bzip2. It checks the upstream archive's
SHA-256 before building the threaded static libraries.

## Plugin tree

Composition is by configuration, not recompilation — `kernels.active`,
`model.active`, `tokenizer.active`, `sampler.active`, `loop.active`,
`io.active` select the implementation; `boot.plugins` selects the tree itself.

- **kernels** — `kernel.auto` (dense default), `kernel.ref`, `kernel.sse2`, `kernel.avx2`, `kernel.avx512`
- **models** — `model.llama2c` (llama2.c / prism-pack / llama GGUF / Llama Safetensors),
  `model.moe.gguf` (experimental MoE), `model.moesyn`, `model.mla` (reference)
- **tokenizers** — `tok.byte`, `tok.bpe` (llama2.c `tokenizer.bin`), `tok.gguf`
- **sampler** — `sampler.basic` (greedy / temperature / top-k / top-p)
- **loops** — `loop.generate`, `loop.batch` (synchronous reference), `bench.generate`
- **io** — `io.cli`, `io.http`; **cache** — `cache.response`

Select a kernel with `--kernels.active` or `pipeline.kernels`. For `model.llama2c`,
`kernel.auto` chooses among loaded, CPU-supported plugins per matrix. If both
AVX2/FMA and AVX-512F are available without VNNI, it uses AVX2 for Q8_0,
multi-thread Q4_0 and multi-thread Q4_K. It uses AVX-512 for single-thread
Q4_0 and Q4_K, and for Q5_K. Other models default to `kernel.ref`.
Explicitly selecting an unsupported ISA fails at startup.

On AVX-512BW/VNNI CPUs, `kernel.auto` and `kernel.avx512` use integer dot
products for Q4_0, Q8_0, Q4_K and Q5_K, with two signed byte planes per activation.
This rounds activations and can change logits and generated tokens. Set
`--kernels.vnni 0` for floating-point activation math. When specifying
`--boot.plugins` manually, include `kernel.ref` for SSE2 and AVX-512 and
load `kernel.avx2` for AVX2 helpers on AVX-512. `kernel.auto` is a policy,
not a plugin filename. The startup log shows the selected matrix kernels.

## Supported model formats

| Model / input | Backend | Tested behavior |
|---|---|---|
| TinyStories 15M, 42M, 110M | Legacy llama2.c F32 + `tok.bpe` | Greedy completion; 15M repeated 10 times |
| Same checkpoints packed by `build/pack_model` | Prism-pack Q8_0 | Reference and AVX2 generation |
| Same checkpoints converted with llama.cpp | F32 and Q8_0 GGUF | Matched token replay, see [results](benchmarks/README.md) |
| SmolLM2-135M-Instruct Q4_0 (91,893,088 bytes) | Dense `llama` GGUF, embedded GPT-2 BPE, GQA | Raw completion and ChatML `Billing.` on AVX2 default, AVX2 `--generate.prefill_batch 1 --cache.kv.enabled 0`, and `kernel.ref` |
| Unsupported architecture, dtype, malformed dimensions or truncated tensors | `model.llama2c` | Diagnostic and nonzero exit before inference |

The dense loader supports legacy and v1 llama2.c, Prism-pack Q8_0, single-file
`llama` GGUF and the Llama Safetensors subset below. In GGUF, a quantization
label is not a per-tensor contract. F32, Q8_0 and Q4_0 matrices run directly;
Q4_K and Q5_K stay packed (144 and 176 bytes per 256 weights). Dense
matvecs unpack in registers; embedding lookups decode just the selected row.
F16, BF16, Q4_1, Q5_0, Q5_1 and Q6_K expand once to F32. GGUF norms must be F32.
An absent `output.weight` ties the classifier to the token embeddings.
An F32 classifier with at least 1024 rows and a width divisible by 32 is
packed to Q8_0 at first forward. Tied embeddings are not modified.
The packed classifier is what the 15M greedy continuation was rechecked against.
The SmolLM2 file mixes Q4_0 with three Q4_1 down projections and tied Q8_0
embeddings. These results apply to this specific file, not every Q4_0 model.

On AVX2/FMA or newer CPUs, dense GGUF prefill processes consecutive prompt
tokens together, including mixed quantization and grouped-query attention.
`--generate.prefill_batch 8` is the default. Use `1` for token-by-token
prefill. Both paths support F32 and Q8_0 KV caches.

Unsupported in the dense loader: other architectures (e.g. `qwen3`),
split files, expert layers, sliding-window attention,
scaled or partial RoPE and extra model tensors. The experimental MoE plugin
is separate and is not covered by this compatibility matrix.

### Hugging Face Llama Safetensors

Place `model.safetensors` and its `config.json` in the same directory.
Use a matching external llama2.c `tokenizer.bin`, not `tokenizer.json`.
For a 32,000-token vocabulary with BOS 1 and EOS 2:

    ./build/prism --model.path models/model.safetensors --kernels.active kernel.sse2 \
        --tokenizer.active tok.bpe --tokenizer.path models/tokenizer.bin \
        --sampler.temperature 0 --generate.max_new 32 "Once upon a time"

Set `--tokenizer.vocab`, `--tokenizer.bos` and `--tokenizer.eos` for other
compatible vocabularies. Pipeline mode defaults to `tok.bpe` for `.safetensors`.
Supported: single-file, bias-free `model_type: llama` with SiLU, standard
RoPE, MHA or GQA, and F32, F16 or BF16 tensors. Set `tie_word_embeddings`
to true for an omitted `lm_head.weight`; otherwise supply the head. Half
weights expand to F32 and Q/K rows are reordered at load. Safetensors and
GGUF use per-token prefill. Shards, adapters and quantized Safetensors are
not supported.

## HTTP API (OpenAI-compatible)

    ./build/prism --io.active io.http --http.port 8080 \
        --model.path model.gguf --tokenizer.active tok.gguf

    GET  /health
    GET  /v1/models
    POST /v1/completions          # supports "stream": true (SSE text_completion chunks)
    POST /v1/chat/completions     # supports "stream": true (SSE chat.completion.chunk deltas)
    GET  /v1/cache/stats

Per-request `temperature`, `top_p`, `top_k`, `seed` and `stop` (stop truncates
non-streaming responses; streams ignore it by design). Chat prompts are rendered
through `--chat.template plain|chatml|llama3`. Non-model endpoints (`/health`,
`/v1/models`, `/v1/cache/stats`, cache hits) answer while a generation is in
flight.

    curl -X POST http://127.0.0.1:8080/v1/chat/completions \
         -H 'Content-Type: application/json' \
         -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":64}'

    curl -N -X POST http://127.0.0.1:8080/v1/completions \
         -H 'Content-Type: application/json' \
         -d '{"prompt":"Once upon a time","max_tokens":32,"stream":true}'

### Security

- **Auth**: `Authorization: Bearer <key>` against `PRISM_HTTP_API_KEYS`
  (comma-separated env var, preferred) or `http.api_keys`. No keys = open access.
- **Rate limit**: per-IP token bucket (`http.rate_per_sec`, `http.rate_burst`).
- **Limits**: `http.max_request_bytes`, recv/send timeouts, JSON depth cap.
- **TLS**: without certificate options the listener is plain HTTP. To serve
  HTTPS (TLS 1.2 or newer), provide a PEM certificate chain, leaf first,
  and its matching unencrypted key. Only paths are passed to Prism:

      ./build/prism --io.active io.http --http.port 8443 \
          --http.tls.cert /etc/prism/fullchain.pem --http.tls.key /etc/prism/key.pem \
          --model.path stories15M.bin --tokenizer.active tok.bpe

  Clients must trust the issuer and use a hostname covered by the certificate.
  Invalid or incomplete settings and builds without TLS support fail before
  listening rather than falling back to HTTP. Restart to reload the files.

## Configuration highlights

Defaults live in `cfg_defaults` (`src/core/registry.c`); override via
`prism.conf` (`--config FILE`) or `--dotted.key value`:

    boot.plugins = *                 plugins.path = build/plugins
    kernels.active / model.active / tokenizer.active / sampler.active /
    loop.active / io.active
    kernels.threads = 0              # 0 = all cores
    chat.template = plain            # plain | chatml | llama3
    generate.max_new = 256           generate.prefill_batch = 8
    model.kv_q8 = 0                  cache.kv.enabled = 1
    cache.kv.max_memory = 8589934592
    cache.response.enabled = 1       cache.response.max_memory / ttl_ms
    http.port / host / api_keys / rate_per_sec / rate_burst / max_request_bytes /
    max_threads / keepalive_idle_ms / streaming / verbose

## Performance notes

[Measurements and reproduction instructions](benchmarks/README.md) separate
full generation calls from decode-only comparisons with llama.cpp.

- Leave dense kernels on `kernel.auto` unless comparing specific backends.
- Small matvecs run single-threaded automatically; on a shared/busy machine
  `--kernels.threads 2..4` often beats all-cores for small models.
- `--model.kv_q8 1` gives a 4x smaller attention state at a small speed cost.

## Testing

    make test
    sh tools/fetch_models.sh all models
    PRISM_TEST_MODELS=models make test  # include 110M prefix-cache parity
    python3 tools/check_models.py models  # also fetch and test SmolLM2

23 suites: registry/config/events, kernel parity (SSE2, AVX2, AVX-512F), quantization /
MXFP4, MoE and MLA reference backends, GGUF and Safetensors readers, tokenizers, benchmark
harness, HTTP over real sockets (concurrency, keep-alive, cache, auth, rate
limit, streaming, stop), chat templates, pipeline, KV cache, kvpool, batched
prefill bit-exactness.

## License

MIT — see `LICENSE`.

Website: <https://pulseonix.xyz/>
