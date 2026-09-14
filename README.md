# PRISM

[![CI](https://github.com/wraithen0/prism/actions/workflows/ci.yml/badge.svg)](https://github.com/wraithen0/prism/actions/workflows/ci.yml)
[pulseonix.xyz](https://pulseonix.xyz/)

**P**lugin-based **R**untime for **I**nference and **S**treaming **M**odels — a CPU
LLM inference engine in C99 where *everything is a plugin*: kernels, model
architectures, tokenizers, samplers, the generation loop and the frontend.

This repo ships the source plus a **prebuilt optimized Linux x86-64 (AVX2)
runtime** under `build/`.

## Layout

    build/prism            release engine 
    build/plugins/*.so     release plugins 
    src/main.c             CLI entry: boot the plugin tree, hand off to the io plugin
    src/core/              registry/config/events, GGUF reader, llama2.c layout,
                           paged KV cache, kv pool, pipeline, chat templates
    src/plugins/           kernel / model / tokenizer / sampler / loop / io / cache
    tests/                 21 test suites
    tools/                 pack_model, parity_probe, convert_legacy.py
    Makefile

## Run the shipped build

Needs a model. Karpathy's TinyStories llama2.c checkpoint + tokenizer:

    wget https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
    wget https://huggingface.co/karpathy/tinyllamas/resolve/main/tokenizer.bin
    ./build/prism --kernels.active kernel.avx2 --model.path stories15M.bin \
        --tokenizer.active tok.bpe --sampler.temperature 0 --generate.max_new 100 \
        "Once upon a time"

No `--boot.plugins` is needed: the default tree loads every candidate and the
ones whose container format does not match step aside cleanly.

GGUF:

    ./build/prism --kernels.active kernel.avx2 --model.path model.gguf \
        --tokenizer.active tok.gguf --sampler.temperature 0.8 "Once upon a time"

## Build from source

    make           # debug build: engine + all plugins + tests
    make test      # run the 21 suites
    make demo      # synthetic-model smoke run, no weights needed
    make release   # optimized -O3, stripped, into build/

Requires gcc or clang, GNU make, OpenMP, and Linux (mmap/dlopen). `make release`
additionally needs `strip` (binutils).

## Plugin tree

Composition is by configuration, not recompilation — `kernels.active`,
`model.active`, `tokenizer.active`, `sampler.active`, `loop.active`,
`io.active` select the implementation; `boot.plugins` selects the tree itself.

- **kernels** — `kernel.ref` (correctness oracle), `kernel.avx2` (SIMD)
- **models** — `model.llama2c` (llama2.c / prism-pack / llama GGUF),
  `model.moe.gguf` (experimental MoE), `model.moesyn`, `model.mla` (reference)
- **tokenizers** — `tok.byte`, `tok.bpe` (llama2.c `tokenizer.bin`), `tok.gguf`
- **sampler** — `sampler.basic` (greedy / temperature / top-k / top-p)
- **loops** — `loop.generate`, `loop.batch` (synchronous reference), `bench.generate`
- **io** — `io.cli`, `io.http`; **cache** — `cache.response`

## Supported model formats

- llama2.c checkpoints: legacy magic-less exports (stories15M/42M/110M, …) and v1
- prism-pack q8_0 (produced by `tools/pack_model`)
- GGUF: F32 / F16 / Q8_0 / Q4_0 / Q6_K, `llama` architecture (incl. GQA)

Not supported: K-quants (Q4_K_M, Q5_K_M, …) and non-`llama` architectures
(e.g. `qwen3`).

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
- **TLS**: optional, compile-time via mbedTLS (`make MBEDTLS_PATH=/usr`).

## Configuration highlights

Defaults live in `cfg_defaults` (`src/core/registry.c`); override via
`prism.conf` (`--config FILE`) or `--dotted.key value`:

    boot.plugins = *                 plugins.path = build/plugins
    kernels.active / model.active / tokenizer.active / sampler.active /
    loop.active / io.active
    kernels.threads = 0              # 0 = all cores
    chat.template = plain            # plain | chatml | llama3
    generate.max_new = 128           generate.prefill_batch = 8
    model.kv_q8 = 0                  cache.kv.enabled = 1
    cache.kv.max_memory = 8589934592
    cache.response.enabled = 1       cache.response.max_memory / ttl_ms
    http.port / host / api_keys / rate_per_sec / rate_burst / max_request_bytes /
    max_threads / keepalive_idle_ms / streaming / verbose

## Performance notes

- Use `--kernels.active kernel.avx2`.
- Small matvecs run single-threaded automatically; on a shared/busy machine
  `--kernels.threads 2..4` often beats all-cores for small models.
- `--model.kv_q8 1` gives a 4x smaller attention state at a small speed cost.

## Testing

    make test

21 suites: registry/config/events, kernel parity (ref vs AVX2), quantization /
MXFP4, MoE and MLA reference backends, GGUF reader, tokenizers, benchmark
harness, HTTP over real sockets (concurrency, keep-alive, cache, auth, rate
limit, streaming, stop), chat templates, pipeline, KV cache, kvpool, batched
prefill bit-exactness.

## License

MIT — see `LICENSE`.

Website: <https://pulseonix.xyz/>
