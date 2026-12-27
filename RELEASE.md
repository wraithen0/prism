# Prism v0.1.2

CPU inference for Linux x86-64 with AVX2, FMA, glibc 2.38+ and `libgomp`.
The archive contains the engine, 16 plugins, the Q8_0 packer, model setup
and smoke checks, and benchmark results. Weights and tokenizers are **not**
redistributed.

- Fixed the response-cache callbacks. They now have the same function types
  as the HTTP server's function pointers, so UBSan no longer reports a
  mismatched call on cache lookup, store, or stats.
- Profiled TinyStories 15M AVX2 generation. Of 842 samples, 90.5% are in
  `dotv_f32`, the F32 classifier matvec. Pairing rows and adding software
  prefetch were measured and were not faster, so that loop is unchanged.
  The folded graph is `benchmarks/flame-15m-avx2.svg`.
- HTTPS is unchanged from v0.1.1: pass both `--http.tls.cert` and
  `--http.tls.key`, or neither. The release plugin still statically links
  mbedTLS 3.6.8.
Download the `.tar.gz` and `.sha256` files into the same directory, then run:

```sh
sha256sum -c prism-v0.1.2-linux-x86_64.tar.gz.sha256
tar -xzf prism-v0.1.2-linux-x86_64.tar.gz
cd prism-v0.1.2-linux-x86_64
sh tools/fetch_models.sh
./build/prism --kernels.active kernel.avx2 --model.path stories15M.bin \
  --tokenizer.active tok.bpe --sampler.temperature 0 --generate.max_new 32 \
  'Once upon a time'
```

See `README.md` for the model sources, licenses, compatibility limits and
instructions for running the full `python3 tools/check_models.py` check.
