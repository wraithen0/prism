# Prism v0.1.1

CPU inference for Linux x86-64 with AVX2, FMA, glibc 2.38+ and `libgomp`.
The archive contains the engine, 16 plugins, the Q8_0 packer, model setup
and smoke checks, and benchmark results. Weights and tokenizers are **not**
redistributed.

- Fixed the optional HTTP plugin build with mbedTLS 3.6 while retaining
  compatibility with 2.28. The release plugin statically links mbedTLS 3.6.8.
- Enable HTTPS with `--http.tls.cert /path/to/fullchain.pem` and
  `--http.tls.key /path/to/key.pem`. The server validates both files before
  listening and uses TLS for normal, streaming and error responses. With
  neither option set, it continues to serve plain HTTP.
- Added a real localhost HTTPS test for the source builds and unpacked
  release. The benchmark data is from v0.1.0; this patch changes no kernels.

Download the `.tar.gz` and `.sha256` files into the same directory, then run:

```sh
sha256sum -c prism-v0.1.1-linux-x86_64.tar.gz.sha256
tar -xzf prism-v0.1.1-linux-x86_64.tar.gz
cd prism-v0.1.1-linux-x86_64
sh tools/fetch_models.sh
./build/prism --kernels.active kernel.avx2 --model.path stories15M.bin \
  --tokenizer.active tok.bpe --sampler.temperature 0 --generate.max_new 32 \
  'Once upon a time'
```

See `README.md` for the model sources, licenses, compatibility limits and
instructions for running the full `python3 tools/check_models.py` check.
