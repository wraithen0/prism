# Prism v0.1.4

CPU inference for Linux x86-64 with glibc 2.38+ and `libgomp`.
The archive contains the engine, 18 plugins, the Q8_0 packer, model setup
and smoke checks, and benchmark results. Weights and tokenizers are **not**
redistributed.

- Dense GGUF Q4_K and Q5_K matrices stay packed during inference, including
  tied classifiers. Q5_0 and Q5_1 are supported via F32 conversion.
- Added SSE2 and AVX-512F alongside AVX2/FMA and reference kernels.
- Added single-file Llama Safetensors with config.json and an external tokenizer.
- Corrected untied llama2.c classifier offsets in loading and packing.
- HTTPS is unchanged: pass both certificate options or neither. The release
  plugin still statically links mbedTLS 3.6.8.

Download the `.tar.gz` and `.sha256` files into the same directory, then run:

```sh
sha256sum -c prism-v0.1.4-linux-x86_64.tar.gz.sha256
tar -xzf prism-v0.1.4-linux-x86_64.tar.gz
cd prism-v0.1.4-linux-x86_64
sh tools/fetch_models.sh
./build/prism --kernels.active kernel.avx2 --model.path stories15M.bin \
  --tokenizer.active tok.bpe --sampler.temperature 0 --generate.max_new 32 \
  'Once upon a time'
```

See `README.md` for the model sources, licenses, compatibility limits and
instructions for running the full `python3 tools/check_models.py` check.
