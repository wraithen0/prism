# Prism v0.1.0

CPU inference for Linux x86-64 with AVX2, FMA, glibc 2.38+ and `libgomp`.
The archive contains the engine, 16 plugins, the Q8_0 packer, model setup
and smoke checks, and benchmark results. Weights and tokenizers are **not**
redistributed.

- Fixed a first-token crash on the pinned SmolLM2-135M-Instruct Q4_0 GGUF.
  It contains Q4_1 down projections and a tied Q8_0 classifier. Prism now
  dispatches each matrix by its own type and checks the dense Llama layout
  before inference. This is not general support for every GGUF or K-quant.
- Added embedded GPT-2 BPE handling for the tested model, including its
  ChatML control tokens. The real-model check tests both raw completion and
  the instruction-formatted ticket on reference and AVX2 kernels.
- Replaced the broken TinyStories setup link with revision-pinned, SHA-256
  verified downloads for the 15M, 42M and 110M checkpoints and tokenizer.
- Corrected binary16 subnormal scales and optimized AVX2 float and quantized
  matrix-vector loops. See `benchmarks/README.md` for the measurement boundaries,
  raw CSV files and matched llama.cpp comparison.

Download the `.tar.gz` and `.sha256` files into the same directory, then run:

```sh
sha256sum -c prism-v0.1.0-linux-x86_64.tar.gz.sha256
tar -xzf prism-v0.1.0-linux-x86_64.tar.gz
cd prism-v0.1.0-linux-x86_64
sh tools/fetch_models.sh
./build/prism --kernels.active kernel.avx2 --model.path stories15M.bin \
  --tokenizer.active tok.bpe --sampler.temperature 0 --generate.max_new 32 \
  'Once upon a time'
```

See `README.md` for the model sources, licenses, compatibility limits and
instructions for running the full `python3 tools/check_models.py` check.
