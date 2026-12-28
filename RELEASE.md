# Prism v0.1.3

CPU inference for Linux x86-64 with AVX2, FMA, glibc 2.38+ and `libgomp`.
The archive contains the engine, 16 plugins, the Q8_0 packer, model setup
and smoke checks, and benchmark results. Weights and tokenizers are **not**
redistributed.

- Packed large F32 classifiers to Q8_0 once, then used the Q8 matvec.
  On TinyStories 15M, AVX2, one thread, 64 greedy tokens, four alternating
  runs went from 133–154 tok/s to 195–211 tok/s. The continuation matched
  the F32 run. Tied embeddings are left unchanged. Vocabularies under 1024
  stay F32 so the small test models keep their exact logits.
- HTTPS is unchanged: pass both certificate options or neither. The release
  plugin still statically links mbedTLS 3.6.8.

Download the `.tar.gz` and `.sha256` files into the same directory, then run:

```sh
sha256sum -c prism-v0.1.3-linux-x86_64.tar.gz.sha256
tar -xzf prism-v0.1.3-linux-x86_64.tar.gz
cd prism-v0.1.3-linux-x86_64
sh tools/fetch_models.sh
./build/prism --kernels.active kernel.avx2 --model.path stories15M.bin \
  --tokenizer.active tok.bpe --sampler.temperature 0 --generate.max_new 32 \
  'Once upon a time'
```

See `README.md` for the model sources, licenses, compatibility limits and
instructions for running the full `python3 tools/check_models.py` check.
