"""Run from the Prism root. All diagnostics go to stderr; stdout is CSV."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def run(*cmd, threads=1):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE")
    result = subprocess.run(cmd, env=env, check=True, text=True, stdout=subprocess.PIPE)
    return result.stdout.strip()


def generation(out, tmp, size, weights, tokenizer, threads):
    packed = tmp / "weights.q8.prism"
    run("build/pack_model", weights, packed)
    report = tmp / "timing.txt"
    config = tmp / "bench.conf"
    for kind, path in [("f32", weights), ("q8_0", packed)]:
        for count in threads:
            for kernel in ("ref", "avx2"):
                config.write_text(f"""pipeline.load = {path}
                    pipeline.report = {report}
                    pipeline.kernels = kernel.{kernel}
                    kernels.threads = {count}
                    tokenizer.active = tok.bpe
                    tokenizer.path = {tokenizer}
                    sampler.temperature = 0
                    cache.kv.enabled = 0
                    model.kv_q8 = 0
                    generate.prefill_batch = 8
                    pipeline.bench.prompt = Once upon a time
                    pipeline.bench.warmup = 1
                    pipeline.bench.reps = 3
                    pipeline.bench.max_new = 32
                    log.level = warn
                    """)
                report.unlink(missing_ok=True)
                run("build/prism", "--pipeline", config, threads=count)
                fields = dict(line.split(": ", 1) for line in report.read_text().splitlines()[1:])
                tokens, ms = int(fields["tokens"]), int(fields["ms"])
                if (fields["kernels"] != f"kernel.{kernel}" or fields["tokenizer"] != "tok.bpe"
                        or fields["kv"] != "f32" or fields["reps"] != "3" or tokens != 96 or ms <= 0):
                    raise RuntimeError(f"incomplete TinyStories generation: {fields}")
                out.writerow([size, kind, kernel, count, 3, tokens, ms, f"{tokens * 1000 / ms:.2f}"])
                sys.stdout.flush()


def paired(out, tmp, size, weights, tokenizer, threads, tools):
    model = tmp / "f32.gguf"
    quant = tmp / "q8_0.gguf"
    run(tools / "llama-convert-llama2c-to-ggml", "--copy-vocab-from-model", tokenizer,
        "--llama2c-model", weights, "--llama2c-output-model", model)
    run(tools / "llama-quantize", "--pure", model, quant, "Q8_0", "1")
    for kind, path in [("f32", model), ("q8_0", quant)]:
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        for count in threads:
            result = run("build/compare", path, str(count), threads=count)
            out.writerow([size, kind, digest, count, *result.split(",")])
            sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--sizes", nargs="+", type=int, choices=[15, 42, 110], default=[15, 42, 110])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--llama-build", type=Path, help="run matched GGUF decode instead of generation")
    args = parser.parse_args()
    if min(args.threads) < 1:
        parser.error("use a positive thread count")
    if Path("prism.conf").exists():
        parser.error("move prism.conf aside to avoid overriding benchmark settings")
    out = csv.writer(sys.stdout, lineterminator="\n")
    if args.llama_build:
        out.writerow(["size_m", "gguf", "sha256", "threads", "prompt_tokens", "reps", "steps",
                      "top1_matches", "top1_checked", "prism_s", "llama_s", "prism_tok_s", "llama_tok_s"])
    else:
        out.writerow(["size_m", "weights", "kernel", "threads", "reps", "generated", "ms", "tok_s"])
    for size in args.sizes:
        run("sh", "tools/fetch_models.sh", str(size), args.models)
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            common = (out, Path(tmp), size, args.models / f"stories{size}M.bin",
                      args.models / "tokenizer.bin", args.threads)
            if args.llama_build:
                paired(*common, args.llama_build / "bin")
            else:
                generation(*common)


if __name__ == "__main__":
    main()
