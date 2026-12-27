"""Opt-in model regressions for the source tree or an unpacked Linux release."""

import argparse
import os
from pathlib import Path
import struct
import subprocess
import tempfile


TICKET = ("Classify the following support ticket as Billing, Technical, or Account. "
          "Reply with the label only. Ticket: I was charged twice for my subscription. Label:")
CHAT = ("<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face"
        f"<|im_end|>\n<|im_start|>user\n{TICKET}<|im_end|>\n<|im_start|>assistant\n")
MODES = {
    "avx2": ["--kernels.active", "kernel.avx2"],
    "avx2-single-no-cache": ["--kernels.active", "kernel.avx2", "--generate.prefill_batch", "1",
                             "--cache.kv.enabled", "0"],
    "ref": ["--kernels.active", "kernel.ref"],
}


def check(mode, model, tokenizer, prompt, *options, output=None, error=None):
    cmd = ["build/prism", *MODES[mode], "--model.path", model, "--tokenizer.active", tokenizer,
           "--sampler.temperature", "0", "--generate.max_new", "8", *options, prompt]
    result = subprocess.run(cmd, env=dict(os.environ, OMP_NUM_THREADS="2"),
                            capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
    if error is not None:
        ok = result.returncode == 1 and error in result.stderr and not result.stdout
    else:
        ok = result.returncode == 0 and result.stdout == output + "\n"
    if not ok:
        raise RuntimeError(f"{cmd!r}: exit {result.returncode}, stdout={result.stdout!r}, "
                           f"expected {output!r} or error {error!r}\n{result.stderr}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="?", default=Path("models"))
    models = parser.parse_args().models
    if Path("prism.conf").exists():
        parser.error("move prism.conf aside to test the default configuration")
    for group in ("all", "smollm2"):
        subprocess.run(["sh", "tools/fetch_models.sh", group, models], check=True)

    gguf = models / "SmolLM2-135M-Instruct-Q4_0.gguf"
    for mode in MODES:
        # llama.cpp 7b923e60, greedy, same bytes and prompt, excluding its EOS display marker.
        check(mode, gguf, "tok.gguf", TICKET, output=" Billing, Technical, or Account.")
        check(mode, gguf, "tok.gguf", CHAT, output="Billing.")
        print(f"SmolLM2 {mode}: raw continuation matched; ChatML: Billing.", flush=True)

    for size, runs in ((15, 10), (42, 1), (110, 1)):
        weights = models / f"stories{size}M.bin"
        for _ in range(runs):
            check("avx2", weights, "tok.bpe", "Once upon a time", "--tokenizer.path",
                  models / "tokenizer.bin", output=", there was a little girl named L")
        print(f"TinyStories {size}M: {runs}/{runs} greedy continuations matched", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "unsupported.gguf"
        key = b"general.architecture"
        bad.write_bytes(struct.pack("<4sIQQQ", b"GGUF", 3, 0, 1, len(key)) + key +
                        struct.pack("<IQ", 8, 5) + b"qwen3" + bytes(32))
        for mode in MODES:
            check(mode, bad, "tok.byte", TICKET, error="GGUF architecture 'qwen3' not supported")
        bad.write_bytes(b"GGUF\x03\0\0\0")
        for mode in MODES:
            check(mode, bad, "tok.gguf", TICKET, error="truncated header")
        check("ref", models / "stories15M.bin", "tok.bpe", "Once upon a time",
              "--tokenizer.path", bad, error="truncated at token")
        print("Unsupported architecture, truncated GGUF and wrong tokenizer: normal exit 1")


if __name__ == "__main__":
    main()
