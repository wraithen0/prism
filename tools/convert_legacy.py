"""Convert legacy (pre-magic) llama2.c checkpoints to the modern v1 format.

Legacy karpathy exports (e.g. the original stories15M.bin / stories260K.bin on
HF tinyllamas) start directly with 7 config ints (dim, hidden, n_layers,
n_heads, n_kv_heads, vocab, seq_len) and no magic/version/shared flag, and may
or may not carry the legacy freq_cis tables or a separate classifier.

Layout is detected empirically: export.py initializes every rmsnorm weight to
exactly 1.0, so the ones-runs locate the section boundaries:
    [tok][rms_att(1s)][wq][wk][wv][wo][rms_ffn(1s)][w1][w2][w3][rms_final(1s)][freq?][wcls?]

Usage: convert_legacy.py <legacy.bin> <out.v1.bin>
"""
import array
import struct
import sys

def find_run(a, start, value=1.0, maxlen=None):
    """length of the run of `value` starting at index `start`"""
    n = len(a)
    limit = n if maxlen is None else min(n, start + maxlen)
    i = start
    while i < limit and a[i] == value:
        i += 1
    return i - start

def main(src, dst):
    raw = open(src, "rb").read()
    hdr = struct.unpack("<7i", raw[:28])
    dim, hidden, n_layers, n_heads, n_kv, vocab, seq = hdr
    a = array.array("f")
    a.frombytes(raw[28:])
    n = len(a)
    head = dim // n_heads
    kv_dim = n_kv * head
    print(f"legacy {src}: dim={dim} hidden={hidden} layers={n_layers} heads={n_heads} "
          f"kv={n_kv} vocab={vocab} seq={seq}, {n} weight floats")

    tok_end = vocab * dim
    rms_att_end = tok_end + n_layers * dim
    wq_end = rms_att_end + n_layers * dim * dim
    wk_end = wq_end + n_layers * dim * kv_dim
    wv_end = wk_end + n_layers * dim * kv_dim
    wo_end = wv_end + n_layers * dim * dim
    rms_ffn_start, rms_ffn_end = wo_end, wo_end + n_layers * dim
    w1_end = rms_ffn_end + n_layers * hidden * dim
    w2_end = w1_end + n_layers * dim * hidden
    w3_end = w2_end + n_layers * hidden * dim
    rms_final_start, rms_final_end = w3_end, w3_end + dim
    for name, s, e in (("rms_att", tok_end, rms_att_end),
                       ("rms_ffn", rms_ffn_start, rms_ffn_end)):
        m = sum(a[s:e]) / (e - s)
        assert 0.5 < m < 2.0, f"{name} at {s}: mean {m:.3f} not near 1.0"
        print(f"  {name}: [{s},{e}) mean {m:.3f}")

    m = sum(a[rms_final_start:rms_final_end]) / dim
    print(f"  rms_final: [{rms_final_start},{rms_final_end}) mean {m:.3f}")

    rest = n - rms_final_end
    freq = seq * head
    wcls = vocab * dim
    if rest == freq + wcls:
        has_freq, shared = True, False
    elif rest == freq:
        has_freq, shared = True, True
    elif rest == wcls:
        has_freq, shared = False, False
    elif rest == 0:
        has_freq, shared = False, True
    else:
        raise SystemExit(f"unrecognized tail: {rest} floats (freq={freq}, wcls={wcls})")

    print(f"  freq_cis: {has_freq}, shared classifier: {shared}")

    with open(dst, "wb") as f:
        f.write(struct.pack("<Ii7ii", 0x616B3432, 1, *hdr, 1 if shared else 0))
        f.write(raw[28:28 + rms_final_end * 4])
        if not shared:
            base = rms_final_end + (freq if has_freq else 0)
            f.write(a[base:base + wcls].tobytes())
    print(f"  wrote {dst} ({rms_final_end} trunk floats, shared={shared})")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
