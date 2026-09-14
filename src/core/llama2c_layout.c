#define _GNU_SOURCE
#include "prism/prism.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

float prism_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    int e = (h >> 10) & 31;
    uint32_t m = h & 0x3ffu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = -1;
            do { m <<= 1; e++; } while (!(m & 0x400u));
            u = s | ((uint32_t)(127 - 15 + e) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((uint32_t)(e - 15 + 127) << 23) | (m << 13);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

uint16_t prism_f32_to_f16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int ex = (int)((u >> 23) & 0xff);
    uint32_t m = u & 0x7fffffu;
    if (ex == 0xff) return (uint16_t)(s | 0x7c00u | (m ? 0x200u : 0));
    int e = ex - 127 + 15;
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000u;
        int sh = 14 - e;
        uint32_t half = m >> sh, rem = m & ((1u << sh) - 1);
        if (rem > (1u << (sh - 1)) || (rem == (1u << (sh - 1)) && (half & 1))) half++;
        return (uint16_t)(s | half);
    }
    uint32_t man = m >> 13, rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (man & 1))) man++;
    if (man == 0x400u) { man = 0; e++; }
    return (uint16_t)(s | ((uint32_t)e << 10) | man);
}

static const float PRISM_E2M1[8] = { 0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f };

static int e2m1_encode(float v) {
    if (v <= 0.25f) return 0;
    if (v <= 0.75f) return 1;
    if (v <= 1.25f) return 2;
    if (v <= 1.75f) return 3;
    if (v <= 2.5f) return 4;
    if (v <= 3.5f) return 5;
    if (v <= 5.f) return 6;
    return 7;
}

size_t prism_mxfp4_bytes(int n, int d) { return (size_t)(n / 32) * 17 * d; }

void prism_dotv_mxfp4(float *out, const void *w, const float *x, int n, int d) {
    const uint8_t *W = w;
    const size_t row_bytes = (size_t)(n / 32) * 17;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < d; j++) {
        const uint8_t *row = W + (size_t)j * row_bytes;
        float acc = 0.f;
        for (int b = 0; b < n; b += 32) {
            float scale = ldexpf(1.f, (int)row[0] - 127);
            const uint8_t *q = row + 1;
            float sum = 0.f;
            for (int i = 0; i < 16; i++) {
                int lo = q[i] & 0xF, hi = q[i] >> 4;
                float v0 = (lo & 8) ? -PRISM_E2M1[lo & 7] : PRISM_E2M1[lo];
                float v1 = (hi & 8) ? -PRISM_E2M1[hi & 7] : PRISM_E2M1[hi];
                sum += v0 * x[b + 2 * i] + v1 * x[b + 2 * i + 1];
            }
            acc += scale * sum;
            row += 17;
        }
        out[j] = acc;
    }
}

void prism_quantize_mxfp4(void *dst, const float *src, int n, int d) {
    uint8_t *out = dst;
    for (int j = 0; j < d; j++) {
        const float *row = src + (size_t)j * n;
        for (int b = 0; b < n; b += 32) {
            float amax = 0.f;
            for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(row[b + i]));

            int e = 0;
            if (amax > 0.f) {
                e = (int)ceilf(log2f(amax / 6.f));
                if (e < -127) e = -127;
                if (e > 127) e = 127;
            }
            out[0] = (uint8_t)(e + 127);
            float inv = ldexpf(1.f, -e);
            for (int i = 0; i < 16; i++) {
                int lo = e2m1_encode(fabsf(row[b + 2 * i]) * inv);
                int hi = e2m1_encode(fabsf(row[b + 2 * i + 1]) * inv);
                if (row[b + 2 * i] < 0.f) lo |= 8;
                if (row[b + 2 * i + 1] < 0.f) hi |= 8;
                out[1 + i] = (uint8_t)(lo | (hi << 4));
            }
            out += 17;
        }
    }
}

static void scan_log(prism_host *h, const char *path, const char *msg) {
    if (h) h->log(h, PRISM_LOG_ERROR, "model: %s: %s", path, msg);
    else fprintf(stderr, "prism: %s: %s\n", path, msg);
}

int prism_llama2c_scan(prism_host *h, const char *path, prism_llama2c_info *out) {
    FILE *f = fopen(path, "rb");
    if (!f) { scan_log(h, path, "cannot open file"); return -1; }
    int32_t hdr[9];
    if (fread(hdr, 4, 9, f) != 9) { scan_log(h, path, "truncated header"); fclose(f); return -1; }
    int dim, hidden, nl, nh, nkv, vocab, seq, version, shared = 0;
    if (hdr[0] == 0x616b3432) {
        version = hdr[1];
        if (version >= 2) {
            scan_log(h, path, "checkpoint version >= 2 (embedded vocab) not supported; use a v0/v1 file");
            fclose(f);
            return -1;
        }
        dim = hdr[2]; hidden = hdr[3]; nl = hdr[4]; nh = hdr[5];
        nkv = hdr[6]; vocab = hdr[7]; seq = hdr[8];
        if (version >= 1) {
            int32_t s;
            if (fread(&s, 4, 1, f) != 1) { scan_log(h, path, "truncated header"); fclose(f); return -1; }
            shared = s ? 1 : 0;
        }
    } else {

        version = 0;
        dim = hdr[0]; hidden = hdr[1]; nl = hdr[2]; nh = hdr[3];
        nkv = hdr[4]; vocab = hdr[5]; seq = hdr[6];
        if (fseek(f, 28, SEEK_SET) != 0) { scan_log(h, path, "cannot seek past legacy header"); fclose(f); return -1; }
    }
    if (nh <= 0 || nkv <= 0 || nh % nkv != 0 || dim % nh != 0 || dim <= 0 || hidden <= 0 ||
        vocab <= 0 || seq <= 0) {
        scan_log(h, path, "invalid hyperparams");
        fclose(f);
        return -1;
    }
    int head = dim / nh, kv_dim = nkv * head;
    long long L = nl;

    long long base = (long long)vocab * dim + L * dim + L * (long long)dim * dim
                   + 2LL * L * dim * kv_dim + L * (long long)dim * dim + L * dim
                   + 3LL * L * (long long)hidden * dim + dim;
    long long freq = (long long)seq * head;
    long long wcls = (long long)vocab * dim;
    size_t data_off = (size_t)ftell(f);
    fseek(f, 0, SEEK_END);
    long long fsize = ftell(f);
    fclose(f);

    long long remain = (fsize - (long long)data_off) / 4;
    long long cand[2][2] = {
        { base + freq, base + freq + wcls },
        { base,        base + wcls },
    };
    int hi = 1;
    int match_f = -1, match_s = -1, nmatch = 0;
    for (int fi = 0; fi <= hi; fi++)
        for (int si = 0; si < 2; si++)
            if (cand[fi][si] == remain) { match_f = fi; match_s = si; nmatch++; }
    if (nmatch == 0) {
        char msg[160];
        snprintf(msg, sizeof msg, "size %lld floats matches no known layout (expected %lld or %lld)",
                 remain, cand[0][1], cand[1][1]);
        scan_log(h, path, msg);
        return -1;
    }
    if (nmatch > 1) {
        if (h) h->log(h, PRISM_LOG_WARN, "model: %s: ambiguous layout, using freq_cis variant", path);
        match_f = 0;
    }

    if (version < 1) shared = !match_s;

    out->version = version;
    out->dim = dim; out->hidden_dim = hidden; out->n_layers = nl;
    out->n_heads = nh; out->n_kv_heads = nkv; out->vocab_size = vocab; out->seq_len = seq;
    out->shared_classifier = shared;
    out->has_freq_cis = match_f;
    out->data_offset = data_off;
    out->n_weight_floats = remain;
    return 0;
}

size_t prism_q8_row_bytes(long long n) {
    if (n <= 0 || n % 32 != 0) return 0;
    return (size_t)(n / 32) * 34;
}

int prism_pack_tensor_list(const prism_llama2c_info *li, prism_pack_tensor *t, int *n_out) {
    long long kv = (long long)li->n_kv_heads * (li->dim / li->n_heads);
    long long L = li->n_layers;
    int i = 0;
    t[i++] = (prism_pack_tensor){ "tok_emb",   li->dim,         li->vocab_size, (long long)li->vocab_size * li->dim, 1 };
    t[i++] = (prism_pack_tensor){ "rms_att",   li->dim,         L,              li->dim * L,                         0 };
    t[i++] = (prism_pack_tensor){ "wq",        li->dim,         L * li->dim,    L * (long long)li->dim * li->dim,    1 };
    t[i++] = (prism_pack_tensor){ "wk",        li->dim,         L * kv,         L * (long long)li->dim * kv,         1 };
    t[i++] = (prism_pack_tensor){ "wv",        li->dim,         L * kv,         L * (long long)li->dim * kv,         1 };
    t[i++] = (prism_pack_tensor){ "wo",        li->dim,         L * li->dim,    L * (long long)li->dim * li->dim,    1 };
    t[i++] = (prism_pack_tensor){ "rms_ffn",   li->dim,         L,              li->dim * L,                         0 };
    t[i++] = (prism_pack_tensor){ "w1",        li->dim,         L * li->hidden_dim, L * (long long)li->dim * li->hidden_dim, 1 };
    t[i++] = (prism_pack_tensor){ "w2",        li->hidden_dim,  L * li->dim,    L * (long long)li->dim * li->hidden_dim, 1 };
    t[i++] = (prism_pack_tensor){ "w3",        li->dim,         L * li->hidden_dim, L * (long long)li->hidden_dim * li->dim, 1 };
    t[i++] = (prism_pack_tensor){ "rms_final", li->dim,         1,              li->dim,                             0 };
    if (!li->shared_classifier)
        t[i++] = (prism_pack_tensor){ "wcls", li->dim, li->vocab_size, (long long)li->vocab_size * li->dim, 1 };
    *n_out = i;
    return 0;
}

static size_t quant_row_q8(uint8_t *dst, const float *row, long long n) {
    uint8_t *out = dst;
    for (long long b = 0; b < n; b += 32) {
        float amax = 0.f;
        for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(row[b + i]));
        float dd = amax > 0.f ? amax / 127.f : 1.f;
        uint16_t dh = prism_f32_to_f16(dd);
        memcpy(out, &dh, 2);
        int8_t *q = (int8_t *)(out + 2);
        for (int i = 0; i < 32; i++) {
            float scaled = row[b + i] / dd;
            int v = scaled >= 0 ? (int)(scaled + 0.5f) : (int)(scaled - 0.5f);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            q[i] = (int8_t)v;
        }
        out += 34;
    }
    return (size_t)(n / 32) * 34;
}

int prism_pack_quantize_q8(prism_host *h, const char *in_path, const char *out_path) {
    prism_llama2c_info li;
    if (prism_llama2c_scan(h, in_path, &li) != 0) return -1;

    int fd = open(in_path, O_RDONLY);
    if (fd < 0) { scan_log(h, in_path, "cannot open for mmap"); return -1; }
    void *map = mmap(NULL, (size_t)li.n_weight_floats * 4 + li.data_offset, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (map == MAP_FAILED) { scan_log(h, in_path, "mmap failed"); return -1; }
    const float *base = (const float *)((const char *)map + li.data_offset);

    prism_pack_tensor t[PRISM_PACK_MAX_TENSORS];
    int nt;
    prism_pack_tensor_list(&li, t, &nt);

    FILE *o = fopen(out_path, "wb");
    if (!o) { scan_log(h, out_path, "cannot open output"); munmap(map, (size_t)li.n_weight_floats * 4 + li.data_offset); return -1; }
    int32_t hdr[10] = {
        (int32_t)PRISM_PACK_MAGIC, 1, li.shared_classifier,
        li.dim, li.hidden_dim, li.n_layers, li.n_heads, li.n_kv_heads, li.vocab_size, li.seq_len,
    };
    fwrite(hdr, 4, 10, o);

    const float *src = base;
    long long q8_tensors = 0, q8_floats = 0, total_floats = 0;
    uint8_t *rowbuf = NULL;
    size_t rowbuf_cap = 0;
    for (int i = 0; i < nt; i++) {
        int32_t dtype = (t[i].q8_ok && prism_q8_row_bytes(t[i].n)) ? 1 : 0;
        fwrite(&dtype, 4, 1, o);
        total_floats += t[i].nelem;
        if (dtype == 0) {
            fwrite(src, 4, (size_t)t[i].nelem, o);
        } else {
            q8_tensors++;
            q8_floats += t[i].nelem;
            size_t rb = prism_q8_row_bytes(t[i].n);
            if (rb > rowbuf_cap) { rowbuf = realloc(rowbuf, rb); rowbuf_cap = rb; }
            for (long long r = 0; r < t[i].d; r++) {
                quant_row_q8(rowbuf, src + r * t[i].n, t[i].n);
                fwrite(rowbuf, 1, rb, o);
            }
        }
        src += t[i].nelem;
    }
    free(rowbuf);
    fclose(o);
    munmap(map, (size_t)li.n_weight_floats * 4 + li.data_offset);

    long long out_bytes = 40 + nt * 4 + (total_floats - q8_floats) * 4 + q8_floats / 32 * 34;
    if (h) h->log(h, PRISM_LOG_INFO,
                  "pack: %s → %s: %lld/%lld tensors quantized (%.1f%% of weights), ~%.1fx smaller",
                  in_path, out_path, q8_tensors, (long long)nt,
                  100.0 * q8_floats / total_floats,
                  (double)total_floats * 4 / out_bytes);
    return 0;
}
