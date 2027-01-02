#include "prism/prism.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint32_t rs = 42;
static float frand(void) {
    rs = rs * 1664525u + 1013904223u;
    return (float)(rs >> 9) / 4194304.0f - 1.0f;
}

#define DIM 64
#define HID 256
#define NL 2
#define NH 8
#define NKV 4
#define VOCAB 256
#define SEQ 64

static void wstr(FILE *f, const char *s) {
    uint64_t n = strlen(s);
    fwrite(&n, 8, 1, f);
    fwrite(s, 1, n, f);
}
static void wmeta_u32(FILE *f, const char *key, uint32_t v) {
    wstr(f, key);
    uint32_t t = 4;
    fwrite(&t, 4, 1, f);
    fwrite(&v, 4, 1, f);
}
typedef struct {
    char name[64];
    long long ne0, ne1, ne2;
    int rank, type;
    const void *data;
    size_t bytes;
} tent_t;

static void ab32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void ab64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void akey(FILE *f, const char *s) { ab64(f, (uint64_t)strlen(s)); fwrite(s, 1, strlen(s), f); }

static FILE *amake(const char *path, uint64_t nt, uint64_t nkv) {
    FILE *f = fopen(path, "wb");
    assert(f);
    ab32(f, 0x46554747u); ab32(f, 3); ab64(f, nt); ab64(f, nkv);
    return f;
}
static void atensor(FILE *f, const char *name, uint32_t nd, const uint64_t *dims,
                    uint32_t type, uint64_t off) {
    akey(f, name); ab32(f, nd);
    for (uint32_t i = 0; i < nd; i++) ab64(f, dims[i]);
    ab32(f, type); ab64(f, off);
}

static tent_t g_tensors[32];
static int g_nt;

static void add_tensor(const char *name, long long ne0, long long ne1, int type,
                       const void *data, size_t bytes) {
    tent_t *t = &g_tensors[g_nt++];
    snprintf(t->name, sizeof t->name, "%s", name);
    t->ne0 = ne0; t->ne1 = ne1; t->rank = ne1 > 1 ? 2 : 1;
    t->type = type; t->data = data; t->bytes = bytes;
}

static int write_gguf(const char *path, const char *arch, float rope_base, uint32_t heads) {
    FILE *f = amake(path, g_nt, 11);
    wmeta_u32(f, "general.architecture.is_dummy", 0);

    akey(f, "general.architecture");
    ab32(f, 8);
    wstr(f, arch);
    wmeta_u32(f, "llama.embedding_length", DIM);
    wmeta_u32(f, "llama.feed_forward_length", HID);
    wmeta_u32(f, "llama.block_count", NL);
    wmeta_u32(f, "llama.attention.head_count", heads);
    wmeta_u32(f, "llama.attention.head_count_kv", NKV);
    wmeta_u32(f, "llama.vocab_size", VOCAB);
    wmeta_u32(f, "llama.context_length", SEQ);
    akey(f, "llama.rope.freq_base");
    ab32(f, 6);
    fwrite(&rope_base, sizeof(rope_base), 1, f);

    akey(f, "tokenizer.ggml.tokens");
    ab32(f, 9);
    ab32(f, 8);
    ab64(f, VOCAB);
    char tok[16];
    for (int i = 0; i < VOCAB; i++) {
        snprintf(tok, sizeof tok, "t%d", i);
        wstr(f, tok);
    }

    long long off = 0;
    for (int i = 0; i < g_nt; i++) {
        tent_t *t = &g_tensors[i];
        uint64_t dims[4] = { (uint64_t)t->ne0, t->ne1 ? (uint64_t)t->ne1 : 1,
                             t->ne2 ? (uint64_t)t->ne2 : 1, 1 };
        off = (off + 31) / 32 * 32;
        atensor(f, t->name, (uint32_t)t->rank, dims, (uint32_t)t->type, (uint64_t)off);
        off += (long long)t->bytes;
    }

    for (int i = 0; i < g_nt; i++) {
        long cur = ftell(f);
        while (cur++ % 32) fputc(0, f);
        fwrite(g_tensors[i].data, 1, g_tensors[i].bytes, f);
    }
    fclose(f);
    return 0;
}

static prism_runtime *boot_model(const char *path, int backend) {
    static char *names[] = {"kernel.ref", "kernel.avx2", "kernel.sse2", "kernel.avx512",
                            "kernel.auto", "kernel.avx512", "kernel.auto"};
    char *argv[] = {"test_gguf_weights", "--boot.plugins",
                    "kernel.ref,kernel.avx2,kernel.sse2,kernel.avx512,model.llama2c",
                    "--kernels.active", names[backend],
                    "--model.path", (char *)path, "--log.level", "warn",
                    "--kernels.vnni", backend == 5 ? "0" : "1",
                    "--model.kv_q8", backend == 6 ? "1" : "0", NULL};
    return prism_boot(13, argv);
}

static void check_batch(const char *path, int backend) {
    prism_runtime *rt = boot_model(path, backend);
    assert(rt);
    prism_host *h = prism_runtime_host(rt);
    prism_service *s = h->require(h, "model.llama2c.v2");
    const prism_model_iface_v2 *m = s->iface;
    int ids[SEQ], pos[SEQ];
    float expected[SEQ][VOCAB], actual[VOCAB];
    for (int i = 0; i < SEQ; i++) {
        ids[i] = (i * 13 + 7) % VOCAB;
        pos[i] = i;
        const float *result = m->forward(s->state, ids[i], i);
        assert(result);
        memcpy(expected[i], result, sizeof actual);
    }
    for (int chunk = 3; chunk <= SEQ; chunk = chunk == 3 ? 8 : chunk * 2) {
        m->reset(s->state);
        for (int start = 0; start < SEQ;) {
            int n = chunk < SEQ - start ? chunk : SEQ - start;
            assert(!m->forward_batch(s->state, ids + start, pos + start, NULL, n, actual));
            start += n;
            assert(!memcmp(actual, expected[start - 1], sizeof actual));
            if (start < SEQ) {
                const float *next = m->forward(s->state, ids[start], start);
                assert(next && !memcmp(next, expected[start], sizeof actual));
                start++;
            }
        }
    }
    prism_shutdown(rt);
}

static void last_logits(const char *path, int avx2, int shared, float out[VOCAB]) {
    prism_runtime *rt = boot_model(path, avx2);
    assert(rt);
    prism_host *h = prism_runtime_host(rt);
    prism_service *ms = h->require(h, "model.llama2c");
    const prism_model_iface *mi = ms->iface;
    assert(mi->meta(ms->state)->shared_classifier == shared);
    const float *logits = NULL;
    for (int pos = 0; pos < 5; pos++) {
        logits = mi->forward(ms->state, "hello"[pos], pos);
        assert(logits);
    }
    memcpy(out, logits, VOCAB * sizeof(float));
    prism_shutdown(rt);
}

static void check_packed_down(const char *path, tent_t *down) {
    const int types[] = {6, 7, 12, 13};
    const int bytes[] = {22, 24, 144, 176};
    uint8_t packed[DIM * HID / 32 * 24];
    float fp[DIM][HID], expected[VOCAB], actual[VOCAB];
    for (int t = 0; t < 4; t++) {
        int width = t < 2 ? 32 : 256;
        size_t len = sizeof(fp) / sizeof(float) / width * bytes[t];
        assert(prism_gguf_tensor_bytes(types[t], DIM * HID) == (long long)len);
        assert(prism_gguf_tensor_bytes(types[t], width - 1) == -1);
        memset(packed, 0, len);
        for (int r = 0; r < DIM; r++) {
            for (int j = 0; j < HID; j++) {
                uint8_t *p = packed + (r * HID + j) / width * bytes[t];
                int q = (j * 11 + r * 3) % (t == 2 ? 16 : 32);
                if (t < 2) {
                    p[1] = 0x1c; /* 1/256 */
                    if (t) p[3] = 0xa8; /* -1/32 */
                    p[2 + t * 2 + j % 32 / 8] |= (q >> 4) << (j % 8);
                    p[6 + t * 2 + j % 16] |= (q & 15) << (j % 32 / 16 * 4);
                    fp[r][j] = (q - (t ? 8 : 16)) / 256.f;
                } else {
                    int g = j / 32, sc = 5 + g * 8, min = 63 - g * 7;
                    p[1] = 0x04; /* 1/16384 */
                    p[3] = 0x10; /* 1/2048 */
                    if (g < 4) {
                        p[4 + g] = sc;
                        p[8 + g] = min;
                    } else {
                        p[g] |= (sc >> 4) << 6;
                        p[g + 4] |= (min >> 4) << 6;
                        p[g + 8] = (sc & 15) | ((min & 15) << 4);
                    }
                    if (t == 3) p[16 + j % 32] |= (q >> 4) << g;
                    p[(t == 3 ? 48 : 16) + j / 64 * 32 + j % 32] |= (q & 15) << (g % 2 * 4);
                    fp[r][j] = sc * q / 16384.f - min / 2048.f;
                }
            }
        }
        down->type = 0; down->bytes = sizeof(fp); down->data = fp;
        assert(write_gguf(path, "llama", 100000.f, NH) == 0);
        last_logits(path, 0, 1, expected);
        down->type = types[t]; down->bytes = len; down->data = packed;
        assert(write_gguf(path, "llama", 100000.f, NH) == 0);
        last_logits(path, 0, 1, actual);
        for (int i = 0; i < VOCAB; i++) assert(fabsf(actual[i] - expected[i]) < 1e-6f);
        if (t >= 2) {
            if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
                check_batch(path, 0);
                check_batch(path, 1);
                check_batch(path, 4);
                check_batch(path, 6);
            }
            for (int k = 1; k <= 5; k++) {
                if (k == 1 && !(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))) continue;
                if ((k == 3 || k == 5) && !__builtin_cpu_supports("avx512f")) continue;
                last_logits(path, k, 1, actual);
                for (int i = 0; i < VOCAB; i++) assert(fabsf(actual[i] - expected[i]) < 1e-4f);
            }
        }
    }
}

static void check_mixed_gguf(const char *path, const void *emb_q8) {
    tent_t *token = &g_tensors[0], *down = NULL, *output = &g_tensors[g_nt - 1];
    for (int i = 0; i < g_nt; i++)
        if (!strcmp(g_tensors[i].name, "blk.0.ffn_down.weight")) down = &g_tensors[i];
    assert(down && !strcmp(output->name, "output.weight"));
    const tent_t orig_token = *token, orig_down = *down;
    float fp32[DIM][HID], expected[VOCAB], actual[VOCAB], shorter_rope[VOCAB];
    uint8_t q4_1[2][DIM][HID / 32][20];
    for (int r = 0; r < DIM; r++) {
        for (int b = 0; b < HID / 32; b++) {
            uint8_t *q = q4_1[0][r][b];
            /* Exact half values d=1/128 and m=-1/16, with asymmetric low/high nibbles. */
            memcpy(q, (uint8_t[]){0x00, 0x20, 0x00, 0xac}, 4);
            for (int i = 0; i < 16; i++) {
                int lo = (i + r + b) % 16, hi = (3 * i + 2 * r + b) % 16;
                q[4 + i] = (uint8_t)(lo | (hi << 4));
                fp32[r][32 * b + i] = (lo - 8) / 128.0f;
                fp32[r][32 * b + 16 + i] = (hi - 8) / 128.0f;
            }
        }
    }
    memcpy(q4_1[1], q4_1[0], sizeof(q4_1[0]));
    token->type = PRISM_GGUF_T_Q8_0;
    token->data = emb_q8;
    token->bytes = (size_t)VOCAB * (DIM / 32) * 34;
    g_nt--; /* Omitting the output is the only way to request tied embeddings. */
    check_packed_down(path, down);
    *down = orig_down;
    down->data = fp32;
    assert(write_gguf(path, "llama", 9.0f, NH) == 0);
    last_logits(path, 0, 1, shorter_rope);
    assert(write_gguf(path, "llama", 100000.0f, NH) == 0);
    last_logits(path, 0, 1, expected);
    double rope_delta = 0;
    for (int i = 0; i < VOCAB; i++) rope_delta += fabs(expected[i] - shorter_rope[i]);
    assert(rope_delta > 0.001);

    down->type = PRISM_GGUF_T_Q4_1;
    down->data = q4_1;
    down->bytes = sizeof(q4_1[0]);
    assert(write_gguf(path, "llama", 100000.0f, NH) == 0);
    last_logits(path, 0, 1, actual);
    for (int i = 0; i < VOCAB; i++) assert(fabsf(actual[i] - expected[i]) < 1e-6f);
#if defined(__x86_64__) && defined(__GNUC__)
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        last_logits(path, 1, 1, actual);
        for (int i = 0; i < VOCAB; i++) assert(fabsf(actual[i] - expected[i]) < 1e-4f);
    }
#endif
    for (int i = 0; i < g_nt; i++) g_tensors[i].rank = 4;
    assert(write_gguf(path, "llama", 100000.0f, NH) == 0);
    last_logits(path, 0, 1, actual);
    for (int i = 0; i < VOCAB; i++) assert(fabsf(actual[i] - expected[i]) < 1e-6f);
    for (int i = 0; i < g_nt; i++) g_tensors[i].rank = g_tensors[i].ne1 > 1 ? 2 : 1;

    uint16_t bf16[DIM][HID];
    for (int r = 0; r < DIM; r++) {
        for (int c = 0; c < HID; c++) {
            uint32_t bits;
            memcpy(&bits, &fp32[r][c], sizeof(bits));
            bf16[r][c] = (uint16_t)(bits >> 16);
        }
    }
    down->type = 30; /* GGML BF16, independent of Prism's enum. */
    down->data = bf16;
    down->bytes = sizeof(bf16);
    assert(write_gguf(path, "llama", 100000.0f, NH) == 0);
    last_logits(path, 0, 1, actual);
    for (int i = 0; i < VOCAB; i++) assert(fabsf(actual[i] - expected[i]) < 1e-6f);
    down->type = PRISM_GGUF_T_Q4_1;
    down->data = q4_1;
    down->bytes = sizeof(q4_1[0]);

    assert(write_gguf(path, "unsupported", 100000.0f, NH) == 0);
    assert(!boot_model(path, 0));
    assert(write_gguf(path, "llama", 100000.0f, 0) == 0);
    assert(!boot_model(path, 0));
    down->ne0 = HID - 1; /* Elements still divide by the block length; individual rows do not. */
    assert(write_gguf(path, "llama", 100000.0f, NH) == 0);
    assert(!boot_model(path, 0));
    down->ne0 = HID;
    down->rank = 3;
    down->ne2 = 2; /* Same leading dimensions, fully backed, but not logically a matrix. */
    down->bytes = sizeof(q4_1);
    assert(write_gguf(path, "llama", 100000.0f, NH) == 0);
    assert(!boot_model(path, 0));
    down->rank = 2;
    down->ne2 = 1;
    down->bytes = sizeof(q4_1[0]);
    snprintf(down->name, sizeof(down->name), "blk.0.ffn_other.weight");
    assert(write_gguf(path, "llama", 100000.0f, NH) == 0);
    assert(!boot_model(path, 0));
    *down = orig_down;

    g_nt++;
    output->type = 12; /* Q4_K cannot represent a 64-column row, even with enough total bytes. */
    assert(write_gguf(path, "llama", 100000.0f, NH) == 0);
    assert(!boot_model(path, 0));
    output->type = 34; /* GGML TQ1_0, not BF16. */
    assert(write_gguf(path, "llama", 100000.0f, NH) == 0);
    assert(!boot_model(path, 0));
    output->type = PRISM_GGUF_T_F32;
    output->bytes--;
    assert(write_gguf(path, "llama", 100000.0f, NH) == 0);
    assert(!boot_model(path, 0));
    output->bytes++;
    *token = orig_token;
}

static void check_cli_error(const char *path) {
    /* Default discovery must start dense auto dispatch even with other model plugins installed. */
    char *argv[] = {"test_gguf_cli", "--model.path", (char *)path, "--log.level", "warn", NULL};
    prism_runtime *rt = prism_boot(5, argv);
    assert(rt);
    prism_host *h = prism_runtime_host(rt);
    prism_service *io = h->require(h, "io.cli");
    char prompt[SEQ + 1];
    memset(prompt, 'a', SEQ);
    prompt[SEQ] = 0;
    assert(((const prism_io_iface *)io->iface)->run(io->state, prompt) == 1);
    prism_shutdown(rt);
}

#define MAXCAP 64
static int cap_ids[MAXCAP], cap_n;
static void on_token(void *ud, const prism_event *ev) {
    (void)ud;
    const prism_token_evt *t = ev->data;
    if (cap_n < MAXCAP) cap_ids[cap_n++] = t->token;
}

int main(void) {

    long long q8b = DIM / 32 * 34;
    float *emb = malloc((size_t)VOCAB * DIM * 4);
    float *wq = malloc((size_t)NL * DIM * DIM * 4);
    float *wk = malloc((size_t)NL * DIM * NKV * (DIM / NH) * 4);
    float *wv = malloc((size_t)NL * DIM * NKV * (DIM / NH) * 4);
    float *wo = malloc((size_t)NL * DIM * DIM * 4);
    float *w1 = malloc((size_t)NL * HID * DIM * 4);
    float *w2 = malloc((size_t)NL * DIM * HID * 4);
    float *w3 = malloc((size_t)NL * HID * DIM * 4);
    float *norms = malloc((size_t)(2 * NL + 1) * DIM * 4);
    void *wq_q8 = malloc((size_t)NL * DIM * q8b);
    void *wk_q4 = malloc((size_t)NL * (long long)DIM * NKV * (DIM / NH) / 32 * 18);
    void *emb_q8 = malloc((size_t)VOCAB * q8b);
    assert(emb_q8);
    assert(emb && wq && wk && wv && wo && w1 && w2 && w3 && norms && wq_q8 && wk_q4);

    for (int i = 0; i < VOCAB * DIM; i++) emb[i] = frand() * 0.1f;
    for (int i = 0; i < NL * DIM * DIM; i++) wq[i] = frand() * 0.05f;
    for (int i = 0; i < NL * DIM * NKV * (DIM / NH); i++) wk[i] = frand() * 0.05f;
    for (int i = 0; i < NL * DIM * NKV * (DIM / NH); i++) wv[i] = frand() * 0.05f;
    for (int i = 0; i < NL * DIM * DIM; i++) wo[i] = frand() * 0.05f;
    for (int i = 0; i < NL * HID * DIM; i++) w1[i] = frand() * 0.05f;
    for (int i = 0; i < NL * DIM * HID; i++) w2[i] = frand() * 0.05f;
    for (int i = 0; i < NL * HID * DIM; i++) w3[i] = frand() * 0.05f;
    for (int i = 0; i < (2 * NL + 1) * DIM; i++) norms[i] = 1.0f;

    char *bargs[] = { "test_gguf", "--boot.plugins", "kernel.ref", NULL };
    prism_runtime *rt0 = prism_boot(3, bargs);
    assert(rt0);
    prism_host *h0 = prism_runtime_host(rt0);
    prism_service *ks = h0->require(h0, "kernel.ref");
    const prism_kernels *K = ks->iface;
    K->quantize_q8_0(wq_q8, wq, DIM, NL * DIM);
    K->quantize_q8_0(emb_q8, emb, DIM, VOCAB);
    K->quantize_q4_0(wk_q4, wk, DIM, NL * NKV * (DIM / NH));
    prism_shutdown(rt0);

    long long kv = NKV * (DIM / NH);
    add_tensor("token_embd.weight", DIM, VOCAB, 0, emb, (size_t)VOCAB * DIM * 4);
    add_tensor("blk.0.attn_q.weight", DIM, DIM, 8, wq_q8, (size_t)DIM * q8b);
    add_tensor("blk.1.attn_q.weight", DIM, DIM, 8, (const char *)wq_q8 + DIM * q8b, (size_t)DIM * q8b);
    add_tensor("blk.0.attn_k.weight", DIM, kv, 2, wk_q4, (size_t)DIM * kv / 32 * 18);
    add_tensor("blk.1.attn_k.weight", DIM, kv, 2, (const char *)wk_q4 + (size_t)DIM * kv / 32 * 18,
               (size_t)DIM * kv / 32 * 18);
    add_tensor("blk.0.attn_v.weight", DIM, kv, 0, wv, (size_t)DIM * kv * 4);
    add_tensor("blk.1.attn_v.weight", DIM, kv, 0, wv + (size_t)DIM * kv, (size_t)DIM * kv * 4);
    add_tensor("blk.0.attn_output.weight", DIM, DIM, 0, wo, (size_t)DIM * DIM * 4);
    add_tensor("blk.1.attn_output.weight", DIM, DIM, 0, wo + (size_t)DIM * DIM, (size_t)DIM * DIM * 4);
    add_tensor("blk.0.ffn_gate.weight", DIM, HID, 0, w1, (size_t)DIM * HID * 4);
    add_tensor("blk.1.ffn_gate.weight", DIM, HID, 0, w1 + (size_t)DIM * HID, (size_t)DIM * HID * 4);
    add_tensor("blk.0.ffn_down.weight", HID, DIM, 0, w2, (size_t)DIM * HID * 4);
    add_tensor("blk.1.ffn_down.weight", HID, DIM, 0, w2 + (size_t)DIM * HID, (size_t)DIM * HID * 4);
    add_tensor("blk.0.ffn_up.weight", DIM, HID, 0, w3, (size_t)DIM * HID * 4);
    add_tensor("blk.1.ffn_up.weight", DIM, HID, 0, w3 + (size_t)DIM * HID, (size_t)DIM * HID * 4);
    add_tensor("blk.0.attn_norm.weight", DIM, 0, 0, norms, (size_t)DIM * 4);
    add_tensor("blk.1.attn_norm.weight", DIM, 0, 0, norms + DIM, (size_t)DIM * 4);
    add_tensor("blk.0.ffn_norm.weight", DIM, 0, 0, norms + 2 * DIM, (size_t)DIM * 4);
    add_tensor("blk.1.ffn_norm.weight", DIM, 0, 0, norms + 3 * DIM, (size_t)DIM * 4);
    add_tensor("output_norm.weight", DIM, 0, 0, norms + 4 * DIM, (size_t)DIM * 4);
    add_tensor("output.weight", DIM, VOCAB, 0, emb, (size_t)VOCAB * DIM * 4);

    char path[] = "/tmp/prism-test-gguf.XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    assert(write_gguf(path, "llama", 10000.0f, NH) == 0);

    prism_gguf *g = NULL;
    assert(prism_gguf_open(NULL, path, &g) == 0);
    assert(prism_gguf_i64(g, "llama.embedding_length", -1) == DIM);
    assert(prism_gguf_i64(g, "llama.attention.head_count_kv", -1) == NKV);
    assert(prism_gguf_i64(g, "llama.nonexistent", 42) == 42);
    assert(strcmp(prism_gguf_str(g, "general.architecture", ""), "llama") == 0);
    const void *p;
    int ty;
    long long n0, n1;
    assert(prism_gguf_tensor(g, "token_embd.weight", &p, &ty, &n0, &n1) == 0);
    assert(ty == 0 && n0 == DIM && n1 == VOCAB);
    assert(prism_gguf_tensor(g, "blk.0.attn_q.weight", &p, &ty, &n0, &n1) == 0);
    assert(ty == 8 && n0 == DIM && n1 == DIM);
    assert(prism_gguf_tensor(g, "nope.weight", &p, &ty, &n0, &n1) == -1);

    int et;
    long long cnt;
    const void *pl;
    assert(prism_gguf_array(g, "tokenizer.ggml.tokens", &et, &cnt, &pl) == 0);
    assert(et == 8 && cnt == VOCAB);
    int slen;
    const char *last = prism_gguf_str_at(pl, VOCAB - 1, &slen);
    assert(slen == 4 && memcmp(last, "t255", 4) == 0);
    assert(prism_gguf_str_at(pl, 0, &slen) == (const char *)pl + 8);
    assert(prism_gguf_array(g, "no.such.array", &et, &cnt, &pl) == -1);
    assert(prism_gguf_array(g, "llama.vocab_size", &et, &cnt, &pl) == -1);
    prism_gguf_close(g);

    char *args[] = {
        "test_gguf",
        "--boot.plugins", "kernel.ref,model.llama2c,tok.byte,sampler.basic,loop.generate",
        "--model.path", (char *)path,
        "--tokenizer.active", "tok.byte",
        "--sampler.temperature", "0",
        "--generate.max_new", "8",
        "--log.level", "warn",
        NULL,
    };
    int nargs = 0;
    while (args[nargs]) nargs++;
    prism_runtime *rt = prism_boot(nargs, args);
    assert(rt && "boot with GGUF model failed");
    prism_host *h = prism_runtime_host(rt);
    cap_n = 0;
    h->on(h, "token", on_token, NULL);
    prism_service *ls = h->require(h, "loop.generate");
    int r = ((const prism_loop_iface *)ls->iface)->generate(ls->state, "hello", 8);
    assert(r == 8 && cap_n == 8);

    prism_service *ms = h->require(h, "model.llama2c");
    const prism_model_meta *meta = ((const prism_model_iface *)ms->iface)->meta(ms->state);
    assert(meta->vocab_size == VOCAB && meta->n_layers == NL && meta->n_kv_heads == NKV);
    int first[MAXCAP];
    memcpy(first, cap_ids, sizeof(int) * 8);

    cap_n = 0;
    r = ((const prism_loop_iface *)ls->iface)->generate(ls->state, "hello", 8);
    assert(r == 8);
    for (int i = 0; i < 8; i++) assert(first[i] == cap_ids[i]);

    prism_shutdown(rt);
    check_cli_error(path);
    check_mixed_gguf(path, emb_q8);
    assert(remove(path) == 0);

    {
        prism_gguf *ax = NULL;
        const void *dp;
        int dt;
        long long m0, m1;
        FILE *f;
        uint64_t d64[2] = { 64, 64 };
        uint64_t d1[1] = { 64 };

        f = amake("/tmp/prism-adv-off.gguf", 1, 0);
        atensor(f, "blk.0.attn_q.weight", 2, d64, 0 , 0x7FFFFFFFFFFFFFFFULL);
        fclose(f);
        assert(prism_gguf_open(NULL, "/tmp/prism-adv-off.gguf", &ax) == 0);
        assert(prism_gguf_tensor(ax, "blk.0.attn_q.weight", &dp, &dt, &m0, &m1) == -1);
        prism_gguf_close(ax);
        remove("/tmp/prism-adv-off.gguf");

        f = amake("/tmp/prism-adv-wrap.gguf", 1, 0);
        atensor(f, "cut.weight", 1, d1, 8 , (uint64_t)-(long long)(96 + 68));
        assert(ftell(f) == 66);
        fclose(f);
        assert(prism_gguf_open(NULL, "/tmp/prism-adv-wrap.gguf", &ax) == 0);
        assert(prism_gguf_tensor(ax, "cut.weight", &dp, &dt, &m0, &m1) == -1);
        prism_gguf_close(ax);
        remove("/tmp/prism-adv-wrap.gguf");

        {
            uint64_t huge[2] = { 0x100000000ULL, 0x100000000ULL };
            f = amake("/tmp/prism-adv-dims.gguf", 1, 0);
            atensor(f, "cut.weight", 2, huge, 0 , 0);
            fclose(f);
            assert(prism_gguf_open(NULL, "/tmp/prism-adv-dims.gguf", &ax) == 0);
            assert(prism_gguf_tensor(ax, "cut.weight", &dp, &dt, &m0, &m1) == -1);
            prism_gguf_close(ax);

            uint64_t neg[1] = { ~0ULL };
            f = amake("/tmp/prism-adv-dim1.gguf", 1, 0);
            atensor(f, "cut.weight", 1, neg, 0, 0);
            fclose(f);
            assert(prism_gguf_open(NULL, "/tmp/prism-adv-dim1.gguf", &ax) == 0);
            assert(prism_gguf_tensor(ax, "cut.weight", &dp, &dt, &m0, &m1) == -1);
            prism_gguf_close(ax);
            remove("/tmp/prism-adv-dims.gguf");
            remove("/tmp/prism-adv-dim1.gguf");
        }

        f = amake("/tmp/prism-adv-trunc.gguf", 1, 0);
        atensor(f, "cut.weight", 1, d1, 8 , 0);
        fclose(f);
        assert(prism_gguf_open(NULL, "/tmp/prism-adv-trunc.gguf", &ax) == 0);
        assert(prism_gguf_tensor(ax, "cut.weight", &dp, &dt, &m0, &m1) == -1);
        prism_gguf_close(ax);
        remove("/tmp/prism-adv-trunc.gguf");

        {
            const char *nm = "edge.weight";
            uint64_t edge_dim[1] = { 8 };
            f = amake("/tmp/prism-adv-fit.gguf", 1, 0);
            atensor(f, nm, 1, edge_dim, 0 , 0);
            long pos = ftell(f);
            assert(pos == 67);
            long ds = (pos + 31) / 32 * 32;
            for (long i = pos; i < ds + 32; i++) fputc(0, f);
            fclose(f);
            assert(prism_gguf_open(NULL, "/tmp/prism-adv-fit.gguf", &ax) == 0);
            assert(prism_gguf_tensor(ax, nm, &dp, &dt, &m0, &m1) == 0);
            assert(m0 == 8 && dt == 0 && ((const char *)dp)[31] == 0);
            prism_gguf_close(ax);
            f = amake("/tmp/prism-adv-short.gguf", 1, 0);
            atensor(f, nm, 1, edge_dim, 0, 0);
            pos = ftell(f);
            ds = (pos + 31) / 32 * 32;
            for (long i = pos; i < ds + 31; i++) fputc(0, f);
            fclose(f);
            assert(prism_gguf_open(NULL, "/tmp/prism-adv-short.gguf", &ax) == 0);
            assert(prism_gguf_tensor(ax, nm, &dp, &dt, &m0, &m1) == -1);
            prism_gguf_close(ax);
            remove("/tmp/prism-adv-fit.gguf");
            remove("/tmp/prism-adv-short.gguf");
        }

        f = amake("/tmp/prism-adv-align.gguf", 1, 1);
        akey(f, "general.alignment");
        ab32(f, 10 );
        ab64(f, 0x7FFFFFFFFFFFFFFFULL);
        atensor(f, "blk.0.attn_q.weight", 2, d64, 0, 0);
        fclose(f);
        assert(prism_gguf_open(NULL, "/tmp/prism-adv-align.gguf", &ax) == 0);
        assert(prism_gguf_tensor(ax, "blk.0.attn_q.weight", &dp, &dt, &m0, &m1) == -1);
        prism_gguf_close(ax);
        remove("/tmp/prism-adv-align.gguf");

        f = amake("/tmp/prism-adv-count.gguf", 10000001, 0);
        fclose(f);
        assert(prism_gguf_open(NULL, "/tmp/prism-adv-count.gguf", &ax) == -1 && ax == NULL);
        f = amake("/tmp/prism-adv-count2.gguf", 1000, 0);
        fclose(f);
        assert(prism_gguf_open(NULL, "/tmp/prism-adv-count2.gguf", &ax) == -1 && ax == NULL);
        remove("/tmp/prism-adv-count.gguf");
        remove("/tmp/prism-adv-count2.gguf");

        f = amake("/tmp/prism-adv-arr.gguf", 0, 1);
        akey(f, "d.arr");
        ab32(f, 9 ); ab32(f, 5 ); ab64(f, 0x4000000000000000ULL);
        fclose(f);
        assert(prism_gguf_open(NULL, "/tmp/prism-adv-arr.gguf", &ax) == -1 && ax == NULL);
        f = amake("/tmp/prism-adv-arr2.gguf", 0, 1);
        akey(f, "d.arr");
        ab32(f, 9); ab32(f, 5); ab64(f, 1ULL << 30);
        fclose(f);
        assert(prism_gguf_open(NULL, "/tmp/prism-adv-arr2.gguf", &ax) == -1 && ax == NULL);
        remove("/tmp/prism-adv-arr.gguf");
        remove("/tmp/prism-adv-arr2.gguf");

        f = amake("/tmp/prism-adv-strt.gguf", 0, 1);
        akey(f, "f.arr");
        ab32(f, 9); ab32(f, 8 ); ab64(f, 2);
        ab64(f, 2); fwrite("ok", 1, 2, f);
        ab64(f, 0x40000000000ULL);
        fclose(f);
        assert(prism_gguf_open(NULL, "/tmp/prism-adv-strt.gguf", &ax) == -1 && ax == NULL);
        remove("/tmp/prism-adv-strt.gguf");

        f = amake("/tmp/prism-adv-deep.gguf", 0, 1);
        akey(f, "e.deep");
        ab32(f, 9);
        for (int i = 0; i < 64; i++) { ab32(f, 9); ab64(f, 1); }
        ab32(f, 4); ab64(f, 0);
        fclose(f);
        assert(prism_gguf_open(NULL, "/tmp/prism-adv-deep.gguf", &ax) == -1 && ax == NULL);
        remove("/tmp/prism-adv-deep.gguf");
        f = amake("/tmp/prism-adv-nest.gguf", 0, 1);
        akey(f, "n.arr");
        ab32(f, 9); ab32(f, 9); ab64(f, 1);
        ab32(f, 7); ab64(f, 2);
        fwrite("hi", 1, 2, f);
        fclose(f);
        assert(prism_gguf_open(NULL, "/tmp/prism-adv-nest.gguf", &ax) == 0);
        {
            int net;
            long long ncnt;
            const void *npl;
            assert(prism_gguf_array(ax, "n.arr", &net, &ncnt, &npl) == 0);
            assert(net == 9 && ncnt == 1);
        }
        prism_gguf_close(ax);
        remove("/tmp/prism-adv-nest.gguf");
    }
    printf("test_gguf OK (mixed Q4_1/Q4_0/Q8_0, tied logits and RoPE parity, %d deterministic tokens, "
           "adversarial GGUF and CLI errors)\n", r);
    free(emb); free(wq); free(wk); free(wv); free(wo);
    free(w1); free(w2); free(w3); free(norms); free(wq_q8); free(wk_q4);
    free(emb_q8);
    return 0;
}
