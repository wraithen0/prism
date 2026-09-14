#include "prism/prism.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rs = 42;
static float frand(void) {
    rs = rs * 1664525u + 1013904223u;
    return (float)(rs >> 9) / 4194304.0f - 1.0f;
}

#define DIM 64
#define HID 128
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
static void wstrv(FILE *f, const char *s) {
    uint64_t n = strlen(s);
    fwrite(&n, 8, 1, f);
    fwrite(s, 1, n, f);
}

static void wtensor(FILE *f, const char *name, long long ne0, long long ne1, int type,
                    const void *data, size_t bytes, long long *cur_off, long long align) {
    wstrv(f, name);
    uint32_t nd = ne1 > 1 ? 2 : 1;
    fwrite(&nd, 4, 1, f);
    uint64_t dims[2] = { (uint64_t)ne0, (uint64_t)ne1 };
    fwrite(dims, 8, (size_t)nd, f);
    fwrite(&type, 4, 1, f);
    *cur_off = (*cur_off + align - 1) / align * align;
    fwrite(cur_off, 8, 1, f);

    (void)data;
    (void)bytes;
    (void)f;
}

typedef struct { char name[64]; long long ne0, ne1; int type; const void *data; size_t bytes; } tent_t;

static void ab32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void ab64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void akey(FILE *f, const char *s) { ab64(f, (uint64_t)strlen(s)); fwrite(s, 1, strlen(s), f); }

static FILE *amake(const char *path, uint64_t nt, uint64_t nkv) {
    FILE *f = fopen(path, "wb");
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
    t->ne0 = ne0; t->ne1 = ne1; t->type = type; t->data = data; t->bytes = bytes;
}

static int write_gguf(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    const long long align = 32;
    uint32_t magic = 0x46554747u, version = 3;

    uint64_t n_tensors = g_nt, n_kv = 10;
    fwrite(&magic, 4, 1, f);
    fwrite(&version, 4, 1, f);
    fwrite(&n_tensors, 8, 1, f);
    fwrite(&n_kv, 8, 1, f);
    wmeta_u32(f, "general.architecture.is_dummy", 0);

    wstrv(f, "general.architecture");
    uint32_t t8 = 8;
    fwrite(&t8, 4, 1, f);
    wstr(f, "llama");
    wmeta_u32(f, "llama.embedding_length", DIM);
    wmeta_u32(f, "llama.feed_forward_length", HID);
    wmeta_u32(f, "llama.block_count", NL);
    wmeta_u32(f, "llama.attention.head_count", NH);
    wmeta_u32(f, "llama.attention.head_count_kv", NKV);
    wmeta_u32(f, "llama.vocab_size", VOCAB);
    wmeta_u32(f, "llama.context_length", SEQ);

    wstrv(f, "tokenizer.ggml.tokens");
    uint32_t t9 = 9;
    fwrite(&t9, 4, 1, f);
    uint32_t te = 8;
    fwrite(&te, 4, 1, f);
    uint64_t tn = VOCAB;
    fwrite(&tn, 8, 1, f);
    char tok[16];
    for (int i = 0; i < VOCAB; i++) {
        snprintf(tok, sizeof tok, "t%d", i);
        wstr(f, tok);
    }

    long long off = 0;
    for (int i = 0; i < g_nt; i++) {
        tent_t *t = &g_tensors[i];
        wstrv(f, t->name);
        uint32_t nd = t->ne1 > 1 ? 2 : 1;
        fwrite(&nd, 4, 1, f);
        uint64_t dims[2] = { (uint64_t)t->ne0, (uint64_t)t->ne1 };
        fwrite(dims, 8, (size_t)nd, f);
        fwrite(&t->type, 4, 1, f);
        off = (off + align - 1) / align * align;
        fwrite(&off, 8, 1, f);
        off += (long long)t->bytes;
    }

    long pos = ftell(f);
    long pad = (long)((align - (pos % align)) % align);
    for (long i = 0; i < pad; i++) fputc(0, f);
    for (int i = 0; i < g_nt; i++) {
        long cur = ftell(f);
        long a = (long)align;
        long want = (cur + a - 1) / a * a;
        for (long j = cur; j < want; j++) fputc(0, f);
        fwrite(g_tensors[i].data, 1, g_tensors[i].bytes, f);
    }
    fclose(f);
    (void)wtensor;
    return 0;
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

    const char *path = "/tmp/prism-test.gguf";
    assert(write_gguf(path) == 0);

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
        prism_gguf_weights w;
        memset(&w, 0, sizeof w);
        assert(prism_gguf_weights_precompute(ax, &w, 1) == 0);
        assert(prism_gguf_weight_get(&w, 0, 0) == NULL);
        prism_gguf_weights_free(&w);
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
        memset(&w, 0, sizeof w);
        assert(prism_gguf_weights_precompute(ax, &w, 1) == 0);
        assert(prism_gguf_weight_get(&w, 0, 0) == NULL);
        prism_gguf_weights_free(&w);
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
    printf("test_gguf OK (GGUF v3 parsed, q8_0+q4_0+f32 tensors, %d deterministic tokens, "
           "adversarial bounds battery passed)\n", r);
    free(emb); free(wq); free(wk); free(wv); free(wo);
    free(w1); free(w2); free(w3); free(norms); free(wq_q8); free(wk_q4);
    return 0;
}
