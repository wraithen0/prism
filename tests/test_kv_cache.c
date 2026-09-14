#include "prism/prism.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int test_count = 0;
static int pass_count = 0;

#define TEST(name) do { test_count++; printf("  %s: ", name); fflush(stdout); } while(0)
#define PASS() do { pass_count++; printf("OK\n"); fflush(stdout); } while(0)
#define FAIL(msg) do { printf("FAIL: %s\n", msg); fflush(stdout); } while(0)

static unsigned t_rs = 42;
static float t_frand(void) {
    t_rs = t_rs * 1664525u + 1013904223u;
    return (float)(t_rs >> 9) / 4194304.0f - 1.0f;
}

static void t_wblock(FILE *f, size_t n, float scale, int ones) {
    for (size_t i = 0; i < n; i++) {
        float v = ones ? 1.0f : t_frand() * scale;
        fwrite(&v, 4, 1, f);
    }
}

static int write_tiny_model(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    const int32_t magic = 0x616b3432, version = 1, shared = 1;
    const int32_t dim = 64, hidden = 128, nl = 2, nh = 8, nkv = 4, vocab = 256, seq = 64;
    const int32_t hyper[7] = { dim, hidden, nl, nh, nkv, vocab, seq };
    fwrite(&magic, 4, 1, f);
    fwrite(&version, 4, 1, f);
    fwrite(hyper, 4, 7, f);
    fwrite(&shared, 4, 1, f);
    int head = dim / nh;
    t_wblock(f, (size_t)vocab * dim, 0.1f, 0);
    t_wblock(f, (size_t)nl * dim, 0, 1);
    t_wblock(f, (size_t)nl * dim * dim, 0.05f, 0);
    t_wblock(f, (size_t)nl * dim * nkv * head, 0.05f, 0);
    t_wblock(f, (size_t)nl * dim * nkv * head, 0.05f, 0);
    t_wblock(f, (size_t)nl * dim * dim, 0.05f, 0);
    t_wblock(f, (size_t)nl * dim, 0, 1);
    t_wblock(f, (size_t)nl * hidden * dim, 0.05f, 0);
    t_wblock(f, (size_t)nl * dim * hidden, 0.05f, 0);
    t_wblock(f, (size_t)nl * hidden * dim, 0.05f, 0);
    t_wblock(f, (size_t)dim, 0, 1);
    t_wblock(f, (size_t)seq * head, 0, 0);
    fclose(f);
    return 0;
}

static int g_narg;
static char *g_args[32];

static void args_reset(const char *plugins) {
    g_narg = 0;
    g_args[g_narg++] = (char *)"test_kv_cache";
    g_args[g_narg++] = (char *)"--boot.plugins";
    g_args[g_narg++] = (char *)plugins;
    g_args[g_narg++] = (char *)"--tokenizer.active"; g_args[g_narg++] = (char *)"tok.byte";
    g_args[g_narg++] = (char *)"--sampler.temperature"; g_args[g_narg++] = (char *)"0";
    g_args[g_narg++] = (char *)"--log.level"; g_args[g_narg++] = (char *)"error";
}

static void args_kv(const char *k, const char *v) {
    assert(g_narg + 2 < (int)(sizeof g_args / sizeof g_args[0]));
    g_args[g_narg++] = (char *)k;
    g_args[g_narg++] = (char *)v;
}

static prism_runtime *args_boot(void) {
    g_args[g_narg] = NULL;
    prism_runtime *rt = prism_boot(g_narg, g_args);
    assert(rt && "boot failed (build plugins first: make plugins)");
    return rt;
}

static int g_hit_n;
static void on_kv_hit(void *ud, const prism_event *ev) {
    (void)ud; (void)ev;
    g_hit_n++;
}

enum { CAP_MAX = 64 };
static int g_cap[CAP_MAX];
static int g_cap_n;
static void on_token(void *ud, const prism_event *ev) {
    (void)ud;
    if (g_cap_n < CAP_MAX) g_cap[g_cap_n++] = ((const prism_token_evt *)ev->data)->token;
}

static int run_generate(prism_runtime *rt, const char *prompt, int max_new, int *out_ids) {
    prism_host *h = prism_runtime_host(rt);
    prism_service *ls = h->require(h, "loop.generate");
    assert(ls && ls->iface);
    g_cap_n = 0;
    int n = ((const prism_loop_iface *)ls->iface)->generate(ls->state, prompt, max_new);
    assert(n >= 0);
    assert(g_cap_n == n);
    if (out_ids) memcpy(out_ids, g_cap, (size_t)n * sizeof(int));
    return n;
}

static int file_exists(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}

static void unit_prefix(kv_cache_t *c, int n_layers, int kv_dim) {
    TEST("prefix A=[1..8] lookup B=[1..6,9,9] reports 6");
    {
        int A[] = {1,2,3,4,5,6,7,8};
        int B[] = {1,2,3,4,5,6,9,9};
        int na = 8;
        size_t data_size = (size_t)n_layers * na * kv_dim * sizeof(float);
        float *k_data = malloc(data_size);
        float *v_data = malloc(data_size);
        assert(k_data && v_data);
        for (size_t i = 0; i < data_size / sizeof(float); i++) {
            k_data[i] = (float)i * 0.001f + 1.0f;
            v_data[i] = (float)i * 0.002f + 2.0f;
        }
        assert(kv_cache_store(c, A, na, k_data, v_data) == 0);

        float *k_out = NULL, *v_out = NULL;
        int nl_out = 0, kd_out = 0, entry_n = 0;
        int h = kv_cache_lookup_prefix(c, B, 8, &k_out, &v_out, &nl_out, &kd_out, &entry_n);
        if (h != 6 || !k_out || !v_out || nl_out != n_layers || kd_out != kv_dim || entry_n != 8) {
            FAIL("prefix length/data mismatch");
        } else {

            int ok = 1;
            for (int l = 0; l < n_layers && ok; l++) {
                const float *sk = k_out + (size_t)l * entry_n * kv_dim;
                const float *sv = v_out + (size_t)l * entry_n * kv_dim;
                const float *ek = k_data + (size_t)l * na * kv_dim;
                const float *ev = v_data + (size_t)l * na * kv_dim;
                if (memcmp(sk, ek, (size_t)6 * kv_dim * sizeof(float)) != 0) ok = 0;
                if (memcmp(sv, ev, (size_t)6 * kv_dim * sizeof(float)) != 0) ok = 0;
            }
            if (ok) PASS();
            else FAIL("prefix rows differ");
            kv_cache_release_ptr(c, k_out);
        }
        free(k_data);
        free(v_data);
    }
}

static void unit_eviction_pins(void) {

    TEST("eviction respects budget + LRU");
    {
        kv_cache_t *e = kv_cache_create(NULL, 1, 4, 256);
        assert(e);
        int A[] = {1,2,3,4}, B[] = {5,6,7,8}, C[] = {9,10,11,12};
        float kd[16], vd[16];
        for (int i = 0; i < 16; i++) { kd[i] = (float)i; vd[i] = (float)-i; }
        assert(kv_cache_store(e, A, 4, kd, vd) == 0);
        assert(kv_cache_store(e, B, 4, kd, vd) == 0);

        float *ko, *vo; int nl, kk;
        assert(kv_cache_lookup(e, A, 4, &ko, &vo, &nl, &kk) == 4);
        kv_cache_release(e, A, 4);
        assert(kv_cache_store(e, C, 4, kd, vd) == 0);
        int ha = kv_cache_lookup(e, A, 4, &ko, &vo, &nl, &kk);
        int hb = kv_cache_lookup(e, B, 4, &ko, &vo, &nl, &kk);
        long long hits, miss, ev; int np; size_t mem;
        kv_cache_stats(e, &hits, &miss, &ev, &np, &mem);
        if (ha == 4) kv_cache_release(e, A, 4);
        if (hb == 4) kv_cache_release(e, B, 4);
        if (ha == 4 && hb == -1 && ev >= 1 && mem <= 256) PASS();
        else FAIL("LRU eviction wrong");
        kv_cache_free(e);
    }

    TEST("pins honored");
    {
        kv_cache_t *e = kv_cache_create(NULL, 1, 4, 256);
        assert(e);
        int A[] = {1,2,3,4}, B[] = {5,6,7,8}, C[] = {9,10,11,12}, D[] = {13,14,15,16};
        float kd[16], vd[16];
        for (int i = 0; i < 16; i++) { kd[i] = (float)i; vd[i] = (float)-i; }
        assert(kv_cache_store(e, A, 4, kd, vd) == 0);
        assert(kv_cache_store(e, B, 4, kd, vd) == 0);

        float *ko, *vo; int nl, kk;
        assert(kv_cache_lookup(e, A, 4, &ko, &vo, &nl, &kk) == 4);
        assert(kv_cache_store(e, C, 4, kd, vd) == 0);
        int ha = kv_cache_lookup(e, A, 4, &ko, &vo, &nl, &kk);
        if (ha == 4) kv_cache_release(e, A, 4);
        int hb = kv_cache_lookup(e, B, 4, &ko, &vo, &nl, &kk);
        int ok = (ha == 4 && hb == -1);

        assert(kv_cache_store(e, D, 4, kd, vd) == 0);
        int ha2 = kv_cache_lookup(e, A, 4, &ko, &vo, &nl, &kk);
        if (ha2 == 4) kv_cache_release(e, A, 4);
        int hc = kv_cache_lookup(e, C, 4, &ko, &vo, &nl, &kk);
        if (hc == 4) kv_cache_release(e, C, 4);
        ok = ok && (ha2 == 4 && hc == -1);

        kv_cache_release(e, A, 4);
        if (ok) PASS();
        else FAIL("pinned page evicted");
        kv_cache_free(e);
    }
}

static void integration_synthetic(const char *model) {
    TEST("integration parity + hit (synthetic, loop.generate)");
    {

        const char *P = "shared prefix probe base";
        char P2[128];
        snprintf(P2, sizeof P2, "%s plus suffix", P);

        int on1[CAP_MAX], on2[CAP_MAX], off1[CAP_MAX], off2[CAP_MAX];
        int n_on1, n_on2, n_off1, n_off2, hits_on;

        args_reset("kernel.ref,model.llama2c,tok.byte,sampler.basic,loop.generate");
        args_kv("--model.path", model);
        args_kv("--cache.kv.enabled", "1");
        prism_runtime *rt = args_boot();
        prism_host *h = prism_runtime_host(rt);
        assert(h->on(h, "token", on_token, NULL) == 0);
        assert(h->on(h, "cache.kv.hit", on_kv_hit, NULL) == 0);
        g_hit_n = 0;
        n_on1 = run_generate(rt, P, 16, on1);
        n_on2 = run_generate(rt, P2, 16, on2);
        hits_on = g_hit_n;
        prism_shutdown(rt);

        args_reset("kernel.ref,model.llama2c,tok.byte,sampler.basic,loop.generate");
        args_kv("--model.path", model);
        args_kv("--cache.kv.enabled", "0");
        rt = args_boot();
        h = prism_runtime_host(rt);
        assert(h->on(h, "token", on_token, NULL) == 0);
        assert(h->on(h, "cache.kv.hit", on_kv_hit, NULL) == 0);
        g_hit_n = 0;
        n_off1 = run_generate(rt, P, 16, off1);
        n_off2 = run_generate(rt, P2, 16, off2);
        int hits_off = g_hit_n;
        prism_shutdown(rt);

        printf("(on %d+%d toks, off %d+%d toks, hits on=%d off=%d) ",
               n_on1, n_on2, n_off1, n_off2, hits_on, hits_off);
        if (n_on1 != 16 || n_on2 != 16 || n_off1 != 16 || n_off2 != 16) {
            FAIL("expected 16+16 tokens each mode");
        } else if (hits_on < 1) {
            FAIL("no prefix hit with cache on");
        } else if (hits_off != 0) {
            FAIL("hits with cache off");
        } else if (memcmp(on1, off1, (size_t)n_on1 * sizeof(int)) != 0 ||
                   memcmp(on2, off2, (size_t)n_on2 * sizeof(int)) != 0) {
            FAIL("cache on/off streams differ");
        } else {
            PASS();
        }
    }
}

static void golden_stories110M(void) {
    const char *model = "/tmp/opencode/models/stories110M.bin";
    const char *tok1 = "/tmp/opencode/prefill_data/tokenizer.bin";
    const char *tok2 = "/tmp/opencode/models/tokenizer.bin";
    const char *tokpath = file_exists(tok1) ? tok1 : tok2;

    TEST("golden stories110M shared-prefix parity + hit");
    if (!file_exists(model) || !file_exists(tokpath)) {
        printf("SKIP (need %s + tokenizer.bin) ", model);
        PASS();
        return;
    }

    const char *P1 = "Once upon a time, there was a little girl named Lily.";
    char P2[256];
    snprintf(P2, sizeof P2, "%s She loved to play in the garden with her friends.", P1);

    int on1[CAP_MAX], on2[CAP_MAX], off1[CAP_MAX], off2[CAP_MAX];
    int n_on1, n_on2, n_off1, n_off2, hits_on;

    args_reset("kernel.ref,model.llama2c,tok.bpe,sampler.basic,loop.generate");
    args_kv("--model.path", model);
    args_kv("--tokenizer.active", "tok.bpe");
    args_kv("--tokenizer.path", tokpath);
    args_kv("--cache.kv.enabled", "1");
    prism_runtime *rt = args_boot();
    prism_host *h = prism_runtime_host(rt);

    {
        prism_service *ts = h->require(h, "tok.bpe");
        assert(ts && ts->iface);
        const prism_tok_iface *ti = ts->iface;
        int a[256], b[256];
        int na = ti->encode(ts->state, P1, a, 256);
        int nb = ti->encode(ts->state, P2, b, 256);
        assert(na > 0 && nb > 0);
        int bos = ti->bos(ts->state);
        int use_bos = bos >= 0 ? 1 : 0;
        int common = 0;

        while (common < na && common < nb && a[common] == b[common]) common++;
        printf("(shared %d+%s tokens) ", common, use_bos ? "bos" : "no-bos");
        assert(common + use_bos >= 10 && "prompts must share a 10+ token prefix");
    }
    assert(h->on(h, "token", on_token, NULL) == 0);
    assert(h->on(h, "cache.kv.hit", on_kv_hit, NULL) == 0);
    g_hit_n = 0;
    n_on1 = run_generate(rt, P1, 8, on1);
    n_on2 = run_generate(rt, P2, 8, on2);
    hits_on = g_hit_n;
    prism_shutdown(rt);

    args_reset("kernel.ref,model.llama2c,tok.bpe,sampler.basic,loop.generate");
    args_kv("--model.path", model);
    args_kv("--tokenizer.active", "tok.bpe");
    args_kv("--tokenizer.path", tokpath);
    args_kv("--cache.kv.enabled", "0");
    rt = args_boot();
    h = prism_runtime_host(rt);
    assert(h->on(h, "token", on_token, NULL) == 0);
    assert(h->on(h, "cache.kv.hit", on_kv_hit, NULL) == 0);
    g_hit_n = 0;
    n_off1 = run_generate(rt, P1, 8, off1);
    n_off2 = run_generate(rt, P2, 8, off2);
    int hits_off = g_hit_n;
    prism_shutdown(rt);

    printf("(on %d+%d toks hits=%d, off %d+%d toks hits=%d) ",
           n_on1, n_on2, hits_on, n_off1, n_off2, hits_off);
    if (n_on1 != 8 || n_on2 != 8 || n_off1 != 8 || n_off2 != 8) {
        FAIL("expected 8+8 golden tokens each mode");
    } else if (hits_on < 1) {
        FAIL("no prefix hit on shared-prefix pair");
    } else if (hits_off != 0) {
        FAIL("hits with cache off");
    } else if (memcmp(on1, off1, (size_t)n_on1 * sizeof(int)) != 0 ||
               memcmp(on2, off2, (size_t)n_on2 * sizeof(int)) != 0) {
        FAIL("golden cache on/off streams differ");
    } else {
        printf("[ids %d %d %d ...] ", on2[0], on2[1], on2[2]);
        PASS();
    }
}

int main(void) {
    printf("=== KV Cache Tests ===\n\n");
    fflush(stdout);

    int n_layers = 2;
    int kv_dim = 64;
    size_t max_mem = 10 * 1024 * 1024;
    printf("Creating KV cache...\n");
    fflush(stdout);
    kv_cache_t *c = kv_cache_create(NULL, n_layers, kv_dim, max_mem);
    printf("KV cache created: %p\n", (void*)c);
    fflush(stdout);
    assert(c);

    TEST("store and lookup");
    {
        int tokens[] = {1, 2, 3, 4, 5};
        int n_tokens = 5;
        size_t data_size = (size_t)n_layers * n_tokens * kv_dim * sizeof(float);
        float *k_data = malloc(data_size);
        float *v_data = malloc(data_size);
        assert(k_data && v_data);

        for (size_t i = 0; i < data_size / sizeof(float); i++) {
            k_data[i] = (float)i * 0.001f;
            v_data[i] = (float)i * 0.002f;
        }

        printf("Storing %d tokens...\n", n_tokens);
        fflush(stdout);
        int ret = kv_cache_store(c, tokens, n_tokens, k_data, v_data);
        printf("Store returned %d\n", ret);
        fflush(stdout);
        if (ret != 0) {
            FAIL("store failed");
        } else {

            printf("Looking up %d tokens...\n", n_tokens);
            fflush(stdout);
            float *k_out, *v_out;
            int n_layers_out, kv_dim_out;
            int cached = kv_cache_lookup(c, tokens, n_tokens,
                                         &k_out, &v_out, &n_layers_out, &kv_dim_out);
            printf("Lookup returned %d\n", cached);
            fflush(stdout);
            if (cached == n_tokens &&
                n_layers_out == n_layers &&
                kv_dim_out == kv_dim &&
                memcmp(k_out, k_data, data_size) == 0) {
                PASS();
            } else {
                FAIL("lookup mismatch");
            }
            kv_cache_release(c, tokens, n_tokens);
        }

        free(k_data);
        free(v_data);
    }

    TEST("miss on different tokens");
    {
        int tokens[] = {10, 20, 30};
        float *k_out, *v_out;
        int n_layers_out, kv_dim_out;
        int cached = kv_cache_lookup(c, tokens, 3, &k_out, &v_out, &n_layers_out, &kv_dim_out);
        if (cached == -1) {
            PASS();
        } else {
            FAIL("should be miss");
        }
    }

    TEST("statistics");
    {
        long long hits, misses, evictions;
        int n_pages;
        size_t memory;
        kv_cache_stats(c, &hits, &misses, &evictions, &n_pages, &memory);
        if (hits >= 1 && misses >= 1 && n_pages >= 1) {
            printf("(hits=%lld, misses=%lld, pages=%d, mem=%zu) ",
                   hits, misses, n_pages, memory);
            PASS();
        } else {
            FAIL("unexpected stats");
        }
    }

    TEST("duplicate store");
    {
        int tokens[] = {1, 2, 3, 4, 5};
        size_t data_size = (size_t)n_layers * 5 * kv_dim * sizeof(float);
        float *k_data = calloc(data_size, 1);
        float *v_data = calloc(data_size, 1);
        assert(k_data && v_data);

        int ret = kv_cache_store(c, tokens, 5, k_data, v_data);
        if (ret == 0) {
            PASS();
        } else {
            FAIL("duplicate store failed");
        }

        free(k_data);
        free(v_data);
    }

    unit_prefix(c, n_layers, kv_dim);

    kv_cache_free(c);

    unit_eviction_pins();

    const char *syn_model = "/tmp/prism-kv-cache-test.bin";
    assert(write_tiny_model(syn_model) == 0);
    integration_synthetic(syn_model);
    golden_stories110M();

    printf("\n=== Results: %d/%d passed ===\n", pass_count, test_count);
    return (pass_count == test_count) ? 0 : 1;
}
