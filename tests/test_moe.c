#include "prism/prism.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rs = 7;
static float frand(void) {
    rs = rs * 1664525u + 1013904223u;
    return (float)(rs >> 9) / 4194304.0f - 1.0f;
}

static const int DIM = 64, HID = 256, NL = 2, NH = 8, NKV = 4, VOCAB = 256, SEQ = 64, NE = 64;

static long long expert_bytes_calc(void) { return 3LL * HID * DIM * 4; }

static int write_store(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int32_t hdr[4] = { 0x5854534Du, 1, NE * NL, (int32_t)expert_bytes_calc() };
    fwrite(hdr, 4, 4, f);
    long long eb = expert_bytes_calc();
    for (int e = 0; e < NE * NL; e++) {
        for (long long i = 0; i < eb / 4; i++) {
            float v = frand() * 0.05f;
            fwrite(&v, 4, 1, f);
        }
    }
    fclose(f);
    return 0;
}

static int write_trunk(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int32_t hdr[11] = { 0x4E59534Du, 1, DIM, HID, NL, NH, NKV, VOCAB, SEQ, NE,
                        (int32_t)expert_bytes_calc() };
    fwrite(hdr, 4, 11, f);
    int kv = NKV * (DIM / NH);

    long long counts[] = {
        (long long)VOCAB * DIM, (long long)NL * DIM, (long long)NL * DIM * DIM,
        (long long)NL * DIM * kv, (long long)NL * DIM * kv, (long long)NL * DIM * DIM,
        (long long)NL * DIM, DIM, (long long)VOCAB * DIM, (long long)NL * DIM * NE,
    };
    float scale[] = { 0.1f, 0, 0.05f, 0.05f, 0.05f, 0.05f, 0, 0, 0.1f, 0.02f };
    for (int t = 0; t < 10; t++)
        for (long long i = 0; i < counts[t]; i++) {
            float v = scale[t] == 0 ? 1.0f : frand() * scale[t];
            fwrite(&v, 4, 1, f);
        }
    fclose(f);
    return 0;
}

static void test_cache_unit(const char *store) {
    long long eb = expert_bytes_calc();
    prism_expert_cache *c = prism_expert_cache_new(NULL, store, (size_t)(2 * eb));
    assert(c && prism_expert_cache_count(c) == (long long)(NE * NL));
    size_t bytes;

    const float *e0 = prism_expert_cache_fetch(c, 0, &bytes);
    assert(e0 && bytes == (size_t)eb);
    prism_expert_cache_release(c, 0);
    const float *e1 = prism_expert_cache_fetch(c, 1, &bytes);
    assert(e1);
    prism_expert_cache_release(c, 1);

    const float *e2 = prism_expert_cache_fetch(c, 2, &bytes);
    assert(e2);
    prism_expert_cache_release(c, 2);
    const prism_expert_stats *st = prism_expert_cache_stats(c);
    assert(st->misses == 3 && st->evictions == 1 && st->peak_bytes == (size_t)(2 * eb));

    const float *e1b = prism_expert_cache_fetch(c, 1, &bytes);
    assert(e1b == e1);
    prism_expert_cache_release(c, 1);
    assert(st->hits == 1 && st->misses == 3);

    const float *a = prism_expert_cache_fetch(c, 3, NULL);
    const float *b = prism_expert_cache_fetch(c, 4, NULL);
    assert(a && b);
    assert(prism_expert_cache_fetch(c, 5, NULL) == NULL);
    prism_expert_cache_release(c, 3);
    prism_expert_cache_release(c, 4);
    assert(prism_expert_cache_fetch(c, 5, NULL) != NULL);
    prism_expert_cache_release(c, 5);

    prism_expert_cache_free(c);
    printf("expert cache LRU unit OK (misses=4 evictions>=2 hits=1, peak=2 experts)\n");
}

static int n_miss, n_evict;
static void on_expert_evt(void *ud, const prism_event *ev) {
    (void)ud;
    (void)ev;
    if (!strcmp(ev->topic, "expert.miss")) n_miss++;
    else if (!strcmp(ev->topic, "expert.evict")) n_evict++;
}

#define MAXCAP 64
static int cap_ids[MAXCAP], cap_n;
static void on_token(void *ud, const prism_event *ev) {
    (void)ud;
    const prism_token_evt *t = ev->data;
    if (cap_n < MAXCAP) cap_ids[cap_n++] = t->token;
}

static int run_moe(const char *trunk, const char *store, int ids_out[MAXCAP]) {
    char budget[32];
    snprintf(budget, sizeof budget, "%lld", expert_bytes_calc());
    char *args[] = {
        "test_moe",
        "--boot.plugins", "kernel.ref,model.moesyn,tok.byte,sampler.basic,loop.generate",
        "--model.active", "model.moesyn",
        "--model.path", (char *)trunk,
        "--model.expert_store", (char *)store,
        "--model.expert_budget", budget,
        "--tokenizer.active", "tok.byte",
        "--sampler.temperature", "0",
        "--generate.max_new", "6",
        "--log.level", "warn",
        NULL,
    };
    int nargs = 0;
    while (args[nargs]) nargs++;
    prism_runtime *rt = prism_boot(nargs, args);
    if (!rt) return -1;
    prism_host *h = prism_runtime_host(rt);
    h->on(h, "expert.*", on_expert_evt, NULL);
    cap_n = 0;
    h->on(h, "token", on_token, NULL);
    prism_service *ls = h->require(h, "loop.generate");
    int r = ((const prism_loop_iface *)ls->iface)->generate(ls->state, "hi", 6);
    prism_shutdown(rt);
    if (r != 6 || cap_n != 6) return -1;
    memcpy(ids_out, cap_ids, sizeof(int) * 6);
    return 0;
}

int main(void) {
    const char *trunk = "/tmp/prism-moe.bin";
    const char *store = "/tmp/prism-moe.experts";
    assert(write_trunk(trunk) == 0);
    assert(write_store(store) == 0);

    test_cache_unit(store);

    int ids1[MAXCAP], ids2[MAXCAP];
    n_miss = n_evict = 0;
    assert(run_moe(trunk, store, ids1) == 0);
    printf("streamed during generation: %d miss(es), %d evict(s)\n", n_miss, n_evict);
    assert(n_miss >= 8);
    assert(n_evict >= 8);

    assert(run_moe(trunk, store, ids2) == 0);
    for (int i = 0; i < 6; i++) assert(ids1[i] == ids2[i]);

    printf("test_moe OK (MoE with expert budget 1/%lld of store, deterministic)\n",
           (long long)NE * NL);
    return 0;
}
