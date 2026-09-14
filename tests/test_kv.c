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

static void wblock(FILE *f, size_t n, float scale, int ones) {
    for (size_t i = 0; i < n; i++) {
        float v = ones ? 1.0f : frand() * scale;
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
    wblock(f, (size_t)vocab * dim, 0.1f, 0);
    wblock(f, (size_t)nl * dim, 0, 1);
    wblock(f, (size_t)nl * dim * dim, 0.05f, 0);
    wblock(f, (size_t)nl * dim * nkv * head, 0.05f, 0);
    wblock(f, (size_t)nl * dim * nkv * head, 0.05f, 0);
    wblock(f, (size_t)nl * dim * dim, 0.05f, 0);
    wblock(f, (size_t)nl * dim, 0, 1);
    wblock(f, (size_t)nl * hidden * dim, 0.05f, 0);
    wblock(f, (size_t)nl * dim * hidden, 0.05f, 0);
    wblock(f, (size_t)nl * hidden * dim, 0.05f, 0);
    wblock(f, (size_t)dim, 0, 1);
    wblock(f, (size_t)seq * head, 0, 0);
    fclose(f);
    return 0;
}

static int cap_ids[64], cap_n;
static void on_token(void *ud, const prism_event *ev) {
    (void)ud;
    const prism_token_evt *t = ev->data;
    if (cap_n < 64) cap_ids[cap_n++] = t->token;
}

static int run(const char *kv_q8, float *logits_out, int ids_out[64]) {
    char *args[] = {
        "test_kv",
        "--boot.plugins", "kernel.ref,model.llama2c,tok.byte,sampler.basic,loop.generate",
        "--model.path", "/tmp/prism-kv.bin",
        "--model.kv_q8", (char *)kv_q8,
        "--tokenizer.active", "tok.byte",
        "--sampler.temperature", "0",
        "--generate.max_new", "8",
        "--log.level", "warn",
        NULL,
    };
    int nargs = 0;
    while (args[nargs]) nargs++;
    prism_runtime *rt = prism_boot(nargs, args);
    if (!rt) return -1;
    prism_host *h = prism_runtime_host(rt);
    cap_n = 0;
    h->on(h, "token", on_token, NULL);
    prism_service *ls = h->require(h, "loop.generate");
    int r = ((const prism_loop_iface *)ls->iface)->generate(ls->state, "hello", 8);
    if (r == 8 && cap_n == 8) memcpy(ids_out, cap_ids, sizeof(int) * 8);
    else r = -1;
    if (r > 0) {
        prism_service *ms = h->require(h, "model.llama2c");
        const prism_model_iface *mi = ms->iface;
        mi->reset(ms->state);
        const float *lg = mi->forward(ms->state, 'h', 0);
        lg = mi->forward(ms->state, 'e', 1);
        if (lg) memcpy(logits_out, lg, sizeof(float) * 256);
        else r = -1;
    }
    prism_shutdown(rt);
    return r == 8 ? 0 : -1;
}

int main(void) {
    assert(write_tiny_model("/tmp/prism-kv.bin") == 0);

    float lg32[256], lgq8[256];
    int ids32[64], ids8[64];
    assert(run("0", lg32, ids32) == 0);
    assert(run("1", lgq8, ids8) == 0);

    double abs_err = 0, mag = 0;
    for (int i = 0; i < 256; i++) {
        abs_err = fmax(abs_err, fabs((double)lg32[i] - (double)lgq8[i]));
        mag = fmax(mag, fabs((double)lg32[i]));
    }
    double rel = abs_err / mag;
    printf("max logit err f32-KV vs q8-KV: %.3g (logit magnitude %.3g, rel %.4f)\n",
           abs_err, mag, rel);
    assert(rel < 0.05);

    int same = 0;
    for (int i = 0; i < 8; i++)
        if (ids32[i] == ids8[i]) same++;
    printf("greedy token match: %d/8 (diagnostic)\n", same);

    int ids_again[64];
    assert(run("1", lgq8, ids_again) == 0);
    for (int i = 0; i < 8; i++) assert(ids8[i] == ids_again[i]);

    printf("test_kv OK (q8_0 KV: 4x smaller cache, %.2f%% logit err, deterministic)\n", rel * 100);
    return 0;
}
