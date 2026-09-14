#include "prism/prism.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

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

static long long fsize(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 ? (long long)st.st_size : -1;
}

#define MAXCAP 64
static int cap_ids[MAXCAP], cap_n;
static void on_token(void *ud, const prism_event *ev) {
    (void)ud;
    const prism_token_evt *t = ev->data;
    if (cap_n < MAXCAP) cap_ids[cap_n++] = t->token;
}

static float ref_logits[256];
static int run_model(const char *path, int ids_out[MAXCAP]) {
    char *args[] = {
        "test_quant",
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
    if (!rt) return -1;
    prism_host *h = prism_runtime_host(rt);
    cap_n = 0;
    h->on(h, "token", on_token, NULL);
    prism_service *ls = h->require(h, "loop.generate");
    const prism_loop_iface *loop = ls->iface;
    int r = loop->generate(ls->state, "hello", 8);
    if (r == 8 && cap_n == 8) memcpy(ids_out, cap_ids, sizeof(int) * 8);
    else r = -1;

    if (r == 8) {
        prism_service *ms = h->require(h, "model.llama2c");
        const prism_model_iface *mi = ms->iface;
        mi->reset(ms->state);
        const float *lg = mi->forward(ms->state, 'h', 0);
        lg = mi->forward(ms->state, 'e', 1);
        if (lg) memcpy(ref_logits, lg, sizeof(float) * 256);
        else r = -1;
    }
    prism_shutdown(rt);
    return r == 8 ? 0 : -1;
}

static double logit_relerr(const float *a, const float *b, int n) {
    double e = 0, mag = 0;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > e) e = d;
        if (fabs((double)a[i]) > mag) mag = fabs((double)a[i]);
    }
    return mag > 0 ? e / mag : 0;
}

int main(void) {
    const char *fp32_path = "/tmp/prism-q32.bin";
    const char *q8_path = "/tmp/prism-q8.prism";
    assert(write_tiny_model(fp32_path) == 0);

    assert(prism_pack_quantize_q8(NULL, fp32_path, q8_path) == 0);

    long long s32 = fsize(fp32_path), s8 = fsize(q8_path);
    printf("packed %lld → %lld bytes (%.2fx)\n", s32, s8, (double)s32 / s8);
    assert(s8 > 0 && s8 < s32 / 3);

    float logits32[256];
    int ids32[MAXCAP], ids8[MAXCAP];
    assert(run_model(fp32_path, ids32) == 0);
    memcpy(logits32, ref_logits, sizeof logits32);
    assert(run_model(q8_path, ids8) == 0);

    double rel = logit_relerr(logits32, ref_logits, 256);
    printf("max logit rel err fp32 vs q8_0: %.4f\n", rel);
    assert(rel < 0.05);
    int same = 0;
    for (int i = 0; i < 8; i++)
        if (ids32[i] == ids8[i]) same++;

    printf("greedy token match fp32 vs q8_0: %d/8 (diagnostic)\n", same);

    printf("test_quant OK (%.2fx smaller, %.1f%% logit err)\n",
           (double)s32 / s8, rel * 100);
    return 0;
}
