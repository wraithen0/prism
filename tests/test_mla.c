#include "prism/prism.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rs = 11;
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

#define DIM 64
#define NH 4
#define HN 16
#define RD 8
#define KV 32
#define HID 128
#define NL 2
#define VOCAB 256
#define SEQ 64

static int write_trunk(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    const int32_t magic = 0x314D4C41u, version = 1;
    const int32_t hdr[11] = { magic, version, DIM, NH, HN, RD, KV, HID, NL, VOCAB, SEQ };
    fwrite(hdr, 4, 11, f);
    wblock(f, (size_t)VOCAB * DIM, 0.1f, 0);
    wblock(f, (size_t)NL * DIM, 0, 1);
    wblock(f, (size_t)NL * NH * (HN + RD) * DIM, 0.05f, 0);
    wblock(f, (size_t)NL * KV * DIM, 0.05f, 0);
    wblock(f, (size_t)NL * KV, 0, 1);
    wblock(f, (size_t)NL * RD * DIM, 0.05f, 0);
    wblock(f, 2ULL * NL * NH * HN * KV, 0.05f, 0);
    wblock(f, (size_t)NL * DIM * NH * HN, 0.05f, 0);
    wblock(f, (size_t)NL * DIM, 0, 1);
    wblock(f, (size_t)NL * HID * DIM, 0.05f, 0);
    wblock(f, (size_t)NL * DIM * HID, 0.05f, 0);
    wblock(f, (size_t)NL * HID * DIM, 0.05f, 0);
    wblock(f, (size_t)DIM, 0, 1);
    wblock(f, (size_t)VOCAB * DIM, 0.1f, 0);
    fclose(f);
    return 0;
}

static int cap_ids[64], cap_n;
static void on_token(void *ud, const prism_event *ev) {
    (void)ud;
    const prism_token_evt *t = ev->data;
    if (cap_n < 64) cap_ids[cap_n++] = t->token;
}

static int run(int ids_out[64], float *logits_out) {
    char *args[] = {
        "test_mla",
        "--boot.plugins", "kernel.ref,model.mla,tok.byte,sampler.basic,loop.generate",
        "--model.active", "model.mla",
        "--model.path", "/tmp/prism-mla.bin",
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
    int r = ((const prism_loop_iface *)ls->iface)->generate(ls->state, "hi", 8);
    if (r != 8 || cap_n != 8) { prism_shutdown(rt); return -1; }
    memcpy(ids_out, cap_ids, sizeof(int) * 8);

    if (logits_out) {
        prism_service *ms = h->require(h, "model.mla");
        const prism_model_iface *mi = ms->iface;
        mi->reset(ms->state);
        const float *lg = mi->forward(ms->state, 'h', 0);
        lg = mi->forward(ms->state, 'i', 1);
        if (lg) memcpy(logits_out, lg, sizeof(float) * VOCAB);
        else r = -1;
    }
    prism_shutdown(rt);
    return r == 8 ? 0 : -1;
}

int main(void) {
    assert(write_trunk("/tmp/prism-mla.bin") == 0);

    int ids1[64], ids2[64];
    float lg1[256], lg2[256];
    assert(run(ids1, lg1) == 0);
    for (int i = 0; i < 8; i++) assert(ids1[i] >= 0 && ids1[i] < VOCAB);

    assert(run(ids2, lg2) == 0);
    for (int i = 0; i < 8; i++) assert(ids1[i] == ids2[i]);
    for (int i = 0; i < 256; i++) assert(fabsf(lg1[i] - lg2[i]) < 1e-6f);

    {
        char *args[] = {
            "test_mla", "--boot.plugins", "kernel.ref,model.mla",
            "--model.active", "model.mla", "--model.path", "/tmp/prism-mla.bin",
            "--log.level", "error", NULL,
        };
        int nargs = 0;
        while (args[nargs]) nargs++;
        prism_runtime *rt = prism_boot(nargs, args);
        assert(rt);
        prism_host *h = prism_runtime_host(rt);
        prism_service *ms = h->require(h, "model.mla");
        const prism_model_meta *meta =
            ((const prism_model_iface *)ms->iface)->meta(ms->state);
        assert(strcmp(meta->arch, "mla") == 0);
        assert(meta->vocab_size == VOCAB && meta->n_layers == NL && meta->n_heads == NH);
        prism_shutdown(rt);
    }

    printf("test_mla OK (latent cache %d floats/token vs %d for MHA, deterministic)\n",
           KV + RD, 2 * NH * HN);
    return 0;
}
