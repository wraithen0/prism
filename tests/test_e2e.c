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

static int write_legacy_tiny_model(const char *path, int separate_classifier) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    const int32_t header[9] = { 0x616b3432, 0, 64, 128, 2, 8, 4, 256, 64 };
    fwrite(header, 4, 9, f);
    int head = 64 / 8;
    wblock(f, 256 * 64, 0.1f, 0);
    wblock(f, 2 * 64, 0, 1);
    wblock(f, 2 * 64 * 64, 0.05f, 0);
    wblock(f, 2 * 64 * 4 * head, 0.05f, 0);
    wblock(f, 2 * 64 * 4 * head, 0.05f, 0);
    wblock(f, 2 * 64 * 64, 0.05f, 0);
    wblock(f, 2 * 64, 0, 1);
    wblock(f, 2 * 128 * 64, 0.05f, 0);
    wblock(f, 2 * 64 * 128, 0.05f, 0);
    wblock(f, 2 * 128 * 64, 0.05f, 0);
    wblock(f, 64, 0, 1);
    wblock(f, 64 / 8 * 64, 0, 0);
    if (separate_classifier) wblock(f, 256 * 64, 0.05f, 0);
    fclose(f);
    return 0;
}

#define MAXCAP 512
static int cap_ids[MAXCAP], cap_n;
static void on_token(void *ud, const prism_event *ev) {
    (void)ud;
    const prism_token_evt *t = ev->data;
    if (cap_n < MAXCAP) cap_ids[cap_n++] = t->token;
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc - 1; i++)
        if (strcmp(argv[i], "--gen.model") == 0)
            return write_tiny_model(argv[i + 1]);

    const char *path = "/tmp/prism-e2e.bin";
    assert(write_tiny_model(path) == 0);

    const char *legacy_shared = "/tmp/prism-e2e-v0-shared.bin";
    const char *legacy_separate = "/tmp/prism-e2e-v0-separate.bin";
    assert(write_legacy_tiny_model(legacy_shared, 0) == 0);
    assert(write_legacy_tiny_model(legacy_separate, 1) == 0);
    prism_llama2c_info li;
    assert(prism_llama2c_scan(NULL, legacy_shared, &li) == 0 && li.shared_classifier == 1);
    assert(prism_llama2c_scan(NULL, legacy_separate, &li) == 0 && li.shared_classifier == 0);

    char *args[] = {
        "test_e2e",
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
    assert(rt && "boot with full plugin tree failed");
    prism_host *h = prism_runtime_host(rt);
    assert(h->on(h, "token", on_token, NULL) == 0);

    prism_service *ts = h->require(h, "tok.byte");
    const prism_tok_iface *tok = ts->iface;
    int ids[16];
    int n = tok->encode(ts->state, "hello", ids, 16);
    assert(n == 5);
    for (int i = 0; i < 5; i++) assert(ids[i] == "hello"[i]);

    prism_service *ls = h->require(h, "loop.generate");
    const prism_loop_iface *loop = ls->iface;
    cap_n = 0;
    int r1 = loop->generate(ls->state, "hello", 8);
    assert(r1 == 8);
    assert(cap_n == 8);
    int first[MAXCAP];
    memcpy(first, cap_ids, sizeof(int) * 8);

    cap_n = 0;
    int r2 = loop->generate(ls->state, "hello", 8);
    assert(r2 == 8 && cap_n == 8);
    for (int i = 0; i < 8; i++) {
        assert(first[i] == cap_ids[i]);
        assert(first[i] >= 0 && first[i] < 256);
    }

    prism_service *ms = h->require(h, "model.llama2c");
    const prism_model_meta *meta = ((const prism_model_iface *)ms->iface)->meta(ms->state);
    assert(meta->vocab_size == 256 && meta->n_layers == 2 && meta->n_heads == 8);
    assert(meta->n_kv_heads == 4 && meta->shared_classifier == 1);

    prism_shutdown(rt);

    {
        FILE *in = fopen(path, "rb");
        assert(in);
        fseek(in, 0, SEEK_END); long sz = ftell(in); fseek(in, 0, SEEK_SET);
        char *buf = malloc((size_t)sz); assert(buf);
        assert(fread(buf, 1, (size_t)sz, in) == (size_t)sz);
        fclose(in);

        size_t off = 40 + 82176 * 4;
        assert((long)(off + 4 * 8192) <= sz);
        for (size_t i = 0; i < 8192; i++) {
            float z = 0.f;
            memcpy(buf + off + i * 4, &z, 4);
        }
        const char *pb = "/tmp/prism-e2e-layerb.bin";
        FILE *ob = fopen(pb, "wb"); assert(ob);
        assert(fwrite(buf, 1, (size_t)sz, ob) == (size_t)sz);
        fclose(ob); free(buf);

        float fa[256], fb[256];
        const char *paths[2] = { path, pb };
        float *outp[2] = { fa, fb };
        for (int m = 0; m < 2; m++) {
            char *argsm[] = { "test_e2e_layer", "--boot.plugins", "kernel.ref,model.llama2c,tok.byte",
                              "--model.path", (char *)paths[m], "--log.level", "warn", NULL };
            int nm = 0; while (argsm[nm]) nm++;
            prism_runtime *r = prism_boot(nm, argsm);
            assert(r);
            prism_host *hh = prism_runtime_host(r);
            prism_service *ms2 = hh->require(hh, "model.llama2c");
            assert(ms2);
            const prism_model_iface *mif = ms2->iface;
            const float *lg = mif->forward(ms2->state, 'h', 0);
            assert(lg);
            memcpy(outp[m], lg, sizeof(fa));
            prism_shutdown(r);
        }
        assert(memcmp(fa, fb, sizeof(fa)) != 0 &&
               "last-layer weight change must alter logits (per-layer offsets)");
        printf("per-layer regression: OK (zeroing layer-1 w3 changed the logits)\n");
    }

    printf("test_e2e OK (deterministic greedy run: 8 tokens, ids %d %d %d %d ...)\n",
           first[0], first[1], first[2], first[3]);
    return 0;
}
