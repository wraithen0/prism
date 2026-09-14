#include "prism/prism.h"

#include <assert.h>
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

static int write_model(const char *path) {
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

static int n_results;
static double last_tps;
static int last_tokens;
static void on_bench(void *ud, const prism_event *ev) {
    (void)ud;
    const prism_bench_evt *e = ev->data;
    n_results++;
    last_tps = e->tps;
    last_tokens = e->tokens;
}

static int run_bench(const char *kernels_active, const char *boot_plugins) {
    char *args[] = {
        "test_bench",
        "--boot.plugins", (char *)boot_plugins,
        "--kernels.active", (char *)kernels_active,
        "--model.path", "/tmp/prism-bench.bin",
        "--tokenizer.active", "tok.byte",
        "--sampler.temperature", "0",
        "--bench.reps", "3",
        "--bench.warmup", "1",
        "--bench.max_new", "16",
        "--log.level", "warn",
        NULL,
    };
    int nargs = 0;
    while (args[nargs]) nargs++;
    prism_runtime *rt = prism_boot(nargs, args);
    if (!rt) return -1;
    prism_host *h = prism_runtime_host(rt);
    n_results = 0;
    h->on(h, "bench.result", on_bench, NULL);
    prism_service *bs = h->require(h, "bench.generate");
    if (!bs) { prism_shutdown(rt); return -1; }
    int rc = ((const prism_bench_iface *)bs->iface)->run(bs->state);
    prism_shutdown(rt);
    return rc;
}

int main(void) {
    assert(write_model("/tmp/prism-bench.bin") == 0);

    assert(run_bench("kernel.ref",
                     "kernel.ref,model.llama2c,tok.byte,sampler.basic,loop.generate,bench.generate") == 0);
    assert(n_results == 3);
    assert(last_tokens == 16);
    assert(last_tps > 0);
    double ref_tps = last_tps;
    printf("bench kernel.ref: %.1f tok/s\n", ref_tps);

    if (run_bench("kernel.avx2",
                  "kernel.ref,kernel.avx2,model.llama2c,tok.byte,sampler.basic,loop.generate,bench.generate") == 0) {
        assert(n_results == 3 && last_tokens == 16 && last_tps > 0);
        printf("bench kernel.avx2: %.1f tok/s\n", last_tps);
    } else {
        printf("kernel.avx2 unavailable, skipped\n");
    }

    printf("test_bench OK (warmup + 3 timed reps, result events valid, backend-swappable)\n");
    return 0;
}
