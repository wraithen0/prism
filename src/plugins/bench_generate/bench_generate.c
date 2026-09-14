#include "prism/prism.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    prism_host *host;
    const prism_loop_iface *li;
    void *lst;
} Bench;

static int bench_run(void *st) {
    Bench *b = st;
    prism_host *h = b->host;
    const char *prompt = h->cfg(h, "bench.prompt", "hello");
    int max_new = (int)h->cfg_int(h, "bench.max_new", 64);
    int reps = (int)h->cfg_int(h, "bench.reps", 3);
    int warmup = (int)h->cfg_int(h, "bench.warmup", 1);
    if (reps <= 0) reps = 1;

    for (int i = 0; i < warmup; i++)
        if (b->li->generate(b->lst, prompt, max_new) < 0) return -1;

    long long total_ms = 0;
    int total_tokens = 0;
    for (int r = 0; r < reps; r++) {
        long long t0 = h->now_ms(h);
        int n = b->li->generate(b->lst, prompt, max_new);
        if (n < 0) return -1;
        long long dt = h->now_ms(h) - t0;
        if (dt <= 0) dt = 1;
        total_ms += dt;
        total_tokens += n;
        prism_bench_evt ev = { r + 1, reps, n, dt, dt > 0 ? n * 1000.0 / dt : 0.0 };
        h->emit(h, "bench.result", &ev);
    }
    h->log(h, PRISM_LOG_INFO,
           "bench: %d rep(s), %d token(s), %lld ms total, %.1f tok/s aggregate",
           reps, total_tokens, total_ms,
           total_ms > 0 ? total_tokens * 1000.0 / total_ms : 0.0);
    return 0;
}

static const prism_bench_iface IFACE = { .abi = PRISM_ABI, .run = bench_run };

static int bench_init(prism_plugin *self, prism_host *host) {
    (void)self;
    Bench *b = calloc(1, sizeof *b);
    if (!b) return -1;
    b->host = host;
    self->state = b;
    return host->provide(host, "bench.generate", &IFACE, b);
}

static int bench_start(prism_plugin *self) {
    Bench *b = self->state;
    prism_host *h = b->host;
    prism_service *ls = h->require(h, h->cfg(h, "loop.active", "loop.generate"));
    if (!ls) return -1;
    b->li = ls->iface;
    b->lst = ls->state;
    return 0;
}

static void bench_stop(prism_plugin *self) { free(self->state); }

const prism_plugin *prism_plugin__bench_generate(void) {
    static prism_plugin p = {
        .abi = PRISM_ABI, .name = "bench.generate", .version = "0.1.0",
        .layer = PRISM_LAYER_LOOP, .priority = 90,
        .init = bench_init, .start = bench_start, .stop = bench_stop,
    };
    return &p;
}
