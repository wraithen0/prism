#include "prism/prism.h"

#include <assert.h>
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

static int tok_events;
static size_t tok_bytes;

static void on_token(void *ud, const prism_event *ev) {
    (void)ud;
    const prism_token_evt *t = ev->data;
    tok_events++;
    if (t->piece && t->piece_len > 0) tok_bytes += (size_t)t->piece_len;
}

typedef struct {
    long long requests_total;
    long long tokens_generated;
    long long batches_total;
    int seq_id;
    int n_generated;
    int pending_after;
    int active_after;
    int output_len;
} batch_stats_evt;

static int stats_events;
static batch_stats_evt last_stats;

static void on_stats(void *ud, const prism_event *ev) {
    (void)ud;
    stats_events++;
    last_stats = *(const batch_stats_evt *)ev->data;
}

int main(void) {
    assert(write_tiny_model("/tmp/prism-batch.bin") == 0);

    char *args[] = {
        "test_batch",
        "--boot.plugins", "kernel.ref,model.llama2c,tok.byte,sampler.basic,loop.batch,io.cli",
        "--model.path", "/tmp/prism-batch.bin",
        "--loop.active", "loop.batch",
        "--tokenizer.active", "tok.byte",
        "--sampler.temperature", "0",
        "--log.level", "warn",
        NULL,
    };
    int nargs = 0;
    while (args[nargs]) nargs++;

    prism_runtime *rt = prism_boot(nargs, args);
    assert(rt && "boot with loop.batch failed (build plugins first)");
    prism_host *h = prism_runtime_host(rt);
    h->on(h, "token", on_token, NULL);
    h->on(h, "batch.stats", on_stats, NULL);

    prism_service *ls = h->require(h, "loop.batch");
    assert(ls && ls->iface && "loop.batch service missing");
    const prism_loop_iface *li = (const prism_loop_iface *)ls->iface;

    int r1 = li->generate(ls->state, "hello", 8);
    printf("generate(\"hello\", 8) -> %d tokens\n", r1);
    assert(r1 > 0);
    assert(tok_events >= r1 && "token listener saw fewer events than generated");
    assert(tok_bytes > 0 && "accumulated decoded text is empty");
    assert(stats_events == 1);
    assert(last_stats.requests_total == 1);
    assert(last_stats.batches_total == 1);
    assert(last_stats.tokens_generated == r1);
    assert(last_stats.n_generated == r1);
    assert(last_stats.seq_id >= 1);
    assert(last_stats.output_len > 0 && "append_output accumulated nothing");
    assert(last_stats.pending_after == 0 && "pending queue left orphaned");
    assert(last_stats.active_after == 0 && "active queue left orphaned");

    int before = tok_events;
    int r2 = li->generate(ls->state, "the quick brown fox", 5);
    printf("generate(\"the quick brown fox\", 5) -> %d tokens\n", r2);
    assert(r2 > 0);
    assert(tok_events - before >= r2);
    assert(stats_events == 2);
    assert(last_stats.requests_total == 2 && "request stats not incremented");
    assert(last_stats.batches_total == 2);
    assert(last_stats.tokens_generated == r1 + r2);
    assert(last_stats.pending_after == 0);
    assert(last_stats.active_after == 0);

    prism_shutdown(rt);
    printf("test_batch OK: %d + %d real tokens streamed, %zu decoded bytes, "
           "queue drained after each call\n", r1, r2, tok_bytes);
    return 0;
}
