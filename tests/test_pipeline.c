#include "prism/prism.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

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

static int run_pipeline(const char *gate_tps, const char *report_path, int *rc) {
    prism_config *pc = prism_config_new();
    prism_cfg_set(pc, "pipeline.load", "/tmp/prism-pipe.bin");
    prism_cfg_set(pc, "pipeline.pack", "/tmp/prism-pipe.q8.prism");
    prism_cfg_set(pc, "pipeline.bench.reps", "2");
    prism_cfg_set(pc, "pipeline.bench.warmup", "1");
    prism_cfg_set(pc, "pipeline.bench.max_new", "8");
    prism_cfg_set(pc, "pipeline.kv_q8", "1");
    prism_cfg_set(pc, "pipeline.gate.tps", (char *)gate_tps);
    if (report_path) prism_cfg_set(pc, "pipeline.report", (char *)report_path);

    if (prism_pipeline_prepare(NULL, pc) != 0) { prism_cfg_free(pc); free(pc); return -1; }

    char *args[] = { "test_pipeline", "--log.level", "warn", NULL };
    prism_runtime *rt = prism_boot_with_config(3, args, 0, pc);
    if (!rt) { prism_cfg_free(pc); free(pc); return -1; }
    *rc = prism_pipeline_run(prism_runtime_host(rt));
    prism_shutdown(rt);
    prism_cfg_free(pc);
    free(pc);
    return 0;
}

int main(void) {
    assert(write_model("/tmp/prism-pipe.bin") == 0);
    unlink("/tmp/prism-pipe.q8.prism");
    unlink("/tmp/prism-pipe-report.txt");

    {
        prism_config *pc = prism_config_new();
        prism_cfg_set(pc, "pipeline.load", "/tmp/prism-pipe.bin");
        assert(prism_pipeline_prepare(NULL, pc) == 0);
        assert(strcmp(prism_cfg_get(pc, "model.active", ""), "model.llama2c") == 0);
        assert(strcmp(prism_cfg_get(pc, "model.path", ""), "/tmp/prism-pipe.bin") == 0);
        assert(strcmp(prism_cfg_get(pc, "tokenizer.active", ""), "tok.byte") == 0);
        assert(strstr(prism_cfg_get(pc, "boot.plugins", ""), "model.llama2c") != NULL);
        assert(strcmp(prism_cfg_get(pc, "run.bench", ""), "1") == 0);
        prism_cfg_free(pc);
        free(pc);
    }

    int rc = -1;
    assert(run_pipeline("1", "/tmp/prism-pipe-report.txt", &rc) == 0);
    assert(rc == 0);
    struct stat st;
    assert(stat("/tmp/prism-pipe.q8.prism", &st) == 0);

    {
        FILE *f = fopen("/tmp/prism-pipe-report.txt", "r");
        assert(f);
        char buf[2048];
        size_t n = fread(buf, 1, sizeof buf - 1, f);
        buf[n] = 0;
        fclose(f);
        assert(strstr(buf, "verdict: SHIP"));
        assert(strstr(buf, "q8_0"));
        assert(strstr(buf, "tps:"));
    }

    assert(run_pipeline("100000000", "/tmp/prism-pipe-report.txt", &rc) == 0);
    assert(rc == 4);
    {
        FILE *f = fopen("/tmp/prism-pipe-report.txt", "r");
        assert(f);
        char buf[2048];
        size_t n = fread(buf, 1, sizeof buf - 1, f);
        buf[n] = 0;
        fclose(f);
        assert(strstr(buf, "verdict: DON'T SHIP"));
    }

    printf("test_pipeline OK (pack → bench → gate: SHIP exit 0 / DON'T SHIP exit 4, report artifact)\n");
    return 0;
}
