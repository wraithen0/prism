#define _GNU_SOURCE
#include "prism/prism.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef struct { int reps, tokens; long long ms; } agg_t;

static void on_bench_result(void *ud, const prism_event *ev) {
    agg_t *a = ud;
    const prism_bench_evt *e = ev->data;
    a->reps++;
    a->tokens += e->tokens;
    a->ms += e->ms;
}

static const char *detect_format(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    int32_t hdr[8];
    size_t n = fread(hdr, 4, 8, f);
    fclose(f);
    if (n < 1) return NULL;
    switch (hdr[0]) {
    case 0x616b3432: return "llama2c";
    case (int32_t)0x4D535250: return "prism-pack";
    case (int32_t)0x46554747: return "gguf";
    case (int32_t)0x4E59534Du: return "moesyn";
    case (int32_t)0x314D4C41u: return "mla";
    default: break;
    }
    const char *ext = strrchr(path, '.');
    if (ext && !strcmp(ext, ".safetensors")) return "safetensors";
    if (n < 7) return NULL;
    int dim = hdr[0], hidden = hdr[1], nl = hdr[2], nh = hdr[3], nkv = hdr[4], vocab = hdr[5], seq = hdr[6];
    if (dim > 0 && hidden > 0 && nl > 0 && nh > 0 && nkv > 0 && vocab > 0 && seq > 0 &&
        nh % nkv == 0 && dim % nh == 0)
        return "llama2c";
    return NULL;
}

int prism_pipeline_prepare(prism_host *h, prism_config *pc) {
    const char *load = prism_cfg_get(pc, "pipeline.load", NULL);
    if (!load) {
        if (h) h->log(h, PRISM_LOG_ERROR, "pipeline: 'pipeline.load' is required");
        else fprintf(stderr, "prism: pipeline: 'pipeline.load' is required\n");
        return -1;
    }
    struct stat st;
    if (stat(load, &st) != 0) {
        if (h) h->log(h, PRISM_LOG_ERROR, "pipeline: cannot open %s", load);
        else fprintf(stderr, "prism: pipeline: cannot open %s\n", load);
        return -1;
    }

    const char *fmt = detect_format(load);
    if (!fmt) {

        if (h) h->log(h, PRISM_LOG_ERROR, "pipeline: %s: unrecognized checkpoint format", load);
        else fprintf(stderr, "prism: pipeline: %s: unrecognized checkpoint format\n", load);
        return -1;
    }

    const char *pack = prism_cfg_get(pc, "pipeline.pack", NULL);
    const char *model_path = load;
    if (pack) {
        if (strcmp(fmt, "llama2c") == 0) {
            if (prism_pack_quantize_q8(h, load, pack) != 0) return -1;
            model_path = pack;
        } else {
            if (h) h->log(h, PRISM_LOG_INFO,
                          "pipeline: %s is already a %s container; skipping pack", load, fmt);
        }
    }

    const char *model_plugin = "model.llama2c";
    if (strcmp(fmt, "moesyn") == 0) model_plugin = "model.moesyn";
    else if (strcmp(fmt, "mla") == 0) model_plugin = "model.mla";

    prism_cfg_set(pc, "model.path", model_path);
    prism_cfg_set(pc, "model.active", model_plugin);

    if (!prism_cfg_get(pc, "tokenizer.active", NULL)) {
        const char *tk = prism_cfg_get(pc, "pipeline.tokenizer", NULL);
        if (!tk) tk = !strcmp(fmt, "gguf") ? "tok.gguf" :
                      !strcmp(fmt, "safetensors") ? "tok.bpe" : "tok.byte";
        prism_cfg_set(pc, "tokenizer.active", tk);
    }
    if (!prism_cfg_get(pc, "kernels.active", NULL)) {
        const char *k = prism_cfg_get(pc, "pipeline.kernels", NULL);
        if (!k) k = !strcmp(model_plugin, "model.llama2c") ? "kernel.auto" : "kernel.ref";
        prism_cfg_set(pc, "kernels.active", k);
    }
    if (!prism_cfg_get(pc, "model.kv_q8", NULL)) {
        const char *kv = prism_cfg_get(pc, "pipeline.kv_q8", NULL);
        prism_cfg_set(pc, "model.kv_q8", kv ? kv : "0");
    }

    const char *mode = prism_cfg_get(pc, "pipeline.run", "bench");
    char boots[512];
    const char *tok = prism_cfg_get(pc, "tokenizer.active", "tok.byte");
    const char *kern = prism_cfg_get(pc, "kernels.active", "kernel.ref");
    const char *extra = "";
    if (!strcmp(kern, "kernel.auto")) extra = "kernel.sse2,kernel.avx2,kernel.avx512";
    else if (!strcmp(kern, "kernel.avx512")) extra = "kernel.avx2,kernel.avx512";
    else if (!strcmp(kern, "kernel.avx2") || !strcmp(kern, "kernel.sse2")) extra = kern;
    snprintf(boots, sizeof boots, "kernel.ref%s%s,%s,%s,%s,sampler.basic,loop.generate,bench.generate",
             *extra ? "," : "", extra,
             model_plugin, tok, strcmp(mode, "chat") == 0 ? ",io.cli" : "");
    prism_cfg_set(pc, "boot.plugins", boots);

    prism_cfg_set(pc, "run.bench", strcmp(mode, "chat") == 0 ? "0" : "1");

    static const char *bench_keys[] = { "reps", "warmup", "prompt", "max_new" };
    for (size_t i = 0; i < sizeof bench_keys / sizeof bench_keys[0]; i++) {
        char pk[64], bk[64];
        snprintf(pk, sizeof pk, "pipeline.bench.%s", bench_keys[i]);
        snprintf(bk, sizeof bk, "bench.%s", bench_keys[i]);
        const char *v = prism_cfg_get(pc, pk, NULL);
        if (v) prism_cfg_set(pc, bk, v);
    }

    if (h) h->log(h, PRISM_LOG_INFO,
                  "pipeline: %s (%s) → model.path=%s kernels=%s tokenizer=%s kv_q8=%s",
                  load, fmt, model_path, prism_cfg_get(pc, "kernels.active", "?"),
                  prism_cfg_get(pc, "tokenizer.active", "?"),
                  prism_cfg_get(pc, "model.kv_q8", "0"));
    return 0;
}

int prism_pipeline_run(prism_host *h) {
    agg_t agg = { 0, 0, 0 };
    h->on(h, "bench.result", on_bench_result, &agg);

    prism_service *b = h->require(h, "bench.generate");
    if (!b) return 1;
    if (((const prism_bench_iface *)b->iface)->run(b->state) != 0) return 1;

    double tps = agg.ms > 0 ? (double)agg.tokens * 1000.0 / (double)agg.ms : 0.0;
    long long gate = h->cfg_int(h, "pipeline.gate.tps", 0);
    int ship = gate <= 0 || (double)tps >= (double)gate;

    const char *report = h->cfg(h, "pipeline.report", NULL);
    if (report) {
        FILE *f = fopen(report, "w");
        if (f) {
            fprintf(f, "prism pipeline report\n");
            fprintf(f, "model: %s\n", h->cfg(h, "model.path", "?"));
            fprintf(f, "kernels: %s\n", h->cfg(h, "kernels.active", "?"));
            fprintf(f, "tokenizer: %s\n", h->cfg(h, "tokenizer.active", "?"));
            fprintf(f, "kv: %s\n", strcmp(h->cfg(h, "model.kv_q8", "0"), "0") ? "q8_0" : "f32");
            fprintf(f, "reps: %d\ntokens: %d\nms: %lld\n", agg.reps, agg.tokens, agg.ms);
            fprintf(f, "tps: %.1f\ngate: %lld tok/s\n", tps, gate);
            fprintf(f, "verdict: %s\n", ship ? "SHIP" : "DON'T SHIP");
            fclose(f);
        } else {
            h->log(h, PRISM_LOG_WARN, "pipeline: cannot write report %s", report);
        }
    }
    h->log(h, PRISM_LOG_INFO, "pipeline: %s — %.1f tok/s aggregate over %d rep(s) (gate %lld tok/s)",
           ship ? "SHIP" : "DON'T SHIP", tps, agg.reps, gate);
    return ship ? 0 : 4;
}
