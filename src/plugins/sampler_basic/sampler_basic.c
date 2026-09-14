#include "prism/prism.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct { float v; int i; } Pair;

typedef struct {
    prism_host *host;
    double temp, top_p;
    int top_k;
    uint64_t rng;
    Pair *pairs;
    float *probs;
    int cap;
} S;

static uint32_t pcg32(S *s) {
    uint64_t old = s->rng;
    s->rng = old * 6364136223846793005ULL + 1442695040888963407ULL;
    uint32_t xs = (uint32_t)(((old >> 18u) ^ old) >> 27u);
    uint32_t rot = old >> 59u;
    return (xs >> rot) | (xs << ((-rot) & 31));
}

static double rnd01(S *s) { return (double)(pcg32(s) >> 8) * (1.0 / 16777216.0); }

static int cmp_desc(const void *a, const void *b) {
    float x = ((const Pair *)a)->v, y = ((const Pair *)b)->v;
    return (x < y) - (x > y);
}

static int sm_sample(void *st, const float *logits, int n) {
    S *s = st;
    if (n <= 0) return -1;
    if (n > s->cap) {
        s->pairs = realloc(s->pairs, (size_t)n * sizeof *s->pairs);
        s->probs = realloc(s->probs, (size_t)n * sizeof *s->probs);
        s->cap = n;
    }
    if (s->temp <= 1e-6) {
        int best = 0;
        for (int i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }
    for (int i = 0; i < n; i++) s->pairs[i] = (Pair){ (float)(logits[i] / s->temp), i };
    qsort(s->pairs, (size_t)n, sizeof(Pair), cmp_desc);

    int m = (s->top_k > 0 && s->top_k < n) ? s->top_k : n;
    float mx = s->pairs[0].v, sum = 0.f;
    for (int i = 0; i < m; i++) { s->probs[i] = expf(s->pairs[i].v - mx); sum += s->probs[i]; }
    if (s->top_p < 1.0) {
        float cum = 0.f;
        for (int i = 0; i < m; i++) {
            cum += s->probs[i] / sum;
            if (cum >= s->top_p) { m = i + 1; break; }
        }
    }
    float s2 = 0.f;
    for (int i = 0; i < m; i++) s2 += s->probs[i];
    double r = rnd01(s) * (double)s2, acc = 0.f;
    for (int i = 0; i < m; i++) {
        acc += s->probs[i];
        if (r <= (double)acc) return s->pairs[i].i;
    }
    return s->pairs[m - 1].i;
}

static void sm_set_params(void *st, double temperature, double top_p, int top_k,
                          long seed) {
    S *s = st;
    s->temp = temperature > 0.0 ? temperature : 0.0;
    s->top_p = (top_p > 0.0 && top_p <= 1.0) ? top_p : 1.0;
    s->top_k = top_k > 0 ? top_k : 0;
    if (seed != 0) s->rng = (uint64_t)seed ^ 0x9E3779B97F4A7C15ULL;
}

static const prism_sampler_iface IFACE = {
    .abi = PRISM_ABI, .sample = sm_sample, .set_params = sm_set_params
};

static int sm_init(prism_plugin *self, prism_host *host) {
    (void)self;
    S *s = calloc(1, sizeof *s);
    if (!s) return -1;
    s->host = host;
    self->state = s;
    return host->provide(host, "sampler.basic", &IFACE, s);
}

static int sm_start(prism_plugin *self) {
    S *s = self->state;
    prism_host *h = s->host;

    sm_set_params(s, h->cfg_num(h, "sampler.temperature", 1.0),
                     h->cfg_num(h, "sampler.top_p", 1.0),
                     (int)h->cfg_int(h, "sampler.top_k", 0),
                     (long)h->cfg_int(h, "sampler.seed", 0));
    s->rng = (uint64_t)h->cfg_int(h, "sampler.seed", 0) ^ 0x9E3779B97F4A7C15ULL;
    h->log(h, PRISM_LOG_DEBUG, "sampler.basic: temp=%.2f top_k=%d top_p=%.2f", s->temp, s->top_k, s->top_p);
    return 0;
}

static void sm_stop(prism_plugin *self) {
    S *s = self->state;
    free(s->pairs); free(s->probs); free(s);
}

const prism_plugin *prism_plugin__sampler_basic(void) {
    static prism_plugin p = {
        .abi = PRISM_ABI, .name = "sampler.basic", .version = "0.1.0",
        .layer = PRISM_LAYER_SAMPLER, .priority = 100,
        .init = sm_init, .start = sm_start, .stop = sm_stop,
    };
    return &p;
}
