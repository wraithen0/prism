#include "prism/prism.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PREFILL_CHUNK_MAX = 64 };

typedef struct {
    prism_host *host;
    const prism_model_iface *mi; void *mst;
    const prism_model_iface_v2 *mi2; void *m2st;
    const prism_tok_iface *ti; void *tst;
    const prism_sampler_iface *si; void *sst;
    int *ids;
    int batch;
    int *bpos;
    float *blogits;
    kv_cache_t *kvc;
    const prism_model_kv_iface *kvi; void *kvst;
    int kv_n_layers, kv_dim;
} Loop;

static unsigned long long prompt_hash(const int *ids, int n) {
    unsigned long long h = 14695981039346656037ULL;
    const unsigned char *p = (const unsigned char *)ids;
    unsigned long long len = (unsigned long long)n * sizeof(int);
    for (unsigned long long i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int lp_generate(void *st, const char *prompt, int max_new);
static const prism_loop_iface LOOP = { .abi = PRISM_ABI, .generate = lp_generate };

static int lp_init(prism_plugin *self, prism_host *host) {
    (void)self;
    Loop *l = calloc(1, sizeof *l);
    if (!l) return -1;
    l->host = host;
    self->state = l;
    return host->provide(host, "loop.generate", &LOOP, l);
}

static int list_has(const char *csv, const char *name) {
    size_t nl = strlen(name);
    const char *p = csv;
    while (p && *p) {
        while (*p == ' ' || *p == '\t' || *p == ',') p++;
        const char *e = p;
        while (*e && *e != ',') e++;
        size_t len = (size_t)(e - p);
        while (len && (p[len - 1] == ' ' || p[len - 1] == '\t')) len--;
        if (len == nl && !strncmp(p, name, nl)) return 1;
        p = *e ? e + 1 : e;
    }
    return 0;
}

static void lp_free(Loop *l) {
    if (!l) return;
    if (l->kvc) kv_cache_free(l->kvc);
    free(l->ids);
    free(l->bpos);
    free(l->blogits);
    free(l);
}

static int lp_start(prism_plugin *self) {
    Loop *l = self->state;
    prism_host *h = l->host;
    prism_service *ms = h->require(h, h->cfg(h, "model.active", "model.llama2c"));
    prism_service *ts = h->require(h, h->cfg(h, "tokenizer.active", "tok.byte"));
    prism_service *ss = h->require(h, h->cfg(h, "sampler.active", "sampler.basic"));
    if (!ms || !ts || !ss) return -1;
    l->mi = ms->iface; l->mst = ms->state;
    l->ti = ts->iface; l->tst = ts->state;
    l->si = ss->iface; l->sst = ss->state;

    l->batch = (int)h->cfg_int(h, "generate.prefill_batch", 8);
    if (l->batch < 1) l->batch = 1;
    if (l->batch > PREFILL_CHUNK_MAX) {
        h->log(h, PRISM_LOG_WARN, "loop: generate.prefill_batch %d clamped to %d",
               l->batch, PREFILL_CHUNK_MAX);
        l->batch = PREFILL_CHUNK_MAX;
    }
    if (l->batch > 1) {
        const char *mname = h->cfg(h, "model.active", "model.llama2c");
        if (!list_has(h->cfg(h, "model.v2_services", "model.llama2c"), mname)) {
            h->log(h, PRISM_LOG_DEBUG,
                   "loop: model '%s' is not in model.v2_services — per-token prefill", mname);
        } else {
            char svc[160];
            snprintf(svc, sizeof svc, "%s.v2", mname);
            prism_service *v2 = h->require(h, svc);
            if (v2 && v2->iface) {
                l->mi2 = v2->iface;
                l->m2st = v2->state;
                const prism_model_meta *meta = l->mi->meta(l->mst);
                if (!meta || meta->vocab_size <= 0) {
                    l->mi2 = NULL;
                } else {
                    l->bpos = malloc(PREFILL_CHUNK_MAX * sizeof(int));
                    l->blogits = malloc((size_t)meta->vocab_size * sizeof(float));
                    if (!l->bpos || !l->blogits) {
                        lp_free(l);
                        self->state = NULL;
                        h->log(h, PRISM_LOG_ERROR, "loop: out of memory for prefill batch");
                        return -1;
                    }
                    h->log(h, PRISM_LOG_INFO, "loop: batched prefill on (%s, %d tokens/chunk)",
                           svc, l->batch);
                }
            } else {
                h->log(h, PRISM_LOG_INFO, "loop: no %s service — per-token prefill", svc);
            }
        }
    }

    l->kvc = NULL;
    l->kvi = NULL;
    long kv_on = h->cfg_int(h, "cache.kv.enabled", 1);
    if (!kv_on) {
        h->log(h, PRISM_LOG_DEBUG, "loop: cache.kv.enabled=0 -- prefix reuse off");
    } else {
        const char *mname2 = h->cfg(h, "model.active", "model.llama2c");

        if (!list_has(h->cfg(h, "model.kv_services", "model.llama2c"), mname2)) {
            h->log(h, PRISM_LOG_DEBUG,
                   "loop: model '%s' is not in model.kv_services -- prefix reuse off",
                   mname2);
            return 0;
        }
        char ksvc[160];
        snprintf(ksvc, sizeof ksvc, "%s.kv", mname2);
        prism_service *kvs = h->require(h, ksvc);
        if (!kvs || !kvs->iface) {
            h->log(h, PRISM_LOG_INFO, "loop: no %s service -- prefix reuse off", ksvc);
        } else {
            const prism_model_kv_iface *kvi = (const prism_model_kv_iface *)kvs->iface;
            int nl = 0, kd = 0;
            if (kvi->abi != PRISM_ABI || !kvi->kv_layers ||
                kvi->kv_layers(kvs->state, &nl, &kd) != 0 || nl <= 0 || kd <= 0) {
                h->log(h, PRISM_LOG_INFO,
                       "loop: KV export unavailable (f32-KV only?) -- prefix reuse off");
            } else {
                long long maxm = (long long)h->cfg_int(h, "cache.kv.max_memory", 8589934592LL);
                size_t budget = maxm > 0 ? (size_t)maxm : (size_t)8589934592ULL;
                kv_cache_t *kc = kv_cache_create(h, nl, kd, budget);
                if (!kc) {
                    h->log(h, PRISM_LOG_WARN, "loop: kv_cache_create failed -- prefix reuse off");
                } else {
                    l->kvc = kc;
                    l->kvi = kvi;
                    l->kvst = kvs->state;
                    l->kv_n_layers = nl;
                    l->kv_dim = kd;
                    h->log(h, PRISM_LOG_INFO,
                           "loop: prefix KV cache on (%s, %d layers kv_dim=%d budget=%zu MB)",
                           ksvc, nl, kd, budget / (1024 * 1024));
                }
            }
        }
    }
    return 0;
}

static void lp_stop(prism_plugin *self) {
    Loop *l = self->state;
    lp_free(l);
    self->state = NULL;
}

static int lp_generate(void *st, const char *prompt, int max_new) {
    Loop *l = st;
    prism_host *h = l->host;
    const prism_model_meta *meta = l->mi->meta(l->mst);
    if (!meta || meta->vocab_size <= 0 || meta->seq_len <= 0) {
        h->log(h, PRISM_LOG_ERROR, "loop: no loaded model with valid vocabulary and context length");
        return -1;
    }
    int vocab = meta->vocab_size, seq = meta->seq_len;

    int bos = l->ti->bos(l->tst);
    int bos_mode = (int)h->cfg_int(h, "generate.bos", -1);
    int use_bos = bos_mode == 1 || (bos_mode == -1 && bos >= 0);
    if (use_bos && (bos < 0 || bos >= vocab)) {
        h->log(h, PRISM_LOG_ERROR, "loop: requested BOS token is unavailable or out of vocabulary");
        return -1;
    }

    if (!l->ids) {
        l->ids = malloc((size_t)seq * sizeof(int));
        if (!l->ids) { h->log(h, PRISM_LOG_ERROR, "loop: out of memory"); return -1; }
    }
    int n = prompt ? l->ti->encode(l->tst, prompt, l->ids + use_bos, seq - 1) : 0;
    if (n < 0) {
        h->log(h, PRISM_LOG_ERROR, "loop: cannot encode prompt (maximum %d tokens)", seq - 1);
        return -1;
    }
    if (use_bos) l->ids[0] = bos;
    n += use_bos;
    if (n == 0) return 0;

    l->mi->reset(l->mst);
    long t0 = h->now_ms(h);
    const float *logits = NULL;

    int kv_hit = 0;
    if (l->kvc && l->kvi && n > 0) {
        unsigned long long ph = prompt_hash(l->ids, n);
        float *ck = NULL, *cv = NULL;
        int ck_nl = 0, ck_kd = 0, ck_entry = 0;
        int hgot = kv_cache_lookup_prefix(l->kvc, l->ids, n,
                                          &ck, &cv, &ck_nl, &ck_kd, &ck_entry);
        if (hgot < 0) hgot = 0;
        if (hgot > n) hgot = n;
        if (hgot > 0) {
            if (ck_nl != l->kv_n_layers || ck_kd != l->kv_dim || ck_entry <= 0) {
                h->log(h, PRISM_LOG_WARN, "loop: KV prefix dims mismatch -- full prefill");
                kv_cache_release_ptr(l->kvc, ck);
            } else {
                size_t hrow = (size_t)l->kv_dim * 4;
                size_t hbytes = (size_t)hgot * hrow * 2;
                float *tmp = hbytes ? malloc(hbytes) : NULL;
                if (!tmp) {
                    h->log(h, PRISM_LOG_WARN, "loop: KV restore OOM -- full prefill");
                    kv_cache_release_ptr(l->kvc, ck);
                } else {
                    int ok = 1;
                    for (int lyr = 0; lyr < l->kv_n_layers && ok; lyr++) {
                        const float *sk = ck + (size_t)lyr * ck_entry * l->kv_dim;
                        const float *sv = cv + (size_t)lyr * ck_entry * l->kv_dim;
                        memcpy(tmp, sk, (size_t)hgot * l->kv_dim * 4);
                        memcpy(tmp + (size_t)hgot * l->kv_dim, sv,
                               (size_t)hgot * l->kv_dim * 4);
                        if (l->kvi->kv_load(l->kvst, lyr, tmp, hbytes) != 0) ok = 0;
                    }
                    free(tmp);
                    kv_cache_release_ptr(l->kvc, ck);
                    if (!ok || l->kvi->kv_set_positions(l->kvst, hgot) != 0) {
                        h->log(h, PRISM_LOG_WARN, "loop: KV restore failed -- full prefill");
                        l->mi->reset(l->mst);
                    } else {
                        kv_hit = hgot;
                        h->log(h, PRISM_LOG_DEBUG,
                               "loop: KV prefix hit %d/%d tokens (hash %016llx)",
                               kv_hit, n, ph);
                    }
                }
            }
        } else {
            h->log(h, PRISM_LOG_DEBUG, "loop: KV prefix miss (%d prompt tokens)", n);
        }
    }
    int pos = kv_hit > 0 ? kv_hit - 1 : 0;

    for (int i = kv_hit > 0 ? kv_hit - 1 : 0; i < n; ) {
        int cnt = n - i;
        if (cnt > l->batch) cnt = l->batch;
        if (cnt > seq - pos) cnt = seq - pos;
        int rc = -1;
        if (cnt > 1 && l->mi2) {
            for (int j = 0; j < cnt; j++) l->bpos[j] = pos + j;

            rc = l->mi2->forward_batch(l->m2st, l->ids + i, l->bpos, NULL, cnt, l->blogits);
            if (rc == 0) {
                logits = l->blogits;
                i += cnt;
                pos += cnt;
                continue;
            }
            h->log(h, PRISM_LOG_DEBUG,
                   "loop: model declined batched prefill (%d tokens); per-token from pos %d",
                   cnt, pos);
            l->mi2 = NULL;
        }
        logits = l->mi->forward(l->mst, l->ids[i], pos++);
        if (!logits) return -1;
        i++;
    }

    int eos = l->ti->eos(l->tst);
    int max_gen = max_new < seq - pos ? max_new : seq - pos;
    int produced = 0;
    while (produced < max_gen) {
        int next = l->si->sample(l->sst, logits, vocab);
        if (next < 0 || next >= vocab) {
            h->log(h, PRISM_LOG_ERROR, "loop: sampler returned invalid token %d", next);
            return -1;
        }
        int plen = 0;
        const char *piece = next == eos ? NULL : l->ti->decode(l->tst, next, &plen);
        prism_token_evt ev = { next, piece, piece ? plen : 0, pos };
        h->emit(h, "token", &ev);
        produced++;
        if (eos >= 0 && next == eos) break;
        if (produced < max_gen) {
            logits = l->mi->forward(l->mst, next, pos++);
            if (!logits) return -1;
        }
    }

    if (l->kvc && l->kvi && n > 0) {
        size_t kd = (size_t)l->kv_dim;
        size_t stage_elems = (size_t)l->kv_n_layers * (size_t)n * kd;

        float *k_stage = stage_elems ? malloc(stage_elems * 4) : NULL;
        float *v_stage = stage_elems ? malloc(stage_elems * 4) : NULL;
        float *tmp = n ? malloc((size_t)n * kd * 4 * 2) : NULL;
        if (k_stage && v_stage && tmp) {
            size_t hbytes = (size_t)n * kd * 4 * 2;
            int ok = 1;
            for (int lyr = 0; lyr < l->kv_n_layers && ok; lyr++) {
                if (l->kvi->kv_store(l->kvst, lyr, tmp, hbytes) != 0) {
                    ok = 0;
                } else {
                    memcpy(k_stage + (size_t)lyr * n * kd, tmp, (size_t)n * kd * 4);
                    memcpy(v_stage + (size_t)lyr * n * kd, tmp + (size_t)n * kd,
                           (size_t)n * kd * 4);
                }
            }
            if (ok) (void)kv_cache_store(l->kvc, l->ids, n, k_stage, v_stage);
        }
        free(k_stage);
        free(v_stage);
        free(tmp);
    }
    long dt = h->now_ms(h) - t0;
    h->log(h, PRISM_LOG_INFO, "loop: %d prompt + %d generated token(s) in %ld ms (%.1f tok/s)",
           n, produced, dt, dt > 0 ? produced * 1000.0 / dt : 0.0);
    return produced;
}

const prism_plugin *prism_plugin__loop_generate(void) {    static prism_plugin p = {
        .abi = PRISM_ABI, .name = "loop.generate", .version = "0.1.0",
        .layer = PRISM_LAYER_LOOP, .priority = 100,
        .init = lp_init, .start = lp_start, .stop = lp_stop,
    };
    return &p;
}
