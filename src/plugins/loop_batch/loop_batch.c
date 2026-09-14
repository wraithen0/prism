#define _GNU_SOURCE
#include "prism/prism.h"

#include "kvpool.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { POOL_FALLBACK_N_LAYERS = 2, POOL_FALLBACK_KV_DIM = 64 };

enum { PREFILL_CHUNK_MAX = 64 };

typedef enum {
    REQ_PENDING = 0,
    REQ_PREFILLING,
    REQ_DECODING,
    REQ_DONE
} req_state_t;

typedef struct request {
    int seq_id;
    char *prompt;
    int *tokens;
    int n_tokens;
    int max_new;
    int n_generated;
    req_state_t state;
    int pos;

    char *output;
    size_t output_len, output_cap;

    int *block_indices;
    int n_blocks, block_cap;

    struct request *next;
} request_t;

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

typedef struct {
    prism_host *host;

    const prism_model_iface *mi;
    void *mst;

    const prism_model_iface_v2 *mi_v2;
    void *mi_v2_state;
    int use_model_v2;
    int prefill_batch;
    const prism_tok_iface *ti;
    void *tst;
    const prism_sampler_iface *si;
    void *sst;

    kvpool_t *pool;

    request_t *pending;
    request_t *active;
    int n_active;

    int max_sequences;
    int max_batch_tokens;
    int next_seq_id;

    struct {
        long long requests;
        long long tokens_generated;
        long long batches;
    } stats;
} BatchState;

static void queue_push(request_t **head, request_t *r) {
    r->next = *head;
    *head = r;
}

static void queue_unlink(request_t **head, request_t *r) {
    while (*head) {
        if (*head == r) { *head = r->next; r->next = NULL; return; }
        head = &(*head)->next;
    }
}

static int queue_len(const request_t *head) {
    int n = 0;
    for (; head; head = head->next) n++;
    return n;
}

static request_t *request_create(BatchState *bs, const char *prompt,
                                 int *tokens, int n_tokens, int max_new) {
    request_t *r = calloc(1, sizeof(*r));
    if (!r) return NULL;

    r->seq_id = bs->next_seq_id++;
    r->prompt = strdup(prompt ? prompt : "");
    r->tokens = malloc((size_t)(n_tokens > 0 ? n_tokens : 1) * sizeof(int));
    if (!r->prompt || !r->tokens) {
        free(r->prompt); free(r->tokens); free(r);
        return NULL;
    }
    memcpy(r->tokens, tokens, (size_t)n_tokens * sizeof(int));
    r->n_tokens = n_tokens;
    r->max_new = max_new;
    r->n_generated = 0;
    r->state = REQ_PENDING;
    r->pos = 0;
    r->output = malloc(1024);
    if (!r->output) { free(r->prompt); free(r->tokens); free(r); return NULL; }
    r->output_cap = 1024;
    r->output_len = 0;
    r->output[0] = 0;
    r->block_indices = NULL;
    r->n_blocks = 0;
    r->block_cap = 0;
    r->next = NULL;

    return r;
}

static void request_free(request_t *r) {
    if (!r) return;
    free(r->prompt);
    free(r->tokens);
    free(r->output);
    free(r->block_indices);
    free(r);
}

static void append_output(request_t *r, const char *text, int len) {
    if (!text || len <= 0) return;
    if (r->output_len + (size_t)len + 1 > r->output_cap) {
        size_t cap = r->output_cap;
        while (r->output_len + (size_t)len + 1 > cap) cap *= 2;
        char *p = realloc(r->output, cap);
        if (!p) return;
        r->output = p;
        r->output_cap = cap;
    }
    memcpy(r->output + r->output_len, text, (size_t)len);
    r->output_len += (size_t)len;
    r->output[r->output_len] = 0;
}

static int batch_generate(void *st, const char *prompt, int max_new) {
    BatchState *bs = st;
    prism_host *h = bs->host;
    const prism_model_meta *meta = bs->mi->meta(bs->mst);
    int vocab = meta->vocab_size;
    int seq = meta->seq_len > 0 ? meta->seq_len : 4096;

    int bos = bs->ti->bos(bs->tst);
    int bos_mode = (int)h->cfg_int(h, "generate.bos", -1);
    int use_bos = bos_mode == 1 || (bos_mode == -1 && bos >= 0);

    int *ids = malloc((size_t)seq * sizeof(int));
    if (!ids) { h->log(h, PRISM_LOG_ERROR, "loop.batch: out of memory"); return -1; }
    int n = prompt ? bs->ti->encode(bs->tst, prompt, ids + use_bos, seq - 1) : 0;
    if (n < 0) {
        h->log(h, PRISM_LOG_ERROR, "loop.batch: prompt too long (max %d tokens)", seq - 1);
        free(ids);
        return -1;
    }
    if (use_bos) ids[0] = bos;
    n += use_bos;

    request_t *r = request_create(bs, prompt, ids, n, max_new);
    free(ids);
    if (!r) { h->log(h, PRISM_LOG_ERROR, "loop.batch: out of memory"); return -1; }
    queue_push(&bs->pending, r);
    bs->stats.requests++;

    if (n == 0) {
        r->state = REQ_DONE;
        queue_unlink(&bs->pending, r);
        batch_stats_evt sev = { bs->stats.requests, bs->stats.tokens_generated,
                                bs->stats.batches, r->seq_id, 0,
                                queue_len(bs->pending), bs->n_active,
                                (int)r->output_len };
        h->emit(h, "batch.stats", &sev);
        request_free(r);
        return 0;
    }

    queue_unlink(&bs->pending, r);
    queue_push(&bs->active, r);
    bs->n_active++;

    r->state = REQ_PREFILLING;
    bs->mi->reset(bs->mst);
    long t0 = h->now_ms(h);
    const float *logits = NULL;
    int pos = 0;
    int produced = 0;
    int rc = 0;

    float *blg = NULL;
    int *bpos = NULL;
    const prism_model_iface_v2 *v2 = NULL;
    if (bs->mi_v2 && bs->prefill_batch > 1 && vocab > 0) {
        blg = malloc((size_t)vocab * sizeof(float));
        bpos = malloc((size_t)PREFILL_CHUNK_MAX * sizeof(int));
        v2 = (blg && bpos) ? bs->mi_v2 : NULL;
    }
    for (int i = 0; i < r->n_tokens; ) {
        int cnt = r->n_tokens - i;
        if (cnt > bs->prefill_batch) cnt = bs->prefill_batch;
        if (pos + cnt > seq) cnt = seq - pos;
        if (v2 && cnt > 1) {
            for (int j = 0; j < cnt; j++) bpos[j] = pos + j;

            if (v2->forward_batch(bs->mi_v2_state, r->tokens + i, bpos, NULL, cnt, blg) == 0) {
                logits = blg;
                i += cnt;
                pos += cnt;
                continue;
            }
            v2 = NULL;
            h->log(h, PRISM_LOG_DEBUG, "loop.batch: model declined batched prefill; v1 path");
        }
        logits = bs->mi->forward(bs->mst, r->tokens[i], pos++);
        if (!logits) { rc = -1; break; }
        i++;
    }

    if (rc == 0) {
        r->state = REQ_DECODING;
        int eos = bs->ti->eos(bs->tst);
        int max_gen = max_new < seq - pos ? max_new : seq - pos;
        while (produced < max_gen) {
            int next = bs->si->sample(bs->sst, logits, vocab);
            int plen = 0;
            const char *piece = next >= 0 ? bs->ti->decode(bs->tst, next, &plen) : NULL;
            prism_token_evt ev = { next, piece, piece ? plen : 0, pos };
            h->emit(h, "token", &ev);
            if (piece) append_output(r, piece, plen);
            produced++;
            r->n_generated = produced;
            if (eos >= 0 && next == eos) break;
            if (produced < max_gen) {
                logits = bs->mi->forward(bs->mst, next, pos++);
                if (!logits) { rc = -1; break; }
            }
        }
    }
    if (rc < 0) h->log(h, PRISM_LOG_ERROR, "loop.batch: seq=%d forward failed", r->seq_id);
    free(bpos);
    free(blg);

    produced = rc < 0 && produced == 0 ? -1 : produced;
    r->state = REQ_DONE;
    queue_unlink(&bs->active, r);
    bs->n_active--;
    if (produced > 0) bs->stats.tokens_generated += produced;
    bs->stats.batches++;
    long dt = h->now_ms(h) - t0;
    h->log(h, PRISM_LOG_INFO,
           "loop.batch: seq=%d %d prompt + %d generated token(s) in %ld ms (%.1f tok/s)",
           r->seq_id, n, produced < 0 ? 0 : produced, dt,
           dt > 0 && produced > 0 ? produced * 1000.0 / dt : 0.0);

    batch_stats_evt sev = { bs->stats.requests, bs->stats.tokens_generated,
                            bs->stats.batches, r->seq_id,
                            produced < 0 ? 0 : produced,
                            queue_len(bs->pending), bs->n_active,
                            (int)r->output_len };
    h->emit(h, "batch.stats", &sev);
    request_free(r);
    return produced;
}

static const prism_loop_iface BATCH_IFACE = {
    .abi = PRISM_ABI,
    .generate = batch_generate,
};

static int batch_init(prism_plugin *self, prism_host *host) {
    BatchState *bs = calloc(1, sizeof(*bs));
    if (!bs) return -1;

    bs->host = host;
    bs->next_seq_id = 1;

    bs->max_sequences = (int)host->cfg_int(host, "batch.max_sequences", 8);
    bs->max_batch_tokens = (int)host->cfg_int(host, "batch.max_tokens", 128);

    self->state = bs;

    return host->provide(host, "loop.batch", &BATCH_IFACE, bs);
}

static int batch_start(prism_plugin *self) {
    BatchState *bs = self->state;
    prism_host *h = bs->host;

    prism_service *ms = h->require(h, h->cfg(h, "model.active", "model.llama2c"));
    if (!ms) return -1;
    bs->mi = ms->iface;
    bs->mst = ms->state;

    bs->use_model_v2 = (int)h->cfg_int(h, "batch.model_v2", 0) != 0;
    bs->prefill_batch = (int)h->cfg_int(h, "generate.prefill_batch", 8);
    if (bs->prefill_batch < 1) bs->prefill_batch = 1;
    if (bs->prefill_batch > PREFILL_CHUNK_MAX) bs->prefill_batch = PREFILL_CHUNK_MAX;
    bs->mi_v2 = NULL;
    bs->mi_v2_state = NULL;
    if (bs->use_model_v2) {
        char svc[160];
        snprintf(svc, sizeof svc, "%s.v2", h->cfg(h, "model.active", "model.llama2c"));
        prism_service *v2 = h->require(h, svc);
        if (v2 && v2->iface && v2->state) {
            bs->mi_v2 = v2->iface;
            bs->mi_v2_state = v2->state;
            h->log(h, PRISM_LOG_INFO,
                   "loop.batch: %s provides prism_model_iface_v2, batched prefill ready "
                   "(generate.prefill_batch=%d)", svc, bs->prefill_batch);
        } else {
            h->log(h, PRISM_LOG_WARN,
                   "loop.batch: batch.model_v2=1 but no '%s' service — v1 path only", svc);
        }
    } else {
        h->log(h, PRISM_LOG_INFO,
               "loop.batch: model capability gate closed (batch.model_v2=0) — v1 path only");
    }

    prism_service *ts = h->require(h, h->cfg(h, "tokenizer.active", "tok.byte"));
    if (!ts) return -1;
    bs->ti = ts->iface;
    bs->tst = ts->state;

    prism_service *ss = h->require(h, h->cfg(h, "sampler.active", "sampler.basic"));
    if (!ss) return -1;
    bs->si = ss->iface;
    bs->sst = ss->state;

    const prism_model_meta *meta = bs->mi->meta(bs->mst);
    int n_layers = meta && meta->n_layers > 0 ? meta->n_layers : 0;
    int heads = meta && meta->n_heads > 0 ? meta->n_heads : 0;
    int kv_heads = meta && meta->n_kv_heads > 0 ? meta->n_kv_heads : heads;
    int dim = meta && meta->dim > 0 ? meta->dim : 0;
    int kv_dim = 0;
    if (heads > 0 && kv_heads > 0 && dim > 0 && dim % heads == 0)
        kv_dim = kv_heads * (dim / heads);
    if (n_layers <= 0) {
        h->log(h, PRISM_LOG_WARN, "loop.batch: model meta has no usable n_layers; "
                                  "falling back to %d", POOL_FALLBACK_N_LAYERS);
        n_layers = POOL_FALLBACK_N_LAYERS;
    }
    if (kv_dim <= 0) {
        h->log(h, PRISM_LOG_WARN, "loop.batch: model meta has no usable kv_dim; "
                                  "falling back to %d", POOL_FALLBACK_KV_DIM);
        kv_dim = POOL_FALLBACK_KV_DIM;
    }
    int n_blocks = (int)h->cfg_int(h, "batch.kv_blocks", 256);
    if (n_blocks <= 0) n_blocks = 256;

    bs->pool = kvpool_create(n_blocks, 32, n_layers, kv_dim);
    if (!bs->pool) return -1;

    h->log(h, PRISM_LOG_INFO,
           "loop.batch: max_seq=%d, max_tokens=%d, kv_blocks=%d, pool n_layers=%d kv_dim=%d "
           "(from model meta)",
           bs->max_sequences, bs->max_batch_tokens, n_blocks, n_layers, kv_dim);

    return 0;
}

static void batch_stop(prism_plugin *self) {
    BatchState *bs = self->state;
    if (!bs) return;

    request_t *r = bs->pending;
    while (r) {
        request_t *next = r->next;
        request_free(r);
        r = next;
    }
    r = bs->active;
    while (r) {
        request_t *next = r->next;
        request_free(r);
        r = next;
    }

    if (bs->pool) kvpool_free_pool(bs->pool);

    free(bs);
}

const prism_plugin *prism_plugin__loop_batch(void) {
    static prism_plugin p = {
        .abi = PRISM_ABI, .name = "loop.batch", .version = "0.1.0",
        .layer = PRISM_LAYER_LOOP, .priority = 90,
        .init = batch_init, .start = batch_start, .stop = batch_stop,
    };
    return &p;
}
