#define _GNU_SOURCE
#include "prism/prism.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MOESYN_MAGIC 0x4E59534Du

typedef struct {
    prism_host *host;
    prism_kernels *kern;
    prism_expert_cache *ec;
    prism_model_meta meta;
    const float *tok_emb, *rms_att, *wq, *wk, *wv, *wo, *rms_ffn, *rms_final, *wcls, *router;
    float *x, *xb, *xb2, *q, *k, *v, *att, *hb, *hb2, *er, *t1, *t2, *logits;
    float *kcache, *vcache;
    void *map;
    size_t map_size;
    int dim, hidden, n_layers, n_heads, n_kv, seq_len, head_size, kv_dim, kv_mul, vocab, n_experts;
    long long expert_bytes;
    int loaded;
} MoE;

static MoE M;

static void moe_reset(void *st);

static int moe_start(prism_plugin *self);
static void moe_stop(prism_plugin *self);

static void moe_unload_int(MoE *m) {
    free(m->x); free(m->xb); free(m->xb2); free(m->q); free(m->k); free(m->v);
    free(m->att); free(m->hb); free(m->hb2); free(m->er); free(m->t1); free(m->t2);
    free(m->logits); free(m->kcache); free(m->vcache);
    if (m->map) munmap(m->map, m->map_size);
    if (m->ec) prism_expert_cache_free(m->ec);
    m->ec = NULL;
    m->map = NULL; m->map_size = 0;
    m->x = m->xb = m->xb2 = m->q = m->k = m->v = m->att = NULL;
    m->hb = m->hb2 = m->er = m->t1 = m->t2 = m->logits = NULL;
    m->kcache = m->vcache = NULL;
    m->loaded = 0;
}

static int moe_finish(MoE *m) {
    prism_host *h = m->host;
    int dim = m->dim;
    m->meta = (prism_model_meta){
        .arch = "moesyn", .vocab_size = m->vocab, .dim = dim, .hidden_dim = m->hidden,
        .n_layers = m->n_layers, .n_heads = m->n_heads, .n_kv_heads = m->n_kv,
        .seq_len = m->seq_len, .shared_classifier = 0,
    };
    m->x = malloc(dim * 4); m->xb = malloc(dim * 4); m->xb2 = malloc(dim * 4);
    m->q = malloc(dim * 4); m->k = malloc(m->kv_dim * 4); m->v = malloc(m->kv_dim * 4);
    m->att = malloc((size_t)m->n_heads * m->seq_len * 4);
    m->hb = malloc(m->hidden * 4); m->hb2 = malloc(m->hidden * 4);
    m->er = malloc((size_t)m->n_experts * 4);
    m->t1 = malloc(dim * 4); m->t2 = malloc(dim * 4);
    m->logits = malloc((size_t)m->vocab * 4);
    m->kcache = malloc((size_t)m->n_layers * m->seq_len * m->kv_dim * 4);
    m->vcache = malloc((size_t)m->n_layers * m->seq_len * m->kv_dim * 4);
    if (!m->x || !m->xb || !m->xb2 || !m->q || !m->k || !m->v || !m->att || !m->hb ||
        !m->hb2 || !m->er || !m->t1 || !m->t2 || !m->logits || !m->kcache || !m->vcache) {
        h->log(h, PRISM_LOG_ERROR, "model.moesyn: out of memory");
        moe_unload_int(m);
        return -1;
    }
    m->loaded = 1;
    moe_reset(m);
    return 0;
}

static int moe_load(MoE *m, const char *path) {
    prism_host *h = m->host;
    FILE *f = fopen(path, "rb");
    if (!f) { h->log(h, PRISM_LOG_ERROR, "model.moesyn: cannot open %s", path); return -1; }
    int32_t hdr[11];
    if (fread(hdr, 4, 11, f) != 11 || hdr[0] != (int32_t)MOESYN_MAGIC) {
        h->log(h, PRISM_LOG_ERROR, "model.moesyn: %s: bad magic/header", path);
        fclose(f);
        return -1;
    }
    fclose(f);
    int dim = hdr[2], hidden = hdr[3], nl = hdr[4], nh = hdr[5], nkv = hdr[6];
    int vocab = hdr[7], seq = hdr[8], ne = hdr[9];
    long long ebytes = hdr[10];
    if (dim <= 0 || hidden <= 0 || nl <= 0 || nh <= 0 || nkv <= 0 || nh % nkv || dim % nh ||
        vocab <= 0 || seq <= 0 || ne <= 0 || ebytes <= 0) {
        h->log(h, PRISM_LOG_ERROR, "model.moesyn: %s: invalid hyperparams", path);
        return -1;
    }

    size_t total = 11 * 4;
    long long L = nl;
    total += 4ULL * ((long long)vocab * dim + L * dim + L * (long long)dim * dim
                   + 2LL * L * dim * (nkv * (dim / nh)) + L * (long long)dim * dim
                   + L * dim + dim + (long long)vocab * dim
                   + L * (long long)dim * ne);
    int fd = open(path, O_RDONLY);
    if (fd < 0) { h->log(h, PRISM_LOG_ERROR, "model.moesyn: cannot open %s", path); return -1; }
    m->map = mmap(NULL, total, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m->map == MAP_FAILED) { m->map = NULL; h->log(h, PRISM_LOG_ERROR, "model.moesyn: mmap failed"); return -1; }
    m->map_size = total;

    const float *p = (const float *)((const char *)m->map + 11 * 4);
    m->tok_emb = p;   p += (long long)vocab * dim;
    m->rms_att = p;   p += L * dim;
    m->wq = p;        p += L * (long long)dim * dim;
    m->wk = p;        p += L * dim * (nkv * (dim / nh));
    m->wv = p;        p += L * dim * (nkv * (dim / nh));
    m->wo = p;        p += L * (long long)dim * dim;
    m->rms_ffn = p;   p += L * dim;
    m->rms_final = p; p += dim;
    m->wcls = p;      p += (long long)vocab * dim;
    m->router = p;

    m->dim = dim; m->hidden = hidden; m->n_layers = nl; m->n_heads = nh; m->n_kv = nkv;
    m->seq_len = seq; m->head_size = dim / nh; m->kv_dim = nkv * (dim / nh);
    m->kv_mul = nh / nkv; m->vocab = vocab; m->n_experts = ne; m->expert_bytes = ebytes;

    const char *store = h->cfg(h, "model.expert_store", NULL);
    if (!store) {
        h->log(h, PRISM_LOG_ERROR, "model.moesyn: config 'model.expert_store' is not set");
        moe_unload_int(m);
        return -1;
    }
    long long budget = h->cfg_int(h, "model.expert_budget", 0);
    m->ec = prism_expert_cache_new(h, store, (size_t)budget);

    if (!m->ec || prism_expert_cache_count(m->ec) != (long long)ne * nl) {
        h->log(h, PRISM_LOG_ERROR, "model.moesyn: expert store mismatch");
        moe_unload_int(m);
        return -1;
    }
    return moe_finish(m);
}

static const prism_model_meta *moe_meta(void *st) { return &((MoE *)st)->meta; }
static void moe_reset(void *st) {
    MoE *m = st;
    if (m->kcache) memset(m->kcache, 0, (size_t)m->n_layers * m->seq_len * m->kv_dim * 4);
    if (m->vcache) memset(m->vcache, 0, (size_t)m->n_layers * m->seq_len * m->kv_dim * 4);
}

static void top2(const float *s, int n, int *e1, int *e2, float *p1, float *p2) {
    int b1 = 0, b2 = -1;
    for (int i = 1; i < n; i++) {
        if (s[i] > s[b1]) { b2 = b1; b1 = i; }
        else if (b2 < 0 || s[i] > s[b2]) b2 = i;
    }
    float mx = s[b1];
    float w1 = expf(s[b1] - mx), w2 = expf(s[b2] - mx);
    float z = w1 + w2;
    *e1 = b1; *e2 = b2; *p1 = w1 / z; *p2 = w2 / z;
}

static void expert_ffn(MoE *m, const float *rec, const float *xb, float *out) {
    prism_kernels *k = m->kern;
    int dim = m->dim, hid = m->hidden;
    k->dotv_f32(m->hb, rec, xb, dim, hid);
    k->dotv_f32(m->hb2, rec + (size_t)hid * dim, xb, dim, hid);
    k->silu_mul(m->hb, m->hb, m->hb2, hid);
    k->dotv_f32(out, rec + 2LL * hid * dim, m->hb, hid, dim);
}

static const float *moe_forward(void *st, int token, int pos) {
    MoE *m = st;
    prism_host *h = m->host;
    prism_kernels *k = m->kern;
    if (!m->loaded) { h->log(h, PRISM_LOG_ERROR, "model.moesyn: not loaded"); return NULL; }
    if (token < 0 || token >= m->vocab || pos < 0 || pos >= m->seq_len) {
        h->log(h, PRISM_LOG_ERROR, "model.moesyn: token %d pos %d out of range", token, pos);
        return NULL;
    }
    int dim = m->dim, head = m->head_size, kv_dim = m->kv_dim;
    k->copy(m->x, m->tok_emb + (size_t)token * dim, dim);

    for (int l = 0; l < m->n_layers; l++) {
        k->rmsnorm(m->xb, m->x, m->rms_att + (size_t)l * dim, dim, 1e-5f);
        k->dotv_f32(m->q, m->wq + (size_t)l * dim * dim, m->xb, dim, dim);
        k->dotv_f32(m->k, m->wk + (size_t)l * dim * kv_dim, m->xb, dim, kv_dim);
        k->dotv_f32(m->v, m->wv + (size_t)l * dim * kv_dim, m->xb, dim, kv_dim);
        k->rope(m->q, m->n_heads, head, pos, 10000.0f);
        k->rope(m->k, m->n_kv, head, pos, 10000.0f);
        float *kc = m->kcache + ((size_t)l * m->seq_len + pos) * kv_dim;
        float *vc = m->vcache + ((size_t)l * m->seq_len + pos) * kv_dim;
        memcpy(kc, m->k, (size_t)kv_dim * 4);
        memcpy(vc, m->v, (size_t)kv_dim * 4);
        int offset = pos + 1;
        for (int hh = 0; hh < m->n_heads; hh++) {
            float *q_h = m->q + (size_t)hh * head;
            float *att = m->att + (size_t)hh * m->seq_len;
            const float *kh = m->kcache + (size_t)l * m->seq_len * kv_dim + (size_t)(hh / m->kv_mul) * head;
            for (int t = 0; t < offset; t++)
                att[t] = k->dot_f32(q_h, kh + (size_t)t * kv_dim, head) / sqrtf((float)head);
            k->softmax(att, offset);
            float *xb_h = m->xb + (size_t)hh * head;
            memset(xb_h, 0, (size_t)head * 4);
            const float *vh = m->vcache + (size_t)l * m->seq_len * kv_dim + (size_t)(hh / m->kv_mul) * head;
            for (int t = 0; t < offset; t++)
                for (int i = 0; i < head; i++)
                    xb_h[i] += att[t] * vh[(size_t)t * kv_dim + i];
        }
        k->dotv_f32(m->xb2, m->wo + (size_t)l * dim * dim, m->xb, dim, dim);
        k->add(m->x, m->xb2, dim);

        k->rmsnorm(m->xb, m->x, m->rms_ffn + (size_t)l * dim, dim, 1e-5f);
        k->dotv_f32(m->er, m->router + (size_t)l * dim * m->n_experts, m->xb, dim, m->n_experts);
        int e1, e2;
        float p1, p2;
        top2(m->er, m->n_experts, &e1, &e2, &p1, &p2);

        prism_expert_cache_prefetch(m->ec, l * m->n_experts + e2);

        const float *r1 = prism_expert_cache_fetch(m->ec, l * m->n_experts + e1, NULL);
        if (!r1) return NULL;
        expert_ffn(m, r1, m->xb, m->t1);
        prism_expert_cache_release(m->ec, l * m->n_experts + e1);

        const float *r2 = prism_expert_cache_fetch(m->ec, l * m->n_experts + e2, NULL);
        if (!r2) return NULL;
        expert_ffn(m, r2, m->xb, m->t2);
        prism_expert_cache_release(m->ec, l * m->n_experts + e2);

        for (int i = 0; i < dim; i++) m->xb2[i] = p1 * m->t1[i] + p2 * m->t2[i];
        k->add(m->x, m->xb2, dim);
    }
    k->rmsnorm(m->x, m->x, m->rms_final, dim, 1e-5f);
    k->dotv_f32(m->logits, m->wcls, m->x, dim, m->vocab);
    return m->logits;
}

static const prism_model_iface IFACE = {
    .abi = PRISM_ABI,
    .meta = moe_meta,
    .forward = moe_forward,
    .reset = moe_reset,
    .unload = NULL,
};

static int moe_init(prism_plugin *self, prism_host *host) {
    (void)self;
    memset(&M, 0, sizeof M);
    M.host = host;
    return host->provide(host, "model.moesyn", &IFACE, &M);
}

static int moe_start(prism_plugin *self) {
    (void)self;
    prism_host *h = M.host;
    prism_service *ks = h->require(h, h->cfg(h, "kernels.active", "kernel.ref"));
    if (!ks) return -1;
    M.kern = (prism_kernels *)ks->iface;
    int active = prism_is_active(h, "model.active", "model.moesyn", "model.llama2c");
    const char *path = h->cfg(h, "model.path", NULL);
    if (!path) {
        if (!active) return 0;
        h->log(h, PRISM_LOG_ERROR, "model.moesyn: config 'model.path' is not set (trunk file)");
        return -1;
    }

    int magic_ok = 1;
    FILE *mf = fopen(path, "rb");
    if (mf) {
        uint32_t mg = 0;
        if (fread(&mg, 4, 1, mf) == 1) magic_ok = (mg == MOESYN_MAGIC);
        fclose(mf);
    }
    if (!magic_ok) {
        if (!active) {
            h->log(h, PRISM_LOG_INFO, "model.moesyn: %s is not a moesyn trunk — declining (model.active=%s)",
                   path, h->cfg(h, "model.active", "model.llama2c"));
            return 0;
        }
        h->log(h, PRISM_LOG_ERROR, "model.moesyn: %s: bad magic/header", path);
        return -1;
    }
    return moe_load(&M, path);
}

static void moe_stop(prism_plugin *self) {
    (void)self;
    if (M.loaded) {
        const prism_expert_stats *st = prism_expert_cache_stats(M.ec);
        if (st)
            M.host->log(M.host, PRISM_LOG_INFO,
                        "model.moesyn: expert stats: %lld hit(s), %lld miss(es), %lld evict(s), peak %zu bytes",
                        st->hits, st->misses, st->evictions, st->peak_bytes);
        moe_unload_int(&M);
    }
}

const prism_plugin *prism_plugin__model_moesyn(void) {
    static prism_plugin p = {
        .abi = PRISM_ABI, .name = "model.moesyn", .version = "0.1.0",
        .layer = PRISM_LAYER_MODEL, .priority = 110,
        .init = moe_init, .start = moe_start, .stop = moe_stop,
    };
    return &p;
}
