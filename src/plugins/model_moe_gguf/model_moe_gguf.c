#define _GNU_SOURCE
#include "prism/prism.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    prism_host *host;
    prism_kernels *kern;
    prism_gguf *g;
    prism_expert_cache *ec;

    int dim, hidden, n_layers, n_heads, n_kv, n_experts, top_k, seq_len, vocab;
    int kv_dim, kv_mul, head_size;
    int shared_classifier;

    float *tok_emb, *rms_final, *wcls;
    float *rms_att, *rms_ffn;

    struct {
        const float *wq, *wk, *wv, *wo;
        const float *attn_norm, *ffn_norm;
        const float *gate_inp;
        const float **expert_gate;
        const float **expert_down;
        const float **expert_up;
    } *layer_weights;

    float *x, *xb, *xb2, *hb, *hb2, *q, *k, *v, *att, *logits;
    float *kb, *vb;
    int kv_q8;

    float *kcache, *vcache;
    size_t kcache_bytes;

    size_t expert_budget;
    int expert_cache_enabled;

    int loaded;
} MoeModel;

#define Q8_BYTES(dim) ((size_t)(dim / 32) * 34)

static const prism_model_meta META = {
    .arch = "moe",
    .shared_classifier = 1,
};

static const prism_model_meta *moe_meta(void *st) {
    (void)st;
    return &META;
}

static int load_expert(MoeModel *m, int layer, int expert,
                        float **gate_out, float **down_out, float **up_out) {

    char name[64];
    int d = m->dim, h = m->hidden;
    size_t gate_bytes = (size_t)d * h * 4;
    size_t down_bytes = (size_t)h * d * 4;
    size_t up_bytes = (size_t)d * h * 4;
    size_t total = gate_bytes + down_bytes + up_bytes;

    float *buf = malloc(total);
    if (!buf) return -1;

    const void *pp;
    int dt;
    long long n0, n1;

    snprintf(name, sizeof name, "blk.%d.ffn_gate.%d.weight", layer, expert);
    if (prism_gguf_tensor(m->g, name, &pp, &dt, &n0, &n1) != 0 || dt != 8) {
        free(buf);
        return -1;
    }

    const uint8_t *qp = pp;
    float *fp = buf;
    for (int i = 0; i < d * h; i += 32) {
        float scale = prism_f16_to_f32(qp[0] | ((uint16_t)qp[1] << 8));
        const int8_t *q = (const int8_t *)(qp + 2);
        for (int j = 0; j < 32; j++) fp[i + j] = scale * (float)q[j];
        qp += 34;
    }

    snprintf(name, sizeof name, "blk.%d.ffn_down.%d.weight", layer, expert);
    if (prism_gguf_tensor(m->g, name, &pp, &dt, &n0, &n1) != 0 || dt != 8) {
        free(buf);
        return -1;
    }
    qp = pp;
    fp = buf + (size_t)d * h;
    for (int i = 0; i < h * d; i += 32) {
        float scale = prism_f16_to_f32(qp[0] | ((uint16_t)qp[1] << 8));
        const int8_t *q = (const int8_t *)(qp + 2);
        for (int j = 0; j < 32; j++) fp[i + j] = scale * (float)q[j];
        qp += 34;
    }

    snprintf(name, sizeof name, "blk.%d.ffn_up.%d.weight", layer, expert);
    if (prism_gguf_tensor(m->g, name, &pp, &dt, &n0, &n1) != 0 || dt != 8) {
        free(buf);
        return -1;
    }
    qp = pp;
    fp = buf + (size_t)(d + h) * d;
    for (int i = 0; i < d * h; i += 32) {
        float scale = prism_f16_to_f32(qp[0] | ((uint16_t)qp[1] << 8));
        const int8_t *q = (const int8_t *)(qp + 2);
        for (int j = 0; j < 32; j++) fp[i + j] = scale * (float)q[j];
        qp += 34;
    }

    *gate_out = buf;
    *down_out = buf + (size_t)d * h;
    *up_out = buf + (size_t)(d + h) * d;
    return 0;
}

static void dequant_q8_row(float *dst, const uint8_t *src, int n) {
    for (int i = 0; i < n; i += 32) {
        float scale = prism_f16_to_f32(src[0] | ((uint16_t)src[1] << 8));
        const int8_t *q = (const int8_t *)(src + 2);
        for (int j = 0; j < 32; j++) dst[i + j] = scale * (float)q[j];
        src += 34;
    }
}

static void moe_expert_ffn(MoeModel *m, const float *x, const float *gate_w,
                            const float *down_w, const float *up_w,
                            float *output) {

    int d = m->dim, hidden = m->hidden;
    float *tmp = m->xb;
    float *tmp2 = m->xb2;

    m->kern->dotv_f32(tmp, gate_w, x, d, hidden);

    m->kern->dotv_f32(tmp2, up_w, x, d, hidden);

    m->kern->silu_mul(tmp, tmp, tmp2, hidden);

    m->kern->dotv_f32(output, down_w, tmp, hidden, d);
}

static const float *moe_forward(void *st, int token, int pos) {
    MoeModel *m = st;
    prism_kernels *k = m->kern;
    int d = m->dim, nkv = m->n_kv, head = m->head_size;
    int kv_dim = m->kv_dim;
    float *x = m->x;

    k->copy(x, m->tok_emb + (size_t)token * d, d);

    for (int l = 0; l < m->n_layers; l++) {

        k->rmsnorm(m->xb, x, m->layer_weights[l].attn_norm, d, 1e-5f);

        const float *wq = m->layer_weights[l].wq;
        const float *wk = m->layer_weights[l].wk;
        const float *wv = m->layer_weights[l].wv;
        k->dotv_f32(m->q, wq, m->xb, d, d);
        k->dotv_f32(m->k, wk, m->xb, d, kv_dim);
        k->dotv_f32(m->v, wv, m->xb, d, kv_dim);

        k->rope(m->q, m->n_heads, head, pos, 10000.0f);
        k->rope(m->k, nkv, head, pos, 10000.0f);

        if (m->kv_q8) {
            size_t rb = Q8_BYTES(kv_dim);
            k->quantize_q8_0((char *)m->kcache + ((size_t)l * m->seq_len + pos) * rb, m->k, kv_dim, 1);
            k->quantize_q8_0((char *)m->vcache + ((size_t)l * m->seq_len + pos) * rb, m->v, kv_dim, 1);
        } else {
            float *kc = m->kcache + ((size_t)l * m->seq_len + pos) * kv_dim;
            float *vc = m->vcache + ((size_t)l * m->seq_len + pos) * kv_dim;
            k->copy(kc, m->k, (size_t)kv_dim * 4);
            k->copy(vc, m->v, (size_t)kv_dim * 4);
        }

        int offset = pos + 1;
        for (int t = 0; t < offset; t++) {
            const float *kt;
            if (m->kv_q8) {
                dequant_q8_row(m->kb, (const uint8_t *)m->kcache + ((size_t)l * m->seq_len + t) * Q8_BYTES(kv_dim), kv_dim);
                kt = m->kb;
            } else {
                kt = m->kcache + ((size_t)l * m->seq_len + t) * kv_dim;
            }
            for (int hh = 0; hh < m->n_heads; hh++)
                m->att[(size_t)hh * m->seq_len + t] =
                    k->dot_f32(m->q + (size_t)hh * head, kt + (size_t)(hh / m->kv_mul) * head, head) / sqrtf((float)head);
        }
        for (int hh = 0; hh < m->n_heads; hh++)
            k->softmax(m->att + (size_t)hh * m->seq_len, offset);

        memset(m->xb, 0, (size_t)d * 4);
        for (int t = 0; t < offset; t++) {
            const float *vt;
            if (m->kv_q8) {
                dequant_q8_row(m->vb, (const uint8_t *)m->vcache + ((size_t)l * m->seq_len + t) * Q8_BYTES(kv_dim), kv_dim);
                vt = m->vb;
            } else {
                vt = m->vcache + ((size_t)l * m->seq_len + t) * kv_dim;
            }
            for (int hh = 0; hh < m->n_heads; hh++) {
                float a = m->att[(size_t)hh * m->seq_len + t];
                float *xb_h = m->xb + (size_t)hh * head;
                const float *v_h = vt + (size_t)(hh / m->kv_mul) * head;
                for (int i = 0; i < head; i++) xb_h[i] += a * v_h[i];
            }
        }

        const float *wo = m->layer_weights[l].wo;
        k->dotv_f32(m->xb2, wo, m->xb, d, d);
        k->add(x, m->xb2, d);

        k->rmsnorm(m->xb, x, m->layer_weights[l].ffn_norm, d, 1e-5f);

        const float *gate_inp = m->layer_weights[l].gate_inp;
        float router_logits[8];
        k->dotv_f32(router_logits, gate_inp, m->xb, d, m->n_experts);
        k->softmax(router_logits, m->n_experts);

        int top_k = m->top_k < m->n_experts ? m->top_k : m->n_experts;
        int selected[8];
        for (int i = 0; i < top_k; i++) {
            int best = -1;
            float best_val = -1e9f;
            for (int e = 0; e < m->n_experts; e++) {
                int already = 0;
                for (int j = 0; j < i; j++) if (selected[j] == e) { already = 1; break; }
                if (!already && router_logits[e] > best_val) {
                    best_val = router_logits[e];
                    best = e;
                }
            }
            selected[i] = best;
        }

        memset(m->xb2, 0, (size_t)d * 4);
        float expert_out[2048];

        for (int i = 0; i < top_k; i++) {
            int e = selected[i];
            float weight = router_logits[e];

            const float *gate_w = m->layer_weights[l].expert_gate[e];
            const float *down_w = m->layer_weights[l].expert_down[e];
            const float *up_w = m->layer_weights[l].expert_up[e];

            if (!gate_w) {

                float *g, *d, *u;
                if (load_expert(m, l, e, &g, &d, &u) != 0) {
                    continue;
                }
                m->layer_weights[l].expert_gate[e] = g;
                m->layer_weights[l].expert_down[e] = d;
                m->layer_weights[l].expert_up[e] = u;
                gate_w = g;
                down_w = d;
                up_w = u;
            }

            moe_expert_ffn(m, m->xb, gate_w, down_w, up_w, expert_out);

            for (int j = 0; j < d; j++) m->xb2[j] += weight * expert_out[j];
        }

        k->add(x, m->xb2, d);

    }

    k->rmsnorm(x, x, m->rms_final, d, 1e-5f);

    const float *w = m->shared_classifier ? m->tok_emb : m->wcls;
    if (m->kern->dotv_f32) {

        m->kern->dotv_f32(m->logits, w, x, d, m->vocab);
    } else {

        #pragma omp parallel for schedule(static)
        for (int j = 0; j < m->vocab; j++) {
            const float *row = w + (size_t)j * d;
            float sum = 0.0f;
            for (int i = 0; i < d; i++) sum += row[i] * x[i];
            m->logits[j] = sum;
        }
    }

    return m->logits;
}

static float *load_q8_tensor(prism_gguf *g, const char *name, int ne0, int nrows) {
    const void *p;
    int dt;
    long long n0, n1;
    if (prism_gguf_tensor(g, name, &p, &dt, &n0, &n1) != 0 || dt != 8) return NULL;

    if (n0 > 0 && n1 > 0) {
        ne0 = (int)n0;
        nrows = (int)n1;
    }

    size_t blocks_per_row = (size_t)(ne0 / 32);
    size_t nelem = (size_t)ne0 * nrows;
    float *buf = malloc(nelem * sizeof(float));
    if (!buf) return NULL;
    const uint8_t *qp = p;
    float *fp = buf;

    for (size_t row = 0; row < (size_t)nrows; row++) {
        for (size_t block = 0; block < blocks_per_row; block++) {
            float scale = prism_f16_to_f32(qp[0] | ((uint16_t)qp[1] << 8));
            const int8_t *q = (const int8_t *)(qp + 2);
            for (int j = 0; j < 32; j++) {
                fp[row * ne0 + block * 32 + j] = scale * (float)q[j];
            }
            qp += 34;
        }
    }
    return buf;
}

static float *load_f32_tensor(prism_gguf *g, const char *name, int nelem) {
    const void *p;
    int dt;
    long long n0, n1;
    if (prism_gguf_tensor(g, name, &p, &dt, &n0, &n1) != 0 || dt != 0) return NULL;
    size_t bytes = (size_t)nelem * 4;
    float *buf = malloc(bytes);
    if (!buf) return NULL;
    memcpy(buf, p, bytes);
    return buf;
}

static void moe_reset(void *st) {
    MoeModel *m = st;
    if (m->kcache) memset(m->kcache, 0, m->kcache_bytes);
    if (m->vcache) memset(m->vcache, 0, m->kcache_bytes);
}

static void moe_unload(void *st) {
    MoeModel *m = st;
    if (!m) return;
    if (m->g) prism_gguf_close(m->g);
    if (m->ec) prism_expert_cache_free(m->ec);
    for (int l = 0; m->layer_weights && l < m->n_layers; l++) {
        typeof(*m->layer_weights) *w = &m->layer_weights[l];
        free((void *)w->wq); free((void *)w->wk);
        free((void *)w->wv); free((void *)w->wo);
        free((void *)w->attn_norm); free((void *)w->ffn_norm);
        free((void *)w->gate_inp);
        /* Each expert's three projections share a single allocation. */
        for (int e = 0; w->expert_gate && e < m->n_experts; e++)
            free((void *)w->expert_gate[e]);
        free(w->expert_gate); free(w->expert_down); free(w->expert_up);
    }
    free(m->tok_emb); free(m->rms_final); free(m->wcls);
    free(m->x); free(m->xb); free(m->xb2); free(m->hb); free(m->hb2);
    free(m->q); free(m->k); free(m->v); free(m->att); free(m->logits);
    free(m->kb); free(m->vb);
    free(m->layer_weights);
    free(m->kcache);
    free(m->vcache);
    *m = (MoeModel){.host = m->host};
}

static void moe_stop(prism_plugin *self) {
    MoeModel *m = self->state;
    moe_unload(m);
    free(m);
}

static const prism_model_iface IFACE = {
    .abi = PRISM_ABI,
    .meta = moe_meta,
    .forward = moe_forward,
    .reset = moe_reset,
    .unload = moe_unload,
};

static int moe_init(prism_plugin *self, prism_host *host) {
    MoeModel *m = calloc(1, sizeof(*m));
    if (!m) return -1;
    m->host = host;
    self->state = m;
    return host->provide(host, "model.moe.gguf", &IFACE, m);
}

static int moe_start(prism_plugin *self) {
    MoeModel *m = self->state;
    prism_host *h = m->host;
    if (!prism_is_active(h, "model.active", "model.moe.gguf", "model.llama2c")) return 0;

    prism_service *ks = h->require(h, h->cfg(h, "kernels.active", "kernel.ref"));
    if (!ks) return -1;
    m->kern = (prism_kernels *)ks->iface;

    const char *path = h->cfg(h, "model.path", NULL);
    if (!path) {
        h->log(h, PRISM_LOG_ERROR, "model.moe.gguf: config 'model.path' is not set");
        return -1;
    }

    if (prism_gguf_open(h, path, &m->g) != 0) return -1;

    const char *arch = prism_gguf_str(m->g, "general.architecture", "");
    if (strcmp(arch, "llama") != 0) {
        h->log(h, PRISM_LOG_ERROR, "model.moe.gguf: unsupported architecture '%s'", arch);
        return -1;
    }

    m->dim = (int)prism_gguf_i64(m->g, "llama.embedding_length", 0);
    m->hidden = (int)prism_gguf_i64(m->g, "llama.feed_forward_length", 0);
    m->n_layers = (int)prism_gguf_i64(m->g, "llama.block_count", 0);
    m->n_heads = (int)prism_gguf_i64(m->g, "llama.attention.head_count", 0);
    m->n_kv = (int)prism_gguf_i64(m->g, "llama.attention.head_count_kv", m->n_heads);
    m->vocab = (int)prism_gguf_i64(m->g, "llama.vocab_size", 0);
    m->seq_len = (int)prism_gguf_i64(m->g, "llama.context_length", 2048);
    if (m->dim <= 0 || m->hidden <= 0 || m->n_layers <= 0 ||
        m->n_heads <= 0 || m->n_kv <= 0 || m->dim % m->n_heads ||
        m->n_heads % m->n_kv || m->seq_len <= 0 || m->vocab <= 0) {
        h->log(h, PRISM_LOG_ERROR, "model.moe.gguf: invalid llama dimensions or head counts");
        return -1;
    }
    m->head_size = m->dim / m->n_heads;
    m->kv_dim = m->n_kv * m->head_size;
    m->kv_mul = m->n_heads / m->n_kv;
    m->n_experts = 8;
    m->top_k = 2;

    char name[64];
    snprintf(name, sizeof name, "blk.0.ffn_gate.%d.weight", m->n_experts);
    const void *pp;
    int dt;
    long long n0, n1;
    while (m->n_experts > 1 && prism_gguf_tensor(m->g, name, &pp, &dt, &n0, &n1) != 0) {
        m->n_experts--;
        snprintf(name, sizeof name, "blk.0.ffn_gate.%d.weight", m->n_experts);
    }

    if (m->n_experts <= 1) {
        h->log(h, PRISM_LOG_ERROR, "model.moe.gguf: %s has no MoE expert tensors (dense model?)", path);
        return -1;
    }

    h->log(h, PRISM_LOG_INFO, "model.moe.gguf: %d layers, %d experts, dim=%d hidden=%d",
           m->n_layers, m->n_experts, m->dim, m->hidden);

    m->x = malloc((size_t)m->dim * 4);
    m->xb = malloc((size_t)m->dim * 4);
    m->xb2 = malloc((size_t)m->dim * 4);
    m->hb = malloc((size_t)m->hidden * 4);
    m->hb2 = malloc((size_t)m->hidden * 4);
    m->q = malloc((size_t)m->dim * 4);
    m->k = malloc((size_t)m->kv_dim * 4);
    m->v = malloc((size_t)m->kv_dim * 4);
    m->att = malloc((size_t)m->n_heads * m->seq_len * 4);
    m->logits = malloc((size_t)m->vocab * 4);
    m->kb = malloc((size_t)m->kv_dim * 4);
    m->vb = malloc((size_t)m->kv_dim * 4);

    m->kv_q8 = (int)h->cfg_int(h, "model.kv_q8", 0);
    if (m->kv_q8 && Q8_BYTES(m->kv_dim) == 0) m->kv_q8 = 0;
    if (m->kv_q8) {
        m->kcache_bytes = (size_t)m->n_layers * m->seq_len * Q8_BYTES(m->kv_dim);
    } else {
        m->kcache_bytes = (size_t)m->n_layers * m->seq_len * m->kv_dim * 4;
    }
    m->kcache = malloc(m->kcache_bytes);
    m->vcache = malloc(m->kcache_bytes);

    m->layer_weights = calloc((size_t)m->n_layers, sizeof(*m->layer_weights));
    if (!m->layer_weights) return -1;
    for (int l = 0; l < m->n_layers; l++) {
        m->layer_weights[l].expert_gate = calloc((size_t)m->n_experts, sizeof(float*));
        m->layer_weights[l].expert_down = calloc((size_t)m->n_experts, sizeof(float*));
        m->layer_weights[l].expert_up = calloc((size_t)m->n_experts, sizeof(float*));
        if (!m->layer_weights[l].expert_gate || !m->layer_weights[l].expert_down ||
            !m->layer_weights[l].expert_up) return -1;
    }

    for (int l = 0; l < m->n_layers; l++) {
        char wname[128];

        m->layer_weights[l].wq = load_q8_tensor(m->g, (snprintf(wname, sizeof wname, "blk.%d.attn_q.weight", l), wname), m->dim, m->dim);
        m->layer_weights[l].wk = load_q8_tensor(m->g, (snprintf(wname, sizeof wname, "blk.%d.attn_k.weight", l), wname), m->kv_dim, m->dim);
        m->layer_weights[l].wv = load_q8_tensor(m->g, (snprintf(wname, sizeof wname, "blk.%d.attn_v.weight", l), wname), m->kv_dim, m->dim);
        m->layer_weights[l].wo = load_q8_tensor(m->g, (snprintf(wname, sizeof wname, "blk.%d.attn_output.weight", l), wname), m->dim, m->dim);

        m->layer_weights[l].attn_norm = load_f32_tensor(m->g, (snprintf(wname, sizeof wname, "blk.%d.attn_norm.weight", l), wname), m->dim);
        m->layer_weights[l].ffn_norm = load_f32_tensor(m->g, (snprintf(wname, sizeof wname, "blk.%d.ffn_norm.weight", l), wname), m->dim);

        float *gate_raw = load_q8_tensor(m->g, (snprintf(wname, sizeof wname, "blk.%d.ffn_gate_inp.weight", l), wname), m->dim, m->n_experts);
        if (gate_raw) {
            float *gate_t = malloc((size_t)m->dim * m->n_experts * sizeof(float));
            for (int i = 0; i < m->dim; i++) {
                for (int j = 0; j < m->n_experts; j++) {
                    gate_t[j * m->dim + i] = gate_raw[i * m->n_experts + j];
                }
            }
            free(gate_raw);
            m->layer_weights[l].gate_inp = gate_t;
        }

    }

    float *tok_emb_raw = load_q8_tensor(m->g, "token_embd.weight", m->dim, m->vocab);
    if (tok_emb_raw) {

        m->tok_emb = malloc((size_t)m->vocab * m->dim * sizeof(float));
        for (int i = 0; i < m->dim; i++) {
            for (int j = 0; j < m->vocab; j++) {
                m->tok_emb[j * m->dim + i] = tok_emb_raw[i * m->vocab + j];
            }
        }
        free(tok_emb_raw);
    }

    m->rms_final = load_f32_tensor(m->g, "output_norm.weight", m->dim);

    float *wcls_raw = load_q8_tensor(m->g, "output.weight", m->dim, m->vocab);
    if (wcls_raw) {

        m->wcls = malloc((size_t)m->vocab * m->dim * sizeof(float));
        for (int i = 0; i < m->dim; i++) {
            for (int j = 0; j < m->vocab; j++) {
                m->wcls[j * m->dim + i] = wcls_raw[i * m->vocab + j];
            }
        }
        free(wcls_raw);
    }

    if (!m->tok_emb) {
        h->log(h, PRISM_LOG_ERROR, "model.moe.gguf: failed to load token_embd.weight");
        return -1;
    }
    if (!m->rms_final) {
        h->log(h, PRISM_LOG_ERROR, "model.moe.gguf: failed to load output_norm.weight");
        return -1;
    }
    if (!m->wcls) {
        h->log(h, PRISM_LOG_ERROR, "model.moe.gguf: failed to load output.weight");
        return -1;
    }

    if (!m->layer_weights[0].wq || !m->layer_weights[0].gate_inp) {
        h->log(h, PRISM_LOG_ERROR, "model.moe.gguf: failed to load layer 0 weights");
        return -1;
    }

    h->log(h, PRISM_LOG_INFO, "model.moe.gguf: loaded %d layers, %d experts", m->n_layers, m->n_experts);

    m->loaded = 1;
    return 0;
}

const prism_plugin *prism_plugin__model_moe_gguf(void) {
    static prism_plugin p = {
        .abi = PRISM_ABI, .name = "model.moe.gguf", .version = "0.1.0",
        .layer = PRISM_LAYER_MODEL, .priority = 95,
        .init = moe_init, .start = moe_start, .stop = moe_stop,
    };
    return &p;
}
