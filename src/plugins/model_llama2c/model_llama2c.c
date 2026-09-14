#define _GNU_SOURCE
#include "prism/prism.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

int matvec_batch_blocked(const prism_kernels *k, int dt, const void *W,
                         const float *X, float *out,
                         int n, int d, int n_tok, int row_block);

void attention_scores_batched(const prism_kernels *k, const float *Q, const float *K,
                              float *scores, int scores_stride, int kv_dim,
                              const int *upto, int n_q, int head_size,
                              int n_heads, int n_kv);

enum { PREFILL_BATCH_MAX = 64 };

enum { PDT_TOK = 0, PDT_WQ, PDT_WK, PDT_WV, PDT_WO, PDT_W1, PDT_W2, PDT_W3, PDT_WCLS, PDT_COUNT };

typedef struct {
    const float *tok_emb, *rms_att, *wq, *wk, *wv, *wo;
    const float *rms_ffn, *w1, *w2, *w3, *rms_final, *wcls;
    uint8_t dt[PDT_COUNT];

    const float **wq_arr, **wk_arr, **wv_arr, **wo_arr;
    const float **w1_arr, **w2_arr, **w3_arr;
} Weights;

typedef struct {
    prism_host *host;
    prism_kernels *kern;
    prism_model_meta meta;
    Weights w;
    float *x, *xb, *xb2, *hb, *hb2, *q, *k, *v, *att, *logits;
    float *kcache, *vcache;
    size_t kcache_bytes;
    float *kb, *vb;
    int kv_q8;
    int kv_filled;

    float *bx, *bxn, *bqn, *bo, *bq, *bkk, *bvv, *bh1, *bh3, *bsc;
    int batch_cap;
    float *norm_buf;
    float *wcls_conv;

    prism_gguf *gguf;
    prism_gguf_weights weights;
    void *map;
    size_t map_size;
    int dim, hidden, n_layers, n_heads, n_kv, seq_len, head_size, kv_dim, kv_mul, vocab;
    int loaded;
} Model;

static Model M;

static void model_reset(void *st);

static void model_unload(void *st) {
    Model *m = st;

    free(m->x); free(m->xb); free(m->xb2); free(m->hb); free(m->hb2);
    free(m->q); free(m->k); free(m->v); free(m->att); free(m->logits);
    m->x = m->xb = m->xb2 = m->hb = m->hb2 = m->q = m->k = m->v = m->att = m->logits = NULL;
    free(m->kcache); free(m->vcache);
    m->kcache = m->vcache = NULL;
    free(m->kb); free(m->vb);
    m->kb = m->vb = NULL;
    free(m->bx); free(m->bxn); free(m->bqn); free(m->bo);
    free(m->bq); free(m->bkk); free(m->bvv); free(m->bh1); free(m->bh3); free(m->bsc);
    m->bx = m->bxn = m->bqn = m->bo = m->bq = NULL;
    m->bkk = m->bvv = m->bh1 = m->bh3 = m->bsc = NULL;
    m->batch_cap = 0;
    free(m->norm_buf);
    m->norm_buf = NULL;
    free(m->wcls_conv);
    m->wcls_conv = NULL;
    if (m->gguf) prism_gguf_close(m->gguf);
    if (m->map) munmap(m->map, m->map_size);
    m->gguf = NULL;
    memset(&m->w, 0, sizeof m->w);
    m->kcache_bytes = 0;
    m->map = NULL; m->map_size = 0; m->loaded = 0;
}

static void dequant_row_q8(float *dst, const uint8_t *src, int n) {
    for (int b = 0; b < n; b += 32) {
        float d = prism_f16_to_f32(src[0] | ((uint16_t)src[1] << 8));
        const int8_t *q = (const int8_t *)(src + 2);
        for (int i = 0; i < 32; i++) dst[b + i] = d * (float)q[i];
        src += 34;
    }
}

static void dequant_row_q4(float *dst, const uint8_t *src, int n) {
    for (int b = 0; b < n; b += 32) {
        float d = prism_f16_to_f32(src[0] | ((uint16_t)src[1] << 8));
        const uint8_t *q = src + 2;

        for (int i = 0; i < 16; i++) {
            dst[b + i] = d * (float)((q[i] & 0xF) - 8);
            dst[b + i + 16] = d * (float)((q[i] >> 4) - 8);
        }
        src += 18;
    }
}

static void dequant_row_q6_K(float *dst, const uint8_t *src, int n) {
    for (int blk = 0; blk + 256 <= n; blk += 256) {
        const uint8_t *b = src + (size_t)(blk / 256) * 210;
        float d = prism_f16_to_f32((uint16_t)(b[208] | (b[209] << 8)));
        const uint8_t *ql = b, *qh = b + 128;
        const int8_t *sc = (const int8_t *)(b + 192);
        for (int half = 0; half < 2; half++) {
            const uint8_t *qlh = ql + half * 64, *qhh = qh + half * 32;
            const int8_t *sch = sc + half * 8;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int8_t q1 = (int8_t)((qlh[l] & 0xF) | (((qhh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32;
                dst[blk + half * 128 + l]      = d * (float)sch[is + 0] * (float)q1;
                dst[blk + half * 128 + l + 32] = d * (float)sch[is + 2] * (float)q2;
                dst[blk + half * 128 + l + 64] = d * (float)sch[is + 4] * (float)q3;
                dst[blk + half * 128 + l + 96] = d * (float)sch[is + 6] * (float)q4;
            }
        }
    }
}

static void dequant_row_f16(float *dst, const uint16_t *src, int n) {
    for (int i = 0; i < n; i++) dst[i] = prism_f16_to_f32(src[i]);
}

static void model_dequant_row(float *dst, const void *src, int dt, int n) {
    if (dt == 1) dequant_row_q8(dst, src, n);
    else if (dt == 2) dequant_row_q4(dst, src, n);
    else if (dt == 3) dequant_row_f16(dst, src, n);
    else memcpy(dst, src, (size_t)n * 4);
}

static int model_finish(Model *m) {
    prism_host *h = m->host;
    int dim = m->dim, hidden = m->hidden;
    m->meta = (prism_model_meta){
        .arch = "llama", .vocab_size = m->vocab, .dim = dim, .hidden_dim = hidden,
        .n_layers = m->n_layers, .n_heads = m->n_heads, .n_kv_heads = m->n_kv,
        .seq_len = m->seq_len, .shared_classifier = m->w.wcls == m->w.tok_emb,
    };
    m->x = malloc(dim * 4); m->xb = malloc(dim * 4); m->xb2 = malloc(dim * 4);
    m->hb = malloc(hidden * 4); m->hb2 = malloc(hidden * 4);
    m->q = malloc(dim * 4); m->k = malloc(m->kv_dim * 4); m->v = malloc(m->kv_dim * 4);
    m->att = malloc((size_t)m->n_heads * m->seq_len * 4);
    m->logits = malloc((size_t)m->vocab * 4);

    m->kv_q8 = 0;
    if (h->cfg_int(h, "model.kv_q8", 0)) {
        if (prism_q8_row_bytes(m->kv_dim) > 0) m->kv_q8 = 1;
        else h->log(h, PRISM_LOG_WARN,
                    "model: model.kv_q8 requested but kv_dim %d is not a multiple of 32; using f32 KV",
                    m->kv_dim);
    }
    if (m->kv_q8) {
        size_t rb = prism_q8_row_bytes(m->kv_dim);
        m->kcache_bytes = (size_t)m->n_layers * m->seq_len * rb;
        m->kb = malloc(m->kv_dim * 4);
        m->vb = malloc(m->kv_dim * 4);
    } else {
        m->kcache_bytes = (size_t)m->n_layers * m->seq_len * m->kv_dim * 4;
    }
    m->kcache = malloc(m->kcache_bytes);
    m->vcache = malloc(m->kcache_bytes);
    if (!m->x || !m->xb || !m->xb2 || !m->hb || !m->hb2 || !m->q || !m->k || !m->v ||
        !m->att || !m->logits || !m->kcache || !m->vcache ||
        (m->kv_q8 && (!m->kb || !m->vb))) {
        h->log(h, PRISM_LOG_ERROR, "model: out of memory");
        model_unload(m);
        return -1;
    }
    m->loaded = 1;
    model_reset(m);
    h->log(h, PRISM_LOG_INFO,
           "model: llama arch dim=%d layers=%d heads=%d kv_heads=%d vocab=%d seq=%d%s "
           "(q8 tensors: %d/%d)",
           dim, m->n_layers, m->n_heads, m->n_kv, m->vocab, m->seq_len,
           m->meta.shared_classifier ? " shared_classifier" : "",
           m->w.dt[0] + m->w.dt[1] + m->w.dt[2] + m->w.dt[3] + m->w.dt[4] + m->w.dt[5] +
               m->w.dt[6] + m->w.dt[7] + m->w.dt[8],
           PDT_COUNT);
    return 0;
}

static int load_llama2c(Model *m, const char *path) {
    prism_host *h = m->host;
    prism_llama2c_info li;
    if (prism_llama2c_scan(h, path, &li) != 0) return -1;

    int fd = open(path, O_RDONLY);
    if (fd < 0) { h->log(h, PRISM_LOG_ERROR, "model: cannot open %s", path); return -1; }
    m->map = mmap(NULL, li.data_offset + (size_t)li.n_weight_floats * 4, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m->map == MAP_FAILED) { m->map = NULL; h->log(h, PRISM_LOG_ERROR, "model: mmap failed"); return -1; }
    m->map_size = li.data_offset + (size_t)li.n_weight_floats * 4;

    const float *ptr = (const float *)((const char *)m->map + li.data_offset);
    long long L = li.n_layers;
    int dim = li.dim, kv_dim = li.n_kv_heads * (dim / li.n_heads);
    Weights w;
    memset(&w, 0, sizeof w);
    w.tok_emb = ptr;   ptr += (long long)li.vocab_size * dim;
    w.rms_att = ptr;   ptr += L * dim;
    w.wq = ptr;        ptr += L * (long long)dim * dim;
    w.wk = ptr;        ptr += L * dim * kv_dim;
    w.wv = ptr;        ptr += L * dim * kv_dim;
    w.wo = ptr;        ptr += L * (long long)dim * dim;

    w.rms_ffn = ptr;   ptr += L * dim;
    w.w1 = ptr;        ptr += L * (long long)li.hidden_dim * dim;
    w.w2 = ptr;        ptr += L * dim * (long long)li.hidden_dim;
    w.w3 = ptr;        ptr += L * (long long)li.hidden_dim * dim;
    w.rms_final = ptr; ptr += dim;
    if (li.has_freq_cis) ptr += (long long)li.seq_len * (dim / li.n_heads);
    w.wcls = li.shared_classifier ? w.tok_emb : ptr;

    m->dim = dim; m->hidden = li.hidden_dim; m->n_layers = li.n_layers;
    m->n_heads = li.n_heads; m->n_kv = li.n_kv_heads; m->seq_len = li.seq_len;
    m->head_size = dim / li.n_heads; m->kv_dim = kv_dim;
    m->kv_mul = li.n_heads / li.n_kv_heads; m->vocab = li.vocab_size;
    m->w = w;
    h->log(h, PRISM_LOG_INFO, "model: %s: llama2.c v%d fp32 checkpoint", path, li.version);
    return model_finish(m);
}

static int load_pack(Model *m, const char *path) {
    prism_host *h = m->host;
    FILE *f = fopen(path, "rb");
    if (!f) { h->log(h, PRISM_LOG_ERROR, "model: cannot open %s", path); return -1; }
    int32_t hdr[10];
    if (fread(hdr, 4, 10, f) != 10) { h->log(h, PRISM_LOG_ERROR, "model: %s: truncated header", path); fclose(f); return -1; }
    int dim = hdr[3], hidden = hdr[4], nl = hdr[5], nh = hdr[6], nkv = hdr[7], vocab = hdr[8], seq = hdr[9];
    if (nh <= 0 || nkv <= 0 || nh % nkv != 0 || dim % nh != 0 || dim <= 0 || hidden <= 0 ||
        vocab <= 0 || seq <= 0) {
        h->log(h, PRISM_LOG_ERROR, "model: %s: invalid hyperparams", path);
        fclose(f);
        return -1;
    }
    prism_llama2c_info li = {
        .dim = dim, .hidden_dim = hidden, .n_layers = nl, .n_heads = nh,
        .n_kv_heads = nkv, .vocab_size = vocab, .seq_len = seq,
        .shared_classifier = hdr[2],
    };
    prism_pack_tensor t[PRISM_PACK_MAX_TENSORS];
    int nt;
    prism_pack_tensor_list(&li, t, &nt);
    int32_t dtypes[PRISM_PACK_MAX_TENSORS];
    size_t offs[PRISM_PACK_MAX_TENSORS];
    size_t off = 40;
    for (int i = 0; i < nt; i++) {

        if (fread(&dtypes[i], 4, 1, f) != 1 ||
            (dtypes[i] != 0 && dtypes[i] != 1)) {
            h->log(h, PRISM_LOG_ERROR, "model: %s: bad tensor section %d", path, i);
            fclose(f);
            return -1;
        }
        size_t bytes;
        if (dtypes[i] == 0) bytes = (size_t)t[i].nelem * 4;
        else {
            size_t rb = prism_q8_row_bytes(t[i].n);
            if (rb == 0) {
                h->log(h, PRISM_LOG_ERROR, "model: %s: tensor '%s' q8 but row length %%32 != 0", path, t[i].name);
                fclose(f);
                return -1;
            }
            bytes = rb * (size_t)t[i].d;
        }
        offs[i] = off + 4;
        off += 4 + bytes;
        if (fseek(f, (long)bytes, SEEK_CUR) != 0) {
            h->log(h, PRISM_LOG_ERROR, "model: %s: truncated at tensor %d", path, i);
            fclose(f);
            return -1;
        }
    }
    fseek(f, 0, SEEK_END);
    long long fsize = ftell(f);
    fclose(f);
    if ((long long)off > fsize) {
        h->log(h, PRISM_LOG_ERROR, "model: %s: truncated (%lld < %zu bytes)", path, fsize, off);
        return -1;
    }

    int fd = open(path, O_RDONLY);
    if (fd < 0) { h->log(h, PRISM_LOG_ERROR, "model: cannot open %s", path); return -1; }
    m->map = mmap(NULL, (size_t)off, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m->map == MAP_FAILED) { m->map = NULL; h->log(h, PRISM_LOG_ERROR, "model: mmap failed"); return -1; }
    m->map_size = (size_t)off;

    Weights w;
    memset(&w, 0, sizeof w);
    const char *base = m->map;
    for (int i = 0; i < nt; i++) {
        const void *p = base + offs[i];
        int qi = dtypes[i];
        if (!strcmp(t[i].name, "tok_emb")) { w.tok_emb = p; w.dt[PDT_TOK] = qi; }
        else if (!strcmp(t[i].name, "rms_att")) w.rms_att = p;
        else if (!strcmp(t[i].name, "wq")) { w.wq = p; w.dt[PDT_WQ] = qi; }
        else if (!strcmp(t[i].name, "wk")) { w.wk = p; w.dt[PDT_WK] = qi; }
        else if (!strcmp(t[i].name, "wv")) { w.wv = p; w.dt[PDT_WV] = qi; }
        else if (!strcmp(t[i].name, "wo")) { w.wo = p; w.dt[PDT_WO] = qi; }
        else if (!strcmp(t[i].name, "rms_ffn")) w.rms_ffn = p;
        else if (!strcmp(t[i].name, "w1")) { w.w1 = p; w.dt[PDT_W1] = qi; }
        else if (!strcmp(t[i].name, "w2")) { w.w2 = p; w.dt[PDT_W2] = qi; }
        else if (!strcmp(t[i].name, "w3")) { w.w3 = p; w.dt[PDT_W3] = qi; }
        else if (!strcmp(t[i].name, "rms_final")) w.rms_final = p;
        else if (!strcmp(t[i].name, "wcls")) { w.wcls = p; w.dt[PDT_WCLS] = qi; }
    }
    if (li.shared_classifier) { w.wcls = w.tok_emb; w.dt[PDT_WCLS] = w.dt[PDT_TOK]; }

    m->dim = dim; m->hidden = hidden; m->n_layers = nl; m->n_heads = nh; m->n_kv = nkv;
    m->seq_len = seq; m->head_size = dim / nh; m->kv_dim = nkv * (dim / nh);
    m->kv_mul = nh / nkv; m->vocab = vocab;
    m->w = w;
    h->log(h, PRISM_LOG_INFO, "model: %s: prism-pack v1 checkpoint", path);
    return model_finish(m);
}

static int dt_from_gguf(int t) {
    switch (t) {
    case PRISM_GGUF_T_F32: return 0;
    case PRISM_GGUF_T_Q8_0: return 1;
    case PRISM_GGUF_T_Q4_0: return 2;
    case PRISM_GGUF_T_F16: return 3;
    default: return -1;
    }
}

static int gg(const Model *m, prism_gguf *g, const char *name, const float **dst, int *dt,
              long long want_ne0, long long want_ne1, int allow_f16) {
    prism_host *h = m->host;
    const void *p;
    int ty;
    long long n0, n1;
    int rc = prism_gguf_tensor(g, name, &p, &ty, &n0, &n1);
    if (rc == -1) { h->log(h, PRISM_LOG_ERROR, "model: gguf missing tensor '%s'", name); return -1; }
    if (rc == -2 || dt_from_gguf(ty) < 0 || (ty == PRISM_GGUF_T_F16 && !allow_f16)) {
        h->log(h, PRISM_LOG_ERROR, "model: gguf tensor '%s': unsupported dtype %d", name, ty);
        return -1;
    }
    if ((want_ne0 > 0 && n0 != want_ne0) || (want_ne1 > 0 && n1 != want_ne1)) {
        h->log(h, PRISM_LOG_ERROR, "model: gguf tensor '%s': shape %lldx%lld, expected %lldx%lld",
               name, n0, n1, want_ne0, want_ne1);
        return -1;
    }
    *dst = p;
    *dt = dt_from_gguf(ty);
    return 0;
}

static int load_gguf(Model *m, const char *path) {
    prism_host *h = m->host;
    prism_gguf *g = NULL;
    if (prism_gguf_open(h, path, &g) != 0) return -1;
    m->gguf = g;

    const char *arch = prism_gguf_str(g, "general.architecture", "");
    if (strcmp(arch, "llama") != 0) {
        h->log(h, PRISM_LOG_ERROR, "model: %s: gguf architecture '%s' not supported (need 'llama')",
               path, arch);
        return -1;
    }
    int dim = (int)prism_gguf_i64(g, "llama.embedding_length", 0);
    int hidden = (int)prism_gguf_i64(g, "llama.feed_forward_length", 0);
    int nl = (int)prism_gguf_i64(g, "llama.block_count", 0);
    int nh = (int)prism_gguf_i64(g, "llama.attention.head_count", 0);
    int nkv = (int)prism_gguf_i64(g, "llama.attention.head_count_kv", nh);
    int vocab = (int)prism_gguf_i64(g, "llama.vocab_size", 0);
    if (vocab <= 0) {

        int et;
        long long cnt;
        const void *pl;
        if (prism_gguf_array(g, "tokenizer.ggml.tokens", &et, &cnt, &pl) == 0 && cnt > 0)
            vocab = (int)cnt;
    }
    int seq = (int)prism_gguf_i64(g, "llama.context_length", 0);
    if (dim <= 0 || hidden <= 0 || nl <= 0 || nh <= 0 || nkv <= 0 || nh % nkv || dim % nh ||
        vocab <= 0 || seq <= 0) {
        h->log(h, PRISM_LOG_ERROR, "model: %s: gguf llama metadata missing/invalid", path);
        return -1;
    }
    int head = dim / nh, kv_dim = nkv * head;

    Weights w;
    memset(&w, 0, sizeof w);
    {
        int dt_tok;
        if (gg(m, g, "token_embd.weight", &w.tok_emb, &dt_tok, dim, vocab, 1)) return -1;
        w.dt[PDT_TOK] = (uint8_t)dt_tok;
    }

    m->norm_buf = malloc(((size_t)2 * nl + 1) * dim * 4);
    if (!m->norm_buf) return -1;
    float *att_n = m->norm_buf, *ffn_n = att_n + (size_t)nl * dim, *fin_n = ffn_n + (size_t)nl * dim;
    char nm[64];
    const float *p;
    for (int l = 0; l < nl; l++) {
        int dtn;
        snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", l);
        if (gg(m, g, nm, &p, &dtn, dim, 0, 0)) return -1;
        if (dtn != 0) { h->log(h, PRISM_LOG_ERROR, "model: norm '%s' must be f32", nm); return -1; }
        memcpy(att_n + (size_t)l * dim, p, (size_t)dim * 4);
        snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", l);
        if (gg(m, g, nm, &p, &dtn, dim, 0, 0)) return -1;
        if (dtn != 0) { h->log(h, PRISM_LOG_ERROR, "model: norm '%s' must be f32", nm); return -1; }
        memcpy(ffn_n + (size_t)l * dim, p, (size_t)dim * 4);
    }
    w.rms_att = att_n;
    w.rms_ffn = ffn_n;

    m->gguf = g;
    if (g) {
        if (prism_gguf_weights_precompute(g, &m->weights, nl) != 0) return -1;
    }

    int dtn;
    if (gg(m, g, "output_norm.weight", &p, &dtn, dim, 0, 0)) return -1;
    if (dtn != 0) { h->log(h, PRISM_LOG_ERROR, "model: output_norm.weight must be f32"); return -1; }
    memcpy(fin_n, p, (size_t)dim * 4);
    w.rms_final = fin_n;

    {

        const void *pp = NULL; int pty = -1; long long p0 = 0, p1 = 0;
        int have = (prism_gguf_tensor(g, "output.weight", &pp, &pty, &p0, &p1) == 0);
        if (have && (pty == PRISM_GGUF_T_BF16 || pty == PRISM_GGUF_T_Q6_K) &&
            p0 == dim && p1 == vocab) {

            size_t ncells = (size_t)dim * (size_t)vocab;
            float *conv = malloc(ncells * 4);
            if (!conv) return -1;
            if (pty == PRISM_GGUF_T_BF16) {
                const uint16_t *bs = pp;
                for (size_t i = 0; i < ncells; i++) {
                    uint32_t u = (uint32_t)bs[i] << 16;
                    memcpy(&conv[i], &u, 4);
                }
            } else {
                const uint8_t *bs = pp;
                size_t rbytes = (size_t)(dim / 256) * 210;
                for (long long j = 0; j < vocab; j++)
                    dequant_row_q6_K(conv + (size_t)j * dim, bs + (size_t)j * rbytes, dim);
            }
            free(m->wcls_conv);
            m->wcls_conv = conv;
            w.wcls = conv;
            w.dt[PDT_WCLS] = 0;
            h->log(h, PRISM_LOG_INFO, "model: output.weight %s -> f32 (%zu MB)",
                   pty == PRISM_GGUF_T_BF16 ? "BF16" : "Q6_K",
                   ncells * 4 / (1024 * 1024));
        } else if (have) {
            int dt_c;
            if (gg(m, g, "output.weight", &w.wcls, &dt_c, dim, vocab, 0)) return -1;
            w.dt[PDT_WCLS] = (uint8_t)dt_c;
        } else {
            w.wcls = w.tok_emb;
            w.dt[PDT_WCLS] = w.dt[PDT_TOK];
        }
    }

    m->dim = dim; m->hidden = hidden; m->n_layers = nl; m->n_heads = nh; m->n_kv = nkv;
    m->seq_len = seq; m->head_size = head; m->kv_dim = kv_dim;
    m->kv_mul = nh / nkv; m->vocab = vocab;
    m->w = w;
    h->log(h, PRISM_LOG_INFO, "model: %s: gguf llama arch dim=%d layers=%d heads=%d kv=%d vocab=%d",
           path, dim, nl, nh, nkv, vocab);
    return model_finish(m);
}

static int model_load_file(Model *m, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { m->host->log(m->host, PRISM_LOG_ERROR, "model: cannot open %s", path); return -1; }
    int32_t magic;
    if (fread(&magic, 4, 1, f) != 1) { fclose(f); return -1; }
    fclose(f);
    if (magic == (int32_t)PRISM_PACK_MAGIC) return load_pack(m, path);
    if (magic == (int32_t)PRISM_GGUF_MAGIC) return load_gguf(m, path);
    return load_llama2c(m, path);
}

static const prism_model_meta *model_meta(void *st) { return &((Model *)st)->meta; }

static void model_reset(void *st) {
    Model *m = st;

    if (m->kcache) memset(m->kcache, 0, m->kcache_bytes);
    if (m->vcache) memset(m->vcache, 0, m->kcache_bytes);
    m->kv_filled = 0;
}

static void mv(Model *m, float *out, const float *w, int dt, const float *x, int n, int d) {
    if (dt == 1) m->kern->dotv_q8_0(out, w, x, n, d);
    else if (dt == 2) m->kern->dotv_q4_0(out, w, x, n, d);
    else m->kern->dotv_f32(out, w, x, n, d);
}

static const float *layer_off(const float *base, int dt, long long n, long long rows, int l) {
    size_t lb;
    if (dt == 1) lb = (size_t)(n / 32) * 34 * (size_t)rows;
    else if (dt == 2) lb = (size_t)(n / 32) * 18 * (size_t)rows;
    else lb = (size_t)n * (size_t)rows * 4;
    return (const float *)((const char *)base + (size_t)l * lb);
}

static void stage_embedding(Model *m, int token, float *x) {
    int dim = m->dim;
    int dt = m->w.dt[PDT_TOK];
    if (dt) {
        size_t rb = dt == 1 ? prism_q8_row_bytes(dim)
                  : dt == 2 ? (size_t)(dim / 32) * 18
                  : dt == 3 ? (size_t)dim * 2
                  : (size_t)dim * 4;
        model_dequant_row(x, (const char *)m->w.tok_emb + (size_t)token * rb, dt, dim);
    } else {
        m->kern->copy(x, m->w.tok_emb + (size_t)token * dim, dim);
    }
}

static void stage_layer_view(Model *m, int l, Weights *lw) {
    int dim = m->dim, hidden = m->hidden, kv_dim = m->kv_dim;
    *lw = m->w;
    if (m->gguf) {
        lw->wq = prism_gguf_weight_get(&m->weights, l, 0);
        lw->wk = prism_gguf_weight_get(&m->weights, l, 1);
        lw->wv = prism_gguf_weight_get(&m->weights, l, 2);
        lw->wo = prism_gguf_weight_get(&m->weights, l, 3);
        lw->w1 = prism_gguf_weight_get(&m->weights, l, 4);
        lw->w2 = prism_gguf_weight_get(&m->weights, l, 5);
        lw->w3 = prism_gguf_weight_get(&m->weights, l, 6);
        lw->dt[PDT_WQ] = prism_gguf_dtype_get(&m->weights, l, 0);
        lw->dt[PDT_WK] = prism_gguf_dtype_get(&m->weights, l, 1);
        lw->dt[PDT_WV] = prism_gguf_dtype_get(&m->weights, l, 2);
        lw->dt[PDT_WO] = prism_gguf_dtype_get(&m->weights, l, 3);
        lw->dt[PDT_W1] = prism_gguf_dtype_get(&m->weights, l, 4);
        lw->dt[PDT_W2] = prism_gguf_dtype_get(&m->weights, l, 5);
        lw->dt[PDT_W3] = prism_gguf_dtype_get(&m->weights, l, 6);
    } else {
        lw->wq = layer_off(m->w.wq, m->w.dt[PDT_WQ], dim, dim, l);
        lw->wk = layer_off(m->w.wk, m->w.dt[PDT_WK], dim, kv_dim, l);
        lw->wv = layer_off(m->w.wv, m->w.dt[PDT_WV], dim, kv_dim, l);
        lw->wo = layer_off(m->w.wo, m->w.dt[PDT_WO], dim, dim, l);
        lw->w1 = layer_off(m->w.w1, m->w.dt[PDT_W1], dim, hidden, l);
        lw->w2 = layer_off(m->w.w2, m->w.dt[PDT_W2], hidden, dim, l);
        lw->w3 = layer_off(m->w.w3, m->w.dt[PDT_W3], dim, hidden, l);
    }
}

static void stage_kv_store(Model *m, int l, int pos, const float *kv, const float *vv) {
    int kv_dim = m->kv_dim;
    if (m->kv_q8) {
        size_t rb = prism_q8_row_bytes(kv_dim);
        m->kern->quantize_q8_0((char *)m->kcache + ((size_t)l * m->seq_len + pos) * rb,
                               kv, kv_dim, 1);
        m->kern->quantize_q8_0((char *)m->vcache + ((size_t)l * m->seq_len + pos) * rb,
                               vv, kv_dim, 1);
    } else {
        float *kc = m->kcache + ((size_t)l * m->seq_len + pos) * kv_dim;
        float *vc = m->vcache + ((size_t)l * m->seq_len + pos) * kv_dim;
        memcpy(kc, kv, (size_t)kv_dim * 4);
        memcpy(vc, vv, (size_t)kv_dim * 4);
    }
}

static void attn_finish(Model *m, int l, float *scores, int n_pos, float *out) {
    prism_kernels *k = m->kern;
    int dim = m->dim, head = m->head_size, kv_dim = m->kv_dim;
    for (int hh = 0; hh < m->n_heads; hh++)
        k->softmax(scores + (size_t)hh * m->seq_len, n_pos);
    memset(out, 0, (size_t)dim * 4);

    for (int t = 0; t < n_pos; t++) {
        const float *vt;
        if (m->kv_q8) {
            kv_cache_dequant((const char *)m->vcache +
                             (size_t)l * m->seq_len * prism_q8_row_bytes(kv_dim),
                             m->vb, t, kv_dim);
            vt = m->vb;
        } else {
            vt = m->vcache + ((size_t)l * m->seq_len + t) * kv_dim;
        }
        for (int hh = 0; hh < m->n_heads; hh++) {
            float a = scores[(size_t)hh * m->seq_len + t];
            float *out_h = out + (size_t)hh * head;
            const float *v_h = vt + (size_t)(hh / m->kv_mul) * head;
            for (int i = 0; i < head; i++) out_h[i] += a * v_h[i];
        }
    }
}

static void stage_attention(Model *m, int l, int pos, const float *qv, float *out) {
    prism_kernels *k = m->kern;
    int head = m->head_size, kv_dim = m->kv_dim;
    int offset = pos + 1;

    for (int t = 0; t < offset; t++) {
        const float *kt;
        if (m->kv_q8) {
            kv_cache_dequant((const char *)m->kcache +
                             (size_t)l * m->seq_len * prism_q8_row_bytes(kv_dim),
                             m->kb, t, kv_dim);
            kt = m->kb;
        } else {
            kt = m->kcache + ((size_t)l * m->seq_len + t) * kv_dim;
        }
        for (int hh = 0; hh < m->n_heads; hh++)
            m->att[(size_t)hh * m->seq_len + t] =
                k->dot_f32(qv + (size_t)hh * head, kt + (size_t)(hh / m->kv_mul) * head,
                           head) / sqrtf((float)head);
    }
    attn_finish(m, l, m->att, offset, out);
}

static int stage_logits(Model *m) {
    prism_kernels *k = m->kern;
    int dim = m->dim;
    Weights *w = &m->w;
    float *x = m->x;
    if (m->meta.shared_classifier) {

        float *out = m->logits;
        int dt = w->dt[PDT_WCLS];

        float *tmp = malloc((size_t)dim * sizeof(float));
        if (!tmp) return -1;

        for (int i = 0; i < m->vocab; i++) {
            if (dt == 1) {

                model_dequant_row(tmp, (const char *)w->wcls + (size_t)i * prism_q8_row_bytes(dim), 1, dim);
                out[i] = k->dot_f32(x, tmp, dim);
            } else if (dt == 2) {

                model_dequant_row(tmp, (const char *)w->wcls + (size_t)i * (size_t)(dim/32)*18, 2, dim);
                out[i] = k->dot_f32(x, tmp, dim);
            } else {

                out[i] = k->dot_f32(x, w->wcls + (size_t)i * dim, dim);
            }
        }
        free(tmp);

    } else {
        mv(m, m->logits, w->wcls, w->dt[PDT_WCLS], x, dim, m->vocab);

    }
    return 0;
}

static const float *model_forward(void *st, int token, int pos) {
    Model *m = st;
    prism_host *h = m->host;
    prism_kernels *k = m->kern;
    if (!m->loaded) { h->log(h, PRISM_LOG_ERROR, "model: not loaded"); return NULL; }
    if (token < 0 || token >= m->vocab || pos < 0 || pos >= m->seq_len) {
        h->log(h, PRISM_LOG_ERROR, "model: token %d at pos %d out of range (vocab %d seq %d)",
               token, pos, m->vocab, m->seq_len);
        return NULL;
    }
    int dim = m->dim, hidden = m->hidden, head = m->head_size, kv_dim = m->kv_dim;
    float *x = m->x, *xb = m->xb, *xb2 = m->xb2, *hb = m->hb, *hb2 = m->hb2;

    stage_embedding(m, token, x);

    for (int l = 0; l < m->n_layers; l++) {
        k->rmsnorm(xb, x, m->w.rms_att + (size_t)l * dim, dim, 1e-5f);
        Weights lw;
        stage_layer_view(m, l, &lw);
        Weights *w = &lw;
        mv(m, m->q, w->wq, w->dt[PDT_WQ], xb, dim, dim);
        mv(m, m->k, w->wk, w->dt[PDT_WK], xb, dim, kv_dim);
        mv(m, m->v, w->wv, w->dt[PDT_WV], xb, dim, kv_dim);
        k->rope(m->q, m->n_heads, head, pos, 10000.0f);
        k->rope(m->k, m->n_kv, head, pos, 10000.0f);

        stage_kv_store(m, l, pos, m->k, m->v);
        stage_attention(m, l, pos, m->q, xb);
        mv(m, xb2, w->wo, w->dt[PDT_WO], xb, dim, dim);
        k->add(x, xb2, dim);

        k->rmsnorm(xb, x, w->rms_ffn + (size_t)l * dim, dim, 1e-5f);
        mv(m, hb, w->w1, w->dt[PDT_W1], xb, dim, hidden);
        mv(m, hb2, w->w3, w->dt[PDT_W3], xb, dim, hidden);
        k->silu_mul(hb, hb, hb2, hidden);
        mv(m, xb, w->w2, w->dt[PDT_W2], hb, hidden, dim);
        k->add(x, xb, dim);
    }
    k->rmsnorm(x, x, m->w.rms_final, dim, 1e-5f);

    if (stage_logits(m) != 0) return NULL;
    if (pos + 1 > m->kv_filled) m->kv_filled = pos + 1;
    return m->logits;
}

static int batch_reserve(Model *m, int n) {
    if (n <= m->batch_cap) return 0;
    if (n > PREFILL_BATCH_MAX) return -1;
    size_t dim = (size_t)m->dim, hidden = (size_t)m->hidden, kv_dim = (size_t)m->kv_dim;
    free(m->bx);  m->bx = malloc(dim * n * 4);
    free(m->bxn); m->bxn = malloc(dim * n * 4);
    free(m->bqn); m->bqn = malloc(dim * n * 4);
    free(m->bo);  m->bo = malloc(dim * n * 4);
    free(m->bq);  m->bq = malloc(dim * n * 4);
    free(m->bkk); m->bkk = malloc(kv_dim * n * 4);
    free(m->bvv); m->bvv = malloc(kv_dim * n * 4);
    free(m->bh1); m->bh1 = malloc(hidden * n * 4);
    free(m->bh3); m->bh3 = malloc(hidden * n * 4);

    free(m->bsc); m->bsc = malloc((size_t)n * m->n_heads * m->seq_len * 4);
    if (!m->bx || !m->bxn || !m->bqn || !m->bo || !m->bq || !m->bkk || !m->bvv ||
        !m->bh1 || !m->bh3 || !m->bsc) {
        m->batch_cap = 0;
        return -1;
    }
    m->batch_cap = n;
    return 0;
}

static int model_forward_batch(void *st, const int *tokens, const int *positions,
                               const int *seq_ids, int n, float *out_logits) {
    Model *m = st;
    prism_kernels *k = m->kern;

    if (!m->loaded || n < 1 || !tokens || !positions || !out_logits) return -1;
    if (m->gguf) return -1;

    for (int i = 0; i < PDT_COUNT; i++)
        if (m->w.dt[i] > 1) return -1;
    if (seq_ids)
        for (int i = 0; i < n; i++)
            if (seq_ids[i] >= 0) return -1;
    if (batch_reserve(m, n) != 0) return -1;
    for (int i = 0; i < n; i++) {
        if (tokens[i] < 0 || tokens[i] >= m->vocab) return -1;
        if (positions[i] < 0 || positions[i] >= m->seq_len) return -1;
        if (i && positions[i] != positions[i - 1] + 1) return -1;
    }

#if defined(__GNUC__)
    static int have_avx2 = -1;
    if (have_avx2 < 0)
        have_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (!have_avx2) return -1;
#endif

    int dim = m->dim, hidden = m->hidden, head = m->head_size, kv_dim = m->kv_dim;

    for (int t = 0; t < n; t++) stage_embedding(m, tokens[t], m->bx + (size_t)t * dim);

    for (int l = 0; l < m->n_layers; l++) {
        Weights lw;
        stage_layer_view(m, l, &lw);
        for (int t = 0; t < n; t++)
            k->rmsnorm(m->bxn + (size_t)t * dim, m->bx + (size_t)t * dim,
                       lw.rms_att + (size_t)l * dim, dim, 1e-5f);
        matvec_batch_blocked(k, lw.dt[PDT_WQ], lw.wq, m->bxn, m->bq, dim, dim, n, 0);
        matvec_batch_blocked(k, lw.dt[PDT_WK], lw.wk, m->bxn, m->bkk, dim, kv_dim, n, 0);
        matvec_batch_blocked(k, lw.dt[PDT_WV], lw.wv, m->bxn, m->bvv, dim, kv_dim, n, 0);

        int upto[PREFILL_BATCH_MAX];
        for (int t = 0; t < n; t++) {
            int pos = positions[t];
            k->rope(m->bq + (size_t)t * dim, m->n_heads, head, pos, 10000.0f);
            k->rope(m->bkk + (size_t)t * kv_dim, m->n_kv, head, pos, 10000.0f);
            stage_kv_store(m, l, pos, m->bkk + (size_t)t * kv_dim, m->bvv + (size_t)t * kv_dim);
            upto[t] = pos + 1;
        }
        if (m->kv_q8) {

            for (int t = 0; t < n; t++)
                stage_attention(m, l, positions[t], m->bq + (size_t)t * dim,
                                m->bqn + (size_t)t * dim);
        } else {
            attention_scores_batched(k, m->bq,
                                     m->kcache + (size_t)l * m->seq_len * kv_dim,
                                     m->bsc, m->seq_len, kv_dim, upto, n,
                                     head, m->n_heads, m->n_kv);
            for (int t = 0; t < n; t++)
                attn_finish(m, l, m->bsc + (size_t)t * m->n_heads * m->seq_len,
                            upto[t], m->bqn + (size_t)t * dim);
        }

        matvec_batch_blocked(k, lw.dt[PDT_WO], lw.wo, m->bqn, m->bo, dim, dim, n, 0);
        for (int t = 0; t < n; t++) k->add(m->bx + (size_t)t * dim, m->bo + (size_t)t * dim, dim);

        for (int t = 0; t < n; t++)
            k->rmsnorm(m->bxn + (size_t)t * dim, m->bx + (size_t)t * dim,
                       lw.rms_ffn + (size_t)l * dim, dim, 1e-5f);
        matvec_batch_blocked(k, lw.dt[PDT_W1], lw.w1, m->bxn, m->bh1, dim, hidden, n, 0);
        matvec_batch_blocked(k, lw.dt[PDT_W3], lw.w3, m->bxn, m->bh3, dim, hidden, n, 0);
        for (int t = 0; t < n; t++)
            k->silu_mul(m->bh1 + (size_t)t * hidden, m->bh1 + (size_t)t * hidden,
                        m->bh3 + (size_t)t * hidden, hidden);
        matvec_batch_blocked(k, lw.dt[PDT_W2], lw.w2, m->bh1, m->bo, hidden, dim, n, 0);
        for (int t = 0; t < n; t++) k->add(m->bx + (size_t)t * dim, m->bo + (size_t)t * dim, dim);
    }

    k->rmsnorm(m->x, m->bx + (size_t)(n - 1) * dim, m->w.rms_final, dim, 1e-5f);
    if (stage_logits(m) != 0) return -1;
    if (positions[n - 1] + 1 > m->kv_filled) m->kv_filled = positions[n - 1] + 1;
    memcpy(out_logits, m->logits, (size_t)m->vocab * 4);
    return 0;
}

static int kv_layers_fn(void *st, int *n_layers, int *kv_dim) {
    Model *m = st;
    if (!m->loaded || m->kv_q8) return -1;
    if (!n_layers || !kv_dim) return -1;
    *n_layers = m->n_layers;
    *kv_dim = m->kv_dim;
    return 0;
}

static int kv_store_fn(void *st, int layer, void *dst, size_t bytes) {
    Model *m = st;
    if (!m->loaded || m->kv_q8 || !dst) return -1;
    if (layer < 0 || layer >= m->n_layers || m->kv_dim <= 0) return -1;
    size_t row = (size_t)m->kv_dim * 4;
    if (bytes == 0 || bytes % (2 * row) != 0) return -1;
    size_t h = bytes / (2 * row);
    if (h == 0 || h > (size_t)m->seq_len) return -1;
    const float *ksrc = m->kcache + (size_t)layer * m->seq_len * m->kv_dim;
    const float *vsrc = m->vcache + (size_t)layer * m->seq_len * m->kv_dim;
    float *d = dst;
    memcpy(d, ksrc, h * (size_t)m->kv_dim * 4);
    memcpy(d + h * (size_t)m->kv_dim, vsrc, h * (size_t)m->kv_dim * 4);
    return 0;
}

static int kv_load_fn(void *st, int layer, const void *src, size_t bytes) {
    Model *m = st;
    if (!m->loaded || m->kv_q8 || !src) return -1;
    if (layer < 0 || layer >= m->n_layers || m->kv_dim <= 0) return -1;
    size_t row = (size_t)m->kv_dim * 4;
    if (bytes == 0 || bytes % (2 * row) != 0) return -1;
    size_t h = bytes / (2 * row);
    if (h == 0 || h > (size_t)m->seq_len) return -1;
    float *kdst = m->kcache + (size_t)layer * m->seq_len * m->kv_dim;
    float *vdst = m->vcache + (size_t)layer * m->seq_len * m->kv_dim;
    const float *b = src;
    memcpy(kdst, b, h * (size_t)m->kv_dim * 4);
    memcpy(vdst, b + h * (size_t)m->kv_dim, h * (size_t)m->kv_dim * 4);
    return 0;
}

static int kv_positions_fn(void *st, int *pos_out) {
    Model *m = st;
    if (!m->loaded || m->kv_q8 || !pos_out) return -1;
    *pos_out = m->kv_filled;
    return 0;
}

static int kv_set_positions_fn(void *st, int pos) {
    Model *m = st;
    if (!m->loaded || m->kv_q8) return -1;
    if (pos < 0 || pos > m->seq_len) return -1;
    m->kv_filled = pos;
    return 0;
}

static const prism_model_iface IFACE = {
    .abi = PRISM_ABI,
    .meta = model_meta,
    .forward = model_forward,
    .reset = model_reset,
    .unload = model_unload,
};

static const prism_model_iface_v2 IFACE_V2 = {
    .abi = PRISM_ABI,
    .meta = model_meta,
    .forward = model_forward,
    .reset = model_reset,
    .unload = model_unload,
    .forward_batch = model_forward_batch,
};

static const prism_model_kv_iface IFACE_KV = {
    .abi = PRISM_ABI,
    .kv_layers = kv_layers_fn,
    .kv_store = kv_store_fn,
    .kv_load = kv_load_fn,
    .kv_positions = kv_positions_fn,
    .kv_set_positions = kv_set_positions_fn,
};

static int mod_init(prism_plugin *self, prism_host *host) {
    (void)self;
    M.host = host;
    memset(&M.w, 0, sizeof M.w);
    if (host->provide(host, "model.llama2c", &IFACE, &M) != 0) return -1;

    if (host->provide(host, "model.llama2c.v2", &IFACE_V2, &M) != 0) return -1;

    return host->provide(host, "model.llama2c.kv", &IFACE_KV, &M);
}

static int mod_start(prism_plugin *self) {
    (void)self;
    prism_host *h = M.host;
    prism_service *ks = h->require(h, h->cfg(h, "kernels.active", "kernel.ref"));
    if (!ks) return -1;
    M.kern = (prism_kernels *)ks->iface;
    int active = prism_is_active(h, "model.active", "model.llama2c", "model.llama2c");
    const char *path = h->cfg(h, "model.path", NULL);
    if (!path) {
        if (!active) return 0;
        h->log(h, PRISM_LOG_ERROR, "model.llama2c: config 'model.path' is not set (point it at a llama2.c or prism-pack checkpoint)");
        return -1;
    }

    {
        uint32_t mg = 0;
        FILE *mf = fopen(path, "rb");
        if (mf) { if (fread(&mg, 4, 1, mf) != 1) mg = 0; fclose(mf); }
        if ((mg == 0x4E59534Du  || mg == 0x314D4C41u ) && !active) {
            h->log(h, PRISM_LOG_INFO, "model.llama2c: %s is a %s container — declining (model.active=%s)",
                   path, mg == 0x4E59534Du ? "model.moesyn" : "model.mla",
                   h->cfg(h, "model.active", "model.llama2c"));
            return 0;
        }
    }
    if (model_load_file(&M, path) != 0) {
        if (active) return -1;
        h->log(h, PRISM_LOG_INFO,
               "model.llama2c: %s is not a llama2c/prism-pack/llama-GGUF checkpoint — declining (model.active=%s)",
               path, h->cfg(h, "model.active", "model.llama2c"));
        return 0;
    }
    if (M.kv_q8) {
        h->log(h, PRISM_LOG_INFO,
               "model: KV export (model.llama2c.kv) disabled: model.kv_q8=1 "
               "(prefix reuse is f32-KV only)");
    }
    return 0;
}

static void mod_stop(prism_plugin *self) {
    (void)self;
    if (M.loaded) model_unload(&M);
}

const prism_plugin *prism_plugin__model_llama2c(void) {
    static prism_plugin p = {
        .abi = PRISM_ABI, .name = "model.llama2c", .version = "0.2.0",
        .layer = PRISM_LAYER_MODEL, .priority = 100,

        .init = mod_init, .start = mod_start, .stop = mod_stop,
    };
    return &p;
}
