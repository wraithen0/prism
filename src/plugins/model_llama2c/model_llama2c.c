#define _GNU_SOURCE
#include "dense.h"
#include "vnni.h"

#include <fcntl.h>
#include <float.h>
#include <limits.h>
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
    free(m->cls_q8);
    m->cls_q8 = NULL;
    free(m->k_input);
    m->k_input = NULL;
    m->input_blocks = 0;
    free(m->bx); free(m->bxn); free(m->bqn); free(m->bo);
    free(m->bq); free(m->bkk); free(m->bvv); free(m->bh1); free(m->bh3); free(m->bsc);
    m->bx = m->bxn = m->bqn = m->bo = m->bq = NULL;
    m->bkk = m->bvv = m->bh1 = m->bh3 = m->bsc = NULL;
    m->batch_cap = 0;
    free(m->embedding.converted);
    free(m->output.converted);
    free(m->norms);
    m->norms = NULL;
    m->embedding = m->output = (Matrix){0};
    if (m->layers) {
        for (int l = 0; l < m->n_layers; l++)
            for (int i = 0; i < LAYER_MATRICES; i++)
                free(m->layers[l].matrix[i].converted);
        free(m->layers);
        m->layers = NULL;
    }
    if (m->gguf) prism_gguf_close(m->gguf);
    if (m->map) munmap(m->map, m->map_size);
    m->gguf = NULL;
    memset(&m->w, 0, sizeof m->w);
    m->kcache_bytes = 0;
    m->map = NULL; m->map_size = 0; m->loaded = 0;
    m->meta = (prism_model_meta){0};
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
    for (int blk = 0; blk < n; blk += 256) {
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

static void dequant_row_q4_1(float *dst, const uint8_t *src, int n) {
    for (int b = 0; b < n; b += 32, src += 20) {
        float d = prism_f16_to_f32(src[0] | ((uint16_t)src[1] << 8));
        float m = prism_f16_to_f32(src[2] | ((uint16_t)src[3] << 8));
        for (int i = 0; i < 16; i++) {
            dst[b + i] = d * (float)(src[4 + i] & 0xF) + m;
            dst[b + 16 + i] = d * (float)(src[4 + i] >> 4) + m;
        }
    }
}

static void dequant_row_q5(float *dst, const uint8_t *src, int n, int affine) {
    for (int b = 0; b < n; b += 32, src += affine ? 24 : 22) {
        float d = prism_f16_to_f32(src[0] | (src[1] << 8));
        float min = affine ? prism_f16_to_f32(src[2] | (src[3] << 8)) : 0;
        const uint8_t *high = src + (affine ? 4 : 2);
        const uint8_t *low = high + 4;
        for (int i = 0; i < 32; i++) {
            int q = (low[i % 16] >> (4 * (i / 16))) & 15;
            q |= ((high[i / 8] >> (i % 8)) & 1) << 4;
            dst[b + i] = d * (affine ? q : q - 16) + min;
        }
    }
}

static inline void k_scales(const uint8_t *s, int g, float d, float dm, float *mul, float *sub) {
    /* Groups 4..7 borrow the top two bits of the first four scale/min pairs. */
    *mul = d * (g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4));
    *sub = dm * (g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4));
}

static float unpack_k(float *dst, const uint8_t *src, const float *x, int n, int five_bit) {
    float total = 0;
    for (int b = 0; b < n; b += 256, src += five_bit ? 176 : 144) {
        float d = prism_f16_to_f32(src[0] | (src[1] << 8));
        float dm = prism_f16_to_f32(src[2] | (src[3] << 8));
        const uint8_t *s = src + 4, *high = src + 16;
        const uint8_t *low = high + (five_bit ? 32 : 0);
        for (int g = 0; g < 8; g++) {
            float mul, sub;
            k_scales(s, g, d, dm, &mul, &sub);
            int base = b + g * 32;
            for (int i = 0; i < 32; i++) {
                int q = (low[32 * (g / 2) + i] >> (4 * (g % 2))) & 15;
                if (five_bit) q |= ((high[i] >> g) & 1) << 4;
                float value = mul * q - sub;
                if (dst) dst[base + i] = value;
                else total += value * x[base + i];
            }
        }
    }
    return total;
}

static float dot_k_ref(const uint8_t *row, const float *x, int n, int five) {
    return unpack_k(NULL, row, x, n, five);
}

/* Widen before shifting so even SSE2 needs no variable byte shifts.
 * Accumulate across superblocks and reduce only once per output row. */
#define K_DOT(name, isa, lanes) \
    __attribute__((target(isa))) \
    static float name(const uint8_t *row, const float *x, int n, int five) { \
        typedef uint8_t Bytes __attribute__((vector_size(lanes))); \
        typedef unsigned Codes __attribute__((vector_size(4 * lanes))); \
        typedef float Vec __attribute__((vector_size(4 * lanes))); \
        Vec acc = {0}; \
        for (int b = 0; b < n; b += 256, row += five ? 176 : 144) { \
            float d = prism_f16_to_f32(row[0] | (row[1] << 8)); \
            float dm = prism_f16_to_f32(row[2] | (row[3] << 8)); \
            const uint8_t *low = row + (five ? 48 : 16); \
            for (int g = 0; g < 8; g++) { \
                float mul, sub; \
                k_scales(row + 4, g, d, dm, &mul, &sub); \
                for (int i = 0; i < 32; i += lanes) { \
                    Bytes bytes; \
                    memcpy(&bytes, low + 32 * (g / 2) + i, lanes); \
                    Codes q = (__builtin_convertvector(bytes, Codes) >> (4 * (g % 2))) & 15u; \
                    if (five) { \
                        memcpy(&bytes, row + 16 + i, lanes); \
                        q |= ((__builtin_convertvector(bytes, Codes) >> g) & 1u) << 4; \
                    } \
                    Vec input; \
                    memcpy(&input, x + b + 32 * g + i, sizeof input); \
                    acc += (__builtin_convertvector(q, Vec) * mul - sub) * input; \
                } \
            } \
        } \
        float sum = 0; \
        for (int i = 0; i < lanes; i++) sum += acc[i]; \
        return sum; \
    }
K_DOT(dot_k_sse2, "sse2", 4)
K_DOT(dot_k_avx2, "avx2,fma", 8)
K_DOT(dot_k_avx512, "avx512f", 16)
#undef K_DOT

static size_t k_stride(int n, int five) {
    return (size_t)(n / 256) * (five ? 176 : 144);
}

static int model_finish(Model *m) {
    prism_host *h = m->host;
    int dim = m->dim, hidden = m->hidden;
    m->meta = (prism_model_meta){
        .arch = "llama", .vocab_size = m->vocab, .dim = dim, .hidden_dim = hidden,
        .n_layers = m->n_layers, .n_heads = m->n_heads, .n_kv_heads = m->n_kv,
        .seq_len = m->seq_len, .shared_classifier = m->w.wcls == m->w.tok_emb,
    };
    m->x = malloc((size_t)dim * 4); m->xb = malloc((size_t)dim * 4); m->xb2 = malloc((size_t)dim * 4);
    m->hb = malloc((size_t)hidden * 4); m->hb2 = malloc((size_t)hidden * 4);
    m->q = malloc((size_t)dim * 4); m->k = malloc((size_t)m->kv_dim * 4); m->v = malloc((size_t)m->kv_dim * 4);
    m->att = malloc((size_t)m->n_heads * m->seq_len * 4);
    m->logits = malloc((size_t)m->vocab * 4);

    m->kv_q8 = 0;
    if (h->cfg_int(h, "model.kv_q8", 0)) {
        if (prism_q8_row_bytes(m->kv_dim) > 0) m->kv_q8 = 1;
        else h->log(h, PRISM_LOG_WARN,
                    "model: model.kv_q8 requested but kv_dim %d is not a multiple of 32; using f32 KV",
                    m->kv_dim);
    }
    size_t kv_row = m->kv_q8 ? prism_q8_row_bytes(m->kv_dim) : (size_t)m->kv_dim * 4;
    if (__builtin_mul_overflow((size_t)m->n_layers * m->seq_len, kv_row, &m->kcache_bytes) ||
        m->kcache_bytes > PTRDIFF_MAX) {
        h->log(h, PRISM_LOG_ERROR, "model: KV cache dimensions are too large");
        return -1;
    }
    if (m->kv_q8) {
        m->kb = malloc((size_t)m->kv_dim * 4);
        m->vb = malloc((size_t)m->kv_dim * 4);
    }
    m->kcache = malloc(m->kcache_bytes);
    m->vcache = malloc(m->kcache_bytes);
    if (!m->x || !m->xb || !m->xb2 || !m->hb || !m->hb2 || !m->q || !m->k || !m->v ||
        !m->att || !m->logits || !m->kcache || !m->vcache ||
        (m->kv_q8 && (!m->kb || !m->vb))) {
        h->log(h, PRISM_LOG_ERROR, "model: out of memory");
        return -1;
    }
    m->loaded = 1;
    model_reset(m);
    h->log(h, PRISM_LOG_INFO,
           "model: llama arch dim=%d layers=%d heads=%d kv_heads=%d vocab=%d seq=%d%s",
           dim, m->n_layers, m->n_heads, m->n_kv, m->vocab, m->seq_len,
           m->meta.shared_classifier ? " shared_classifier" : "");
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

static int gguf_dim(Model *m, const char *key, int fallback, int *out) {
    long long v = fallback;
    if (prism_gguf_get_i64(m->gguf, key, &v) < 0 || v < 1 || v > INT_MAX) {
        m->host->log(m->host, PRISM_LOG_ERROR, "model: missing or invalid GGUF integer '%s'", key);
        return -1;
    }
    *out = (int)v;
    return 0;
}

static int gguf_positive_float(Model *m, const char *key, float fallback, float *out) {
    double v = fallback;
    if (prism_gguf_get_f64(m->gguf, key, &v) < 0 || !(v > 0 && v <= FLT_MAX) || (float)v == 0) {
        m->host->log(m->host, PRISM_LOG_ERROR, "model: invalid GGUF float '%s'", key);
        return -1;
    }
    *out = (float)v;
    return 0;
}

static int gguf_tensor(Model *m, const char *name, int cols, int rows, int optional,
                       prism_gguf_tensor_info *t) {
    int rc = prism_gguf_tensor_get(m->gguf, name, t);
    prism_host *h = m->host;
    if (rc == 1 && optional) return 1;
    if (rc == 1) h->log(h, PRISM_LOG_ERROR, "model: GGUF missing tensor '%s'", name);
    else if (rc == -2)
        h->log(h, PRISM_LOG_ERROR, "model: GGUF tensor '%s': unsupported dtype %d", name, t->type);
    else if (rc < 0)
        h->log(h, PRISM_LOG_ERROR, "model: GGUF tensor '%s': invalid storage (bounds, alignment, overlap or quantized row)", name);
    else {
        int logical_rank = rows ? 2 : 1;
        int rank = t->rank;
        while (rank > logical_rank && t->ne[rank - 1] == 1) rank--;
        if (rank == logical_rank && t->ne[0] == cols && (!rows || t->ne[1] == rows)) return 0;
        h->log(h, PRISM_LOG_ERROR,
               "model: GGUF tensor '%s': rank %d shape %lldx%lldx%lldx%lld, expected rank %d shape %dx%d (singleton padding only)",
               name, t->rank, t->ne[0], t->ne[1], t->ne[2], t->ne[3], logical_rank, cols, rows ? rows : 1);
    }
    return -1;
}

static int gguf_norm(Model *m, const char *name, const float **out) {
    prism_gguf_tensor_info t;
    if (gguf_tensor(m, name, m->dim, 0, 0, &t) != 0) return -1;
    if (t.type != PRISM_GGUF_T_F32) {
        m->host->log(m->host, PRISM_LOG_ERROR, "model: GGUF norm '%s' must be F32", name);
        return -1;
    }
    *out = t.data;
    return 0;
}

static int gguf_matrix(Model *m, const char *name, int cols, int rows, int optional, Matrix *w) {
    prism_gguf_tensor_info t;
    int rc = gguf_tensor(m, name, cols, rows, optional, &t);
    if (rc != 0) return rc;
    w->data = t.data;
    switch (t.type) {
    case PRISM_GGUF_T_F32: return 0;
    case PRISM_GGUF_T_Q8_0: w->dtype = DT_Q8; return 0;
    case PRISM_GGUF_T_Q4_0: w->dtype = DT_Q4; return 0;
    case PRISM_GGUF_T_F16: case PRISM_GGUF_T_BF16: case PRISM_GGUF_T_Q4_1: case PRISM_GGUF_T_Q6_K: break;
    case PRISM_GGUF_T_Q5_0: case PRISM_GGUF_T_Q5_1: break;
    case PRISM_GGUF_T_Q4_K: w->dtype = DT_Q4_K; return 0;
    case PRISM_GGUF_T_Q5_K: w->dtype = DT_Q5_K; return 0;
    default:
        m->host->log(m->host, PRISM_LOG_ERROR, "model: GGUF tensor '%s': unsupported matrix dtype %d", name, t.type);
        return -1;
    }

    /* Use the existing FP32 kernel for formats without a native matvec. */
    size_t cells = (size_t)rows * cols;
    if (cells > PTRDIFF_MAX / sizeof(float) || !(w->converted = malloc(cells * sizeof(float)))) {
        m->host->log(m->host, PRISM_LOG_ERROR, "model: out of memory converting GGUF tensor '%s'", name);
        return -1;
    }
    if (t.type == PRISM_GGUF_T_F16 || t.type == PRISM_GGUF_T_BF16) {
        const uint16_t *src = t.data;
        for (size_t i = 0; i < cells; i++) {
            if (t.type == PRISM_GGUF_T_F16) w->converted[i] = prism_f16_to_f32(src[i]);
            else {
                uint32_t bits = (uint32_t)src[i] << 16;
                memcpy(&w->converted[i], &bits, sizeof(bits));
            }
        }
    } else {
        size_t row_bytes = t.bytes / (size_t)rows;
        for (int r = 0; r < rows; r++) {
            float *dst = w->converted + (size_t)r * cols;
            const uint8_t *src = (const uint8_t *)t.data + (size_t)r * row_bytes;
            if (t.type == PRISM_GGUF_T_Q4_1) dequant_row_q4_1(dst, src, cols);
            else if (t.type == PRISM_GGUF_T_Q5_0 || t.type == PRISM_GGUF_T_Q5_1)
                dequant_row_q5(dst, src, cols, t.type == PRISM_GGUF_T_Q5_1);
            else dequant_row_q6_K(dst, src, cols);
        }
    }
    w->data = w->converted;
    m->host->log(m->host, PRISM_LOG_DEBUG, "model: GGUF tensor '%s': dtype %d converted to F32", name, t.type);
    return 0;
}

static int load_gguf(Model *m, const char *path) {
    prism_host *h = m->host;
    if (prism_gguf_open(h, path, &m->gguf) != 0) return -1;
    prism_gguf *g = m->gguf;
    const char *arch = prism_gguf_str(g, "general.architecture", "");
    if (strcmp(arch, "llama") != 0) {
        h->log(h, PRISM_LOG_ERROR, "model: %s: GGUF architecture '%s' not supported by model.llama2c (need 'llama')",
               path, arch);
        return -1;
    }
    long long splits = 1;
    if (prism_gguf_get_i64(g, "split.count", &splits) < 0 || splits != 1) {
        h->log(h, PRISM_LOG_ERROR, "model: split GGUF checkpoints are not supported");
        return -1;
    }
    if (gguf_dim(m, "llama.embedding_length", 0, &m->dim) ||
        gguf_dim(m, "llama.feed_forward_length", 0, &m->hidden) ||
        gguf_dim(m, "llama.block_count", 0, &m->n_layers) ||
        gguf_dim(m, "llama.attention.head_count", 0, &m->n_heads) ||
        gguf_dim(m, "llama.attention.head_count_kv", m->n_heads, &m->n_kv) ||
        gguf_dim(m, "llama.context_length", 0, &m->seq_len) ||
        gguf_positive_float(m, "llama.rope.freq_base", 10000.0f, &m->rope_base) ||
        gguf_positive_float(m, "llama.attention.layer_norm_rms_epsilon", 1e-5f, &m->rms_epsilon))
        return -1;
    int dim = m->dim, nl = m->n_layers, hidden = m->hidden;
    if (m->n_heads % m->n_kv || dim % m->n_heads || (dim / m->n_heads) % 2) {
        h->log(h, PRISM_LOG_ERROR, "model: invalid GGUF head dimensions (embedding=%d heads=%d kv_heads=%d)",
               dim, m->n_heads, m->n_kv);
        return -1;
    }
    int head = m->head_size = dim / m->n_heads;
    int kv_dim = m->kv_dim = m->n_kv * head;
    m->kv_mul = m->n_heads / m->n_kv;
    const char *scaling = "none";
    double factor = 1, legacy_scale = 1;
    if (prism_gguf_get_str(g, "llama.rope.scaling.type", &scaling) < 0 ||
        prism_gguf_get_f64(g, "llama.rope.scaling.factor", &factor) < 0 ||
        prism_gguf_get_f64(g, "llama.rope.scale_linear", &legacy_scale) < 0 ||
        strcmp(scaling, "none") != 0 || factor != 1 || legacy_scale != 1) {
        h->log(h, PRISM_LOG_ERROR, "model: GGUF RoPE scaling is not supported");
        return -1;
    }
    long long head_meta = head, value_meta = head, rope_meta = head, experts = 0;
    if (prism_gguf_get_i64(g, "llama.attention.key_length", &head_meta) < 0 ||
        prism_gguf_get_i64(g, "llama.attention.value_length", &value_meta) < 0 ||
        prism_gguf_get_i64(g, "llama.rope.dimension_count", &rope_meta) < 0 ||
        head_meta != head || value_meta != head || rope_meta != head) {
        h->log(h, PRISM_LOG_ERROR, "model: unsupported GGUF key, value or RoPE dimension (expected %d)", head);
        return -1;
    }
    if (prism_gguf_get_i64(g, "llama.expert_count", &experts) < 0 || experts != 0) {
        h->log(h, PRISM_LOG_ERROR, "model: GGUF experts are not supported by model.llama2c");
        return -1;
    }
    long long sliding_window = 0;
    if (prism_gguf_get_i64(g, "llama.attention.sliding_window", &sliding_window) < 0 || sliding_window != 0) {
        h->log(h, PRISM_LOG_ERROR, "model: GGUF sliding-window attention is not supported");
        return -1;
    }

    int elem_type, token_count = 0;
    long long count;
    if (prism_gguf_array(g, "tokenizer.ggml.tokens", &elem_type, &count, NULL) == 0) {
        if (elem_type != 8 || count < 1 || count > INT_MAX) {
            h->log(h, PRISM_LOG_ERROR, "model: invalid GGUF tokenizer vocabulary");
            return -1;
        }
        token_count = (int)count;
    }
    if (gguf_dim(m, "llama.vocab_size", token_count, &m->vocab)) return -1;
    if (token_count && token_count != m->vocab) {
        h->log(h, PRISM_LOG_ERROR, "model: GGUF vocabulary size %d differs from %d tokenizer tokens", m->vocab, token_count);
        return -1;
    }

    long long min_tensors = 2 + 9LL * nl;
    int tensor_count = prism_gguf_tensor_count(g);
    if (tensor_count < min_tensors || tensor_count > min_tensors + 1) {
        h->log(h, PRISM_LOG_ERROR, "model: GGUF has %d tensors; %d dense llama layers require %lld (tied) or %lld (untied)",
               tensor_count, nl, min_tensors, min_tensors + 1);
        return -1;
    }
    m->layers = calloc((size_t)nl, sizeof(*m->layers));
    if (!m->layers) {
        h->log(h, PRISM_LOG_ERROR, "model: out of memory allocating GGUF layers");
        return -1;
    }
    if (gguf_norm(m, "output_norm.weight", &m->w.rms_final) ||
        gguf_matrix(m, "token_embd.weight", dim, m->vocab, 0, &m->embedding))
        return -1;
    int output = gguf_matrix(m, "output.weight", dim, m->vocab, 1, &m->output);
    if (output < 0) return -1;
    if (output == 1 && tensor_count != min_tensors) {
        h->log(h, PRISM_LOG_ERROR, "model: GGUF contains an unsupported extra tensor (only output.weight may be added)");
        return -1;
    }
    m->w.tok_emb = m->embedding.data;
    m->w.dt[PDT_TOK] = m->embedding.dtype;
    m->w.wcls = output == 1 ? m->w.tok_emb : m->output.data;
    m->w.dt[PDT_WCLS] = output == 1 ? m->w.dt[PDT_TOK] : m->output.dtype;

    static const char *const names[LAYER_MATRICES] = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
        "ffn_gate.weight", "ffn_down.weight", "ffn_up.weight"
    };
    const int cols[LAYER_MATRICES] = {dim, dim, dim, dim, dim, hidden, dim};
    const int rows[LAYER_MATRICES] = {dim, kv_dim, kv_dim, dim, hidden, dim, hidden};
    char name[64];
    for (int l = 0; l < nl; l++) {
        DenseLayer *layer = &m->layers[l];
        snprintf(name, sizeof name, "blk.%d.attn_norm.weight", l);
        if (gguf_norm(m, name, &layer->attn_norm)) return -1;
        snprintf(name, sizeof name, "blk.%d.ffn_norm.weight", l);
        if (gguf_norm(m, name, &layer->ffn_norm)) return -1;
        for (int i = 0; i < LAYER_MATRICES; i++) {
            snprintf(name, sizeof name, "blk.%d.%s", l, names[i]);
            if (gguf_matrix(m, name, cols[i], rows[i], 0, &layer->matrix[i]) != 0) return -1;
        }
    }
    h->log(h, PRISM_LOG_INFO, "model: %s: GGUF llama (RoPE base %.7g, RMS epsilon %.7g)",
           path, m->rope_base, m->rms_epsilon);
    return model_finish(m);
}

static int model_load_file(Model *m, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { m->host->log(m->host, PRISM_LOG_ERROR, "model: cannot open %s", path); return -1; }
    int32_t magic;
    if (fread(&magic, 4, 1, f) != 1) {
        m->host->log(m->host, PRISM_LOG_ERROR, "model: %s: truncated checkpoint header", path);
        fclose(f);
        return -1;
    }
    fclose(f);
    m->rope_base = 10000.0f;
    m->rms_epsilon = 1e-5f;
    if (magic == (int32_t)PRISM_PACK_MAGIC) return load_pack(m, path);
    if (magic == (int32_t)PRISM_GGUF_MAGIC) return load_gguf(m, path);
    const char *ext = strrchr(path, '.');
    if (ext && !strcmp(ext, ".safetensors"))
        return load_safetensors(m, path) ? -1 : model_finish(m);
    return load_llama2c(m, path);
}

static const prism_model_meta *model_meta(void *st) { return &((Model *)st)->meta; }

static void model_reset(void *st) {
    Model *m = st;

    if (m->kcache) memset(m->kcache, 0, m->kcache_bytes);
    if (m->vcache) memset(m->vcache, 0, m->kcache_bytes);
    m->kv_filled = 0;
}

/* One packed input per distinct activation, shared across Q/K/V and gate/up. */
typedef struct {
    const float *x;
    const KBlock *packed;
} Input;

static void project(Model *m, float *out, const void *w, int dt, Input *input, int n, int d, int nt) {
    const float *x = input->x;
    const prism_kernels *k = m->kern;
    size_t blocks = ((size_t)n + 255) / 256;
    if (dt != DT_F32 && m->k_input && !input->packed) {
        int t = 0;
        while (t < nt && pack_k_input(m->k_input + t * blocks, x + (size_t)t * n, n)) t++;
        if (t == nt) input->packed = m->k_input;
    }
    const KBlock *packed = input->packed;
    if (dt == DT_F32 || (!packed && (dt == DT_Q8 || dt == DT_Q4))) {
        if (nt > 1) matvec_batch_blocked(k, dt, w, x, out, n, d, nt, 0);
        else if (dt == DT_Q8) k->dotv_q8_0(out, w, x, n, d);
        else if (dt == DT_Q4) k->dotv_q4_0(out, w, x, n, d);
        else k->dotv_f32(out, w, x, n, d);
        return;
    }

    int small = dt == DT_Q8 || dt == DT_Q4;
    int five = dt == DT_Q5_K;
    size_t stride = small ? (size_t)(n / 32) * (dt == DT_Q4 ? 18 : 34) : k_stride(n, five);
#ifdef _OPENMP
    int min_work = k->threads <= 4 ? 1 << 17 : 1 << 19;
#pragma omp parallel for schedule(static) num_threads(k->threads) if(k->threads > 1 && (int64_t)n * d >= min_work / nt)
#endif
    for (int j = 0; j < d; j++) {
        const uint8_t *row = (const uint8_t *)w + (size_t)j * stride;
        if (small) {
            vnni_rows(out + j, d, row, packed, n, nt, dt == DT_Q4);
        } else {
            for (int t = 0; t < nt; t++)
                out[(size_t)t * d + j] = packed ? vnni_row(row, packed + t * blocks, n, five)
                                              : m->dot_k[five](row, x + (size_t)t * n, n, five);
        }
    }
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
    if (dt == DT_Q8) {
        dequant_row_q8(x, (const uint8_t *)m->w.tok_emb + (size_t)token * prism_q8_row_bytes(dim), dim);
    } else if (dt == DT_Q4) {
        size_t row_bytes = (size_t)(dim / 32) * 18;
        dequant_row_q4(x, (const uint8_t *)m->w.tok_emb + (size_t)token * row_bytes, dim);
    } else if (dt == DT_Q4_K || dt == DT_Q5_K) {
        int five = dt == DT_Q5_K;
        unpack_k(x, (const uint8_t *)m->w.tok_emb + (size_t)token * k_stride(dim, five), NULL, dim, five);
    } else {
        m->kern->copy(x, m->w.tok_emb + (size_t)token * dim, dim);
    }
}

static void stage_layer_view(Model *m, int l, Weights *lw) {
    int dim = m->dim, hidden = m->hidden, kv_dim = m->kv_dim;
    *lw = m->w;
    if (m->layers) {
        const DenseLayer *layer = &m->layers[l];
        const Matrix *mat = layer->matrix;
        lw->layer_att_norm = layer->attn_norm;
        lw->layer_ffn_norm = layer->ffn_norm;
        lw->wq = mat[0].data;
        lw->wk = mat[PDT_WK - PDT_WQ].data;
        lw->wv = mat[PDT_WV - PDT_WQ].data;
        lw->wo = mat[PDT_WO - PDT_WQ].data;
        lw->w1 = mat[PDT_W1 - PDT_WQ].data;
        lw->w2 = mat[PDT_W2 - PDT_WQ].data;
        lw->w3 = mat[PDT_W3 - PDT_WQ].data;
        for (int i = 0; i < LAYER_MATRICES; i++) lw->dt[PDT_WQ + i] = mat[i].dtype;
    } else {
        lw->layer_att_norm = m->w.rms_att + (size_t)l * dim;
        lw->layer_ffn_norm = m->w.rms_ffn + (size_t)l * dim;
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
            dequant_row_q8(m->vb, (const uint8_t *)m->vcache +
                           ((size_t)l * m->seq_len + t) * prism_q8_row_bytes(kv_dim), kv_dim);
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
            dequant_row_q8(m->kb, (const uint8_t *)m->kcache +
                           ((size_t)l * m->seq_len + t) * prism_q8_row_bytes(kv_dim), kv_dim);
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

static void stage_logits(Model *m) {
    const Weights *w = &m->w;
    if (!m->cls_q8 && w->dt[PDT_WCLS] == DT_F32 && m->vocab >= 1024 && m->dim % 32 == 0) {
        size_t bytes = m->kern->q8_0_bytes(m->dim, m->vocab);
        uint8_t *packed = malloc(bytes);
        if (packed) {
            m->kern->quantize_q8_0(packed, w->wcls, m->dim, m->vocab);
            m->cls_q8 = packed;
            m->host->log(m->host, PRISM_LOG_INFO,
                         "model: packed F32 classifier to Q8_0 (%zu bytes)", bytes);
        }
    }
    const void *weights = m->cls_q8 ? (const void *)m->cls_q8 : w->wcls;
    project(m, m->logits, weights, m->cls_q8 ? DT_Q8 : w->dt[PDT_WCLS],
            &(Input){.x = m->x}, m->dim, m->vocab, 1);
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
        Weights lw;
        stage_layer_view(m, l, &lw);
        Weights *w = &lw;
        k->rmsnorm(xb, x, w->layer_att_norm, dim, m->rms_epsilon);
        Input attn = {.x = xb};
        project(m, m->q, w->wq, w->dt[PDT_WQ], &attn, dim, dim, 1);
        project(m, m->k, w->wk, w->dt[PDT_WK], &attn, dim, kv_dim, 1);
        project(m, m->v, w->wv, w->dt[PDT_WV], &attn, dim, kv_dim, 1);
        k->rope(m->q, m->n_heads, head, pos, m->rope_base);
        k->rope(m->k, m->n_kv, head, pos, m->rope_base);

        stage_kv_store(m, l, pos, m->k, m->v);
        stage_attention(m, l, pos, m->q, xb);
        project(m, xb2, w->wo, w->dt[PDT_WO], &(Input){.x = xb}, dim, dim, 1);
        k->add(x, xb2, dim);

        k->rmsnorm(xb, x, w->layer_ffn_norm, dim, m->rms_epsilon);
        Input ffn = {.x = xb};
        project(m, hb, w->w1, w->dt[PDT_W1], &ffn, dim, hidden, 1);
        project(m, hb2, w->w3, w->dt[PDT_W3], &ffn, dim, hidden, 1);
        k->silu_mul(hb, hb, hb2, hidden);
        project(m, xb, w->w2, w->dt[PDT_W2], &(Input){.x = hb}, hidden, dim, 1);
        k->add(x, xb, dim);
    }
    k->rmsnorm(x, x, m->w.rms_final, dim, m->rms_epsilon);
    stage_logits(m);
    if (pos + 1 > m->kv_filled) m->kv_filled = pos + 1;
    return m->logits;
}

static int batch_reserve(Model *m, int n) {
    if (n <= m->batch_cap) return 0;
    if (n > PREFILL_BATCH_MAX) return -1;
    size_t dim = (size_t)m->dim, hidden = (size_t)m->hidden, kv_dim = (size_t)m->kv_dim;
    if (m->input_blocks) {
        KBlock *buf = realloc(m->k_input, m->input_blocks * n * sizeof(*buf));
        if (!buf) return -1;
        m->k_input = buf;
    }
    free(m->bx);  m->bx = malloc(dim * n * 4);
    free(m->bxn); m->bxn = malloc(dim * n * 4);
    free(m->bqn); m->bqn = malloc(dim * n * 4);
    free(m->bo);  m->bo = malloc(dim * n * 4);
    free(m->bq);  m->bq = malloc(dim * n * 4);
    free(m->bkk); m->bkk = malloc(kv_dim * n * 4);
    free(m->bvv); m->bvv = malloc(kv_dim * n * 4);
    free(m->bh1); m->bh1 = malloc(hidden * n * 4);
    free(m->bh3); m->bh3 = malloc(hidden * n * 4);

    if (!m->kv_q8) {
        free(m->bsc);
        m->bsc = malloc((size_t)n * m->n_heads * m->seq_len * sizeof(float));
    }
    if (!m->bx || !m->bxn || !m->bqn || !m->bo || !m->bq || !m->bkk || !m->bvv ||
        !m->bh1 || !m->bh3 || (!m->kv_q8 && !m->bsc)) {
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

    if (!m->loaded || n < 1 || n > PREFILL_BATCH_MAX || !tokens || !positions || !out_logits) return -1;
    if (m->layers && !m->gguf) return -1;
    if (seq_ids)
        for (int i = 0; i < n; i++)
            if (seq_ids[i] >= 0) return -1;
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
    if (batch_reserve(m, n) != 0) return -1;

    int dim = m->dim, hidden = m->hidden, head = m->head_size, kv_dim = m->kv_dim;

    for (int t = 0; t < n; t++) stage_embedding(m, tokens[t], m->bx + (size_t)t * dim);

    for (int l = 0; l < m->n_layers; l++) {
        Weights lw;
        stage_layer_view(m, l, &lw);
        for (int t = 0; t < n; t++)
            k->rmsnorm(m->bxn + (size_t)t * dim, m->bx + (size_t)t * dim,
                       lw.layer_att_norm, dim, m->rms_epsilon);
        Input attn = {.x = m->bxn};
        project(m, m->bq, lw.wq, lw.dt[PDT_WQ], &attn, dim, dim, n);
        project(m, m->bkk, lw.wk, lw.dt[PDT_WK], &attn, dim, kv_dim, n);
        project(m, m->bvv, lw.wv, lw.dt[PDT_WV], &attn, dim, kv_dim, n);

        int upto[PREFILL_BATCH_MAX];
        for (int t = 0; t < n; t++) {
            int pos = positions[t];
            k->rope(m->bq + (size_t)t * dim, m->n_heads, head, pos, m->rope_base);
            k->rope(m->bkk + (size_t)t * kv_dim, m->n_kv, head, pos, m->rope_base);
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

        project(m, m->bo, lw.wo, lw.dt[PDT_WO], &(Input){.x = m->bqn}, dim, dim, n);
        for (int t = 0; t < n; t++) k->add(m->bx + (size_t)t * dim, m->bo + (size_t)t * dim, dim);

        for (int t = 0; t < n; t++)
            k->rmsnorm(m->bxn + (size_t)t * dim, m->bx + (size_t)t * dim,
                       lw.layer_ffn_norm, dim, m->rms_epsilon);
        Input ffn = {.x = m->bxn};
        project(m, m->bh1, lw.w1, lw.dt[PDT_W1], &ffn, dim, hidden, n);
        project(m, m->bh3, lw.w3, lw.dt[PDT_W3], &ffn, dim, hidden, n);
        for (int t = 0; t < n; t++)
            k->silu_mul(m->bh1 + (size_t)t * hidden, m->bh1 + (size_t)t * hidden,
                        m->bh3 + (size_t)t * hidden, hidden);
        project(m, m->bo, lw.w2, lw.dt[PDT_W2], &(Input){.x = m->bh1}, hidden, dim, n);
        for (int t = 0; t < n; t++) k->add(m->bx + (size_t)t * dim, m->bo + (size_t)t * dim, dim);
    }

    k->rmsnorm(m->x, m->bx + (size_t)(n - 1) * dim, m->w.rms_final, dim, m->rms_epsilon);
    stage_logits(m);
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

static int select_kernels(Model *m) {
    prism_host *h = m->host;
    const char *name = h->cfg(h, "kernels.active", "kernel.auto");
    int automatic = !strcmp(name, "kernel.auto");
    prism_service *wide = automatic ? h->require(h, "?kernel.avx512") : NULL;
    prism_service *avx2 = automatic ? h->require(h, "?kernel.avx2") : NULL;
    if (automatic) {
        if (wide) name = "kernel.avx512";
        else if (avx2) name = "kernel.avx2";
        else if (h->require(h, "?kernel.sse2")) name = "kernel.sse2";
        else name = "kernel.ref";
    }
    prism_service *ks = h->require(h, name);
    if (!ks) return -1;
    m->kern = (prism_kernels *)ks->iface;
    int threads = m->kern->threads;
    int use512 = !strcmp(name, "kernel.avx512");
    m->dot_k[0] = m->dot_k[1] = use512 ? dot_k_avx512 :
        !strcmp(name, "kernel.avx2") ? dot_k_avx2 :
        !strcmp(name, "kernel.sse2") ? dot_k_sse2 : dot_k_ref;

    int vnni = use512 && vnni_supported() && h->cfg_int(h, "kernels.vnni", 1);
    if (wide && avx2) {
        /* Compose a private table: a mixed GGUF can use several widths in one layer. */
        static prism_kernels selected;
        const prism_kernels *narrow = avx2->iface;
        selected = *m->kern;
        selected.dotv_q8_0 = narrow->dotv_q8_0;
        if (threads > 1) {
            selected.dotv_q4_0 = narrow->dotv_q4_0;
            m->dot_k[0] = dot_k_avx2;
        }
        m->kern = &selected;
    }
    if (vnni) {
        int width = m->w.dt[PDT_WCLS] != DT_F32 || (m->vocab >= 1024 && m->dim % 32 == 0)
                        ? m->dim : 0;
        for (int l = 0; l < (m->layers ? m->n_layers : 1); l++) {
            for (int i = PDT_WQ; i <= PDT_W3; i++) {
                int dt = m->layers ? m->layers[l].matrix[i - PDT_WQ].dtype : m->w.dt[i];
                if (dt == DT_F32) continue;
                int n = i == PDT_W2 ? m->hidden : m->dim;
                if (n > width) width = n;
            }
        }
        if (width) {
            m->input_blocks = ((size_t)width + 255) / 256;
            m->k_input = malloc(m->input_blocks * sizeof(KBlock));
            if (!m->k_input) return -1;
        }
    }
    h->log(h, PRISM_LOG_INFO, "model: %s threads=%d Q4_0=%s Q8_0=%s Q4_K=%s Q5_K=%s",
           name, threads, vnni ? "vnni" : wide && avx2 && threads > 1 ? "kernel.avx2" : name,
           vnni ? "vnni" : wide && avx2 ? "kernel.avx2" : name,
           m->k_input ? "vnni" : m->dot_k[0] == dot_k_avx2 ? "kernel.avx2" : name,
           m->k_input ? "vnni" : name);
    return 0;
}

static int mod_start(prism_plugin *self) {
    (void)self;
    prism_host *h = M.host;
    if (!prism_is_active(h, "model.active", "model.llama2c", "model.llama2c")) return 0;
    const char *path = h->cfg(h, "model.path", NULL);
    if (!path) {
        h->log(h, PRISM_LOG_ERROR, "model.llama2c: set model.path to a llama2.c, prism-pack, llama GGUF or .safetensors checkpoint");
        return -1;
    }

    if (model_load_file(&M, path) != 0 || select_kernels(&M) != 0) {
        model_unload(&M);
        return -1;
    }
    if (M.layers && !M.gguf && prism_is_active(h, "tokenizer.active", "tok.bpe", "tok.byte") &&
        h->cfg_int(h, "tokenizer.vocab", 32000) != M.vocab) {
        h->log(h, PRISM_LOG_ERROR, "model: tokenizer.vocab does not match Safetensors vocabulary (%d)", M.vocab);
        model_unload(&M);
        return -1;
    }
    if (M.gguf && prism_is_active(h, "tokenizer.active", "tok.gguf", "tok.byte")) {
        prism_service *ts = h->require(h, "tok.gguf");
        const prism_tok_iface *tok = ts ? ts->iface : NULL;
        if (!tok || !tok->decode(ts->state, M.vocab - 1, NULL) || tok->decode(ts->state, M.vocab, NULL)) {
            h->log(h, PRISM_LOG_ERROR, "model: tok.gguf vocabulary does not match GGUF model vocabulary (%d)", M.vocab);
            model_unload(&M);
            return -1;
        }
    } else if (M.gguf && prism_gguf_str(M.gguf, "tokenizer.ggml.model", NULL) &&
               (prism_is_active(h, "tokenizer.active", "tok.byte", "tok.byte") ||
                prism_is_active(h, "tokenizer.active", "tok.bpe", "tok.byte"))) {
        h->log(h, PRISM_LOG_WARN, "model: GGUF has an embedded tokenizer; select --tokenizer.active tok.gguf for text generation");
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
