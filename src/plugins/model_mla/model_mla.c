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

#define MSLA_MAGIC 0x314D4C41u

typedef struct {
    prism_host *host;
    prism_kernels *kern;
    prism_model_meta meta;
    const float *tok_emb, *rms_att, *wq, *wdkv, *rms_kv, *wkr, *wuk, *wuv, *wo;
    const float *rms_ffn, *w1, *w2, *w3, *rms_final, *wcls;
    float *x, *xb, *xb2, *hb, *hb2;
    float *q;
    float *ckv;
    float *kpe;
    float *kn;
    float *vv;
    float *aout;
    float *att;
    float *logits;
    float *lcache;
    void *map;
    size_t map_size;
    int dim, n_heads, head_nope, rope_dim, kv_lora, hidden, n_layers, vocab, seq;
    int loaded;
} Mla;

static Mla M;

static void mla_reset(void *st);
static const prism_model_meta *mla_meta(void *st) { return &((Mla *)st)->meta; }

static void mla_unload_int(Mla *m) {
    free(m->x); free(m->xb); free(m->xb2); free(m->hb); free(m->hb2);
    free(m->q); free(m->ckv); free(m->kpe); free(m->kn); free(m->vv);
    free(m->aout); free(m->att); free(m->logits); free(m->lcache);
    if (m->map) munmap(m->map, m->map_size);
    m->x = m->xb = m->xb2 = m->hb = m->hb2 = NULL;
    m->q = m->ckv = m->kpe = m->kn = m->vv = NULL;
    m->aout = m->att = m->logits = m->lcache = NULL;
    m->map = NULL; m->map_size = 0; m->loaded = 0;
}

static int mla_finish(Mla *m) {
    prism_host *h = m->host;
    int dim = m->dim;
    m->meta = (prism_model_meta){
        .arch = "mla", .vocab_size = m->vocab, .dim = dim, .hidden_dim = m->hidden,
        .n_layers = m->n_layers, .n_heads = m->n_heads, .n_kv_heads = m->n_heads,
        .seq_len = m->seq, .shared_classifier = 0,
    };
    int hn = m->head_nope, rd = m->rope_dim, kv = m->kv_lora;
    m->x = malloc(dim * 4); m->xb = malloc(dim * 4); m->xb2 = malloc(dim * 4);
    m->hb = malloc(m->hidden * 4); m->hb2 = malloc(m->hidden * 4);
    m->q = malloc((size_t)m->n_heads * (hn + rd) * 4);
    m->ckv = malloc(kv * 4); m->kpe = malloc(rd * 4);
    m->kn = malloc(hn * 4); m->vv = malloc(hn * 4);
    m->aout = malloc((size_t)m->n_heads * hn * 4);
    m->att = malloc((size_t)m->seq * 4);
    m->logits = malloc((size_t)m->vocab * 4);
    m->lcache = malloc((size_t)m->n_layers * m->seq * (kv + rd) * 4);
    if (!m->x || !m->xb || !m->xb2 || !m->hb || !m->hb2 || !m->q || !m->ckv || !m->kpe ||
        !m->kn || !m->vv || !m->aout || !m->att || !m->logits || !m->lcache) {
        h->log(h, PRISM_LOG_ERROR, "model.mla: out of memory");
        mla_unload_int(m);
        return -1;
    }
    m->loaded = 1;
    mla_reset(m);
    h->log(h, PRISM_LOG_INFO,
           "model: mla arch dim=%d layers=%d heads=%d head_nope=%d rope=%d kv_lora=%d "
           "(latent cache %d floats/token vs %d for MHA)",
           dim, m->n_layers, m->n_heads, hn, rd, kv, kv + rd, 2 * m->n_heads * hn);
    return 0;
}

static int mla_load(Mla *m, const char *path) {
    prism_host *h = m->host;
    FILE *f = fopen(path, "rb");
    if (!f) { h->log(h, PRISM_LOG_ERROR, "model.mla: cannot open %s", path); return -1; }
    int32_t hdr[11];
    if (fread(hdr, 4, 11, f) != 11 || hdr[0] != (int32_t)MSLA_MAGIC) {
        h->log(h, PRISM_LOG_ERROR, "model.mla: %s: bad magic/header", path);
        fclose(f);
        return -1;
    }
    fclose(f);
    int dim = hdr[2], nh = hdr[3], hn = hdr[4], rd = hdr[5], kv = hdr[6];
    int hidden = hdr[7], nl = hdr[8], vocab = hdr[9], seq = hdr[10];
    if (dim <= 0 || nh <= 0 || hn <= 0 || rd <= 0 || kv <= 0 || hidden <= 0 || nl <= 0 ||
        vocab <= 0 || seq <= 0) {
        h->log(h, PRISM_LOG_ERROR, "model.mla: %s: invalid hyperparams", path);
        return -1;
    }

    long long L = nl, H = nh;
    size_t total = 11 * 4;
    total += 4ULL * ((long long)vocab * dim + L * dim + L * H * (hn + rd) * dim
                   + L * kv * dim + L * kv + L * rd * dim + 2LL * L * H * hn * kv
                   + L * (long long)dim * H * hn + L * dim + L * hidden * dim
                   + 2LL * L * dim * hidden + dim + (long long)vocab * dim);
    int fd = open(path, O_RDONLY);
    if (fd < 0) { h->log(h, PRISM_LOG_ERROR, "model.mla: cannot open %s", path); return -1; }
    m->map = mmap(NULL, total, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m->map == MAP_FAILED) { m->map = NULL; h->log(h, PRISM_LOG_ERROR, "model.mla: mmap failed"); return -1; }
    m->map_size = total;

    const float *p = (const float *)((const char *)m->map + 11 * 4);
    m->tok_emb = p;   p += (long long)vocab * dim;
    m->rms_att = p;   p += L * dim;
    m->wq = p;        p += L * H * (hn + rd) * dim;
    m->wdkv = p;      p += L * kv * dim;
    m->rms_kv = p;    p += L * kv;
    m->wkr = p;       p += L * rd * dim;
    m->wuk = p;       p += L * H * hn * kv;
    m->wuv = p;       p += L * H * hn * kv;
    m->wo = p;        p += L * (long long)dim * H * hn;
    m->rms_ffn = p;   p += L * dim;
    m->w1 = p;        p += L * (long long)hidden * dim;
    m->w2 = p;        p += L * dim * (long long)hidden;
    m->w3 = p;        p += L * (long long)hidden * dim;
    m->rms_final = p; p += dim;
    m->wcls = p;

    m->dim = dim; m->n_heads = nh; m->head_nope = hn; m->rope_dim = rd;
    m->kv_lora = kv; m->hidden = hidden; m->n_layers = nl; m->vocab = vocab; m->seq = seq;
    return mla_finish(m);
}

static void mla_reset(void *st) {
    Mla *m = st;
    if (m->lcache)
        memset(m->lcache, 0, (size_t)m->n_layers * m->seq * (m->kv_lora + m->rope_dim) * 4);
}

static const float *mla_forward(void *st, int token, int pos) {
    Mla *m = st;
    prism_host *h = m->host;
    prism_kernels *k = m->kern;
    if (!m->loaded) { h->log(h, PRISM_LOG_ERROR, "model.mla: not loaded"); return NULL; }
    if (token < 0 || token >= m->vocab || pos < 0 || pos >= m->seq) {
        h->log(h, PRISM_LOG_ERROR, "model.mla: token %d pos %d out of range", token, pos);
        return NULL;
    }
    int dim = m->dim, hn = m->head_nope, rd = m->rope_dim, kv = m->kv_lora;
    int H = m->n_heads, hid = m->hidden;
    float *x = m->x, *xb = m->xb, *xb2 = m->xb2, *hb = m->hb, *hb2 = m->hb2;
    size_t lat = (size_t)kv + rd;

    k->copy(x, m->tok_emb + (size_t)token * dim, dim);

    for (int l = 0; l < m->n_layers; l++) {
        k->rmsnorm(xb, x, m->rms_att + (size_t)l * dim, dim, 1e-5f);

        k->dotv_f32(m->q, m->wq + (size_t)l * H * (hn + rd) * dim, xb, dim, H * (hn + rd));
        for (int hq = 0; hq < H; hq++)
            k->rope(m->q + (size_t)hq * (hn + rd) + hn, 1, rd, pos, 10000.0f);

        k->dotv_f32(m->ckv, m->wdkv + (size_t)l * kv * dim, xb, dim, kv);
        k->rmsnorm(m->ckv, m->ckv, m->rms_kv + (size_t)l * kv, kv, 1e-5f);
        k->dotv_f32(m->kpe, m->wkr + (size_t)l * rd * dim, xb, dim, rd);
        k->rope(m->kpe, 1, rd, pos, 10000.0f);

        float *slot = m->lcache + ((size_t)l * m->seq + pos) * lat;
        memcpy(slot, m->ckv, (size_t)kv * 4);
        memcpy(slot + kv, m->kpe, (size_t)rd * 4);

        int offset = pos + 1;
        for (int hq = 0; hq < H; hq++) {
            const float *q_nope = m->q + (size_t)hq * (hn + rd);
            const float *q_pe = q_nope + hn;
            const float *wuk_h = m->wuk + ((size_t)l * H + hq) * hn * kv;
            const float *wuv_h = m->wuv + ((size_t)l * H + hq) * hn * kv;
            float *att = m->att;
            for (int t = 0; t < offset; t++) {
                const float *ct = m->lcache + ((size_t)l * m->seq + t) * lat;
                k->dotv_f32(m->kn, wuk_h, ct, kv, hn);
                att[t] = (k->dot_f32(q_nope, m->kn, hn) +
                          k->dot_f32(q_pe, ct + kv, rd)) / sqrtf((float)hn);
            }
            k->softmax(att, offset);
            memset(m->aout + (size_t)hq * hn, 0, (size_t)hn * 4);
            for (int t = 0; t < offset; t++) {
                const float *ct = m->lcache + ((size_t)l * m->seq + t) * lat;
                k->dotv_f32(m->vv, wuv_h, ct, kv, hn);
                float a = att[t];
                for (int i = 0; i < hn; i++) m->aout[(size_t)hq * hn + i] += a * m->vv[i];
            }
        }
        k->dotv_f32(xb2, m->wo + (size_t)l * dim * H * hn, m->aout, H * hn, dim);
        k->add(x, xb2, dim);

        k->rmsnorm(xb, x, m->rms_ffn + (size_t)l * dim, dim, 1e-5f);
        k->dotv_f32(hb, m->w1 + (size_t)l * hid * dim, xb, dim, hid);
        k->dotv_f32(hb2, m->w3 + (size_t)l * hid * dim, xb, dim, hid);
        k->silu_mul(hb, hb, hb2, hid);
        k->dotv_f32(xb, m->w2 + (size_t)l * dim * hid, hb, hid, dim);
        k->add(x, xb, dim);
    }
    k->rmsnorm(x, x, m->rms_final, dim, 1e-5f);
    k->dotv_f32(m->logits, m->wcls, x, dim, m->vocab);
    return m->logits;
}

static const prism_model_iface IFACE = {
    .abi = PRISM_ABI,
    .meta = mla_meta,
    .forward = mla_forward,
    .reset = mla_reset,
    .unload = NULL,
};

static int mla_init(prism_plugin *self, prism_host *host) {
    (void)self;
    memset(&M, 0, sizeof M);
    M.host = host;
    return host->provide(host, "model.mla", &IFACE, &M);
}

static int mla_start(prism_plugin *self) {
    (void)self;
    prism_host *h = M.host;
    prism_service *ks = h->require(h, h->cfg(h, "kernels.active", "kernel.ref"));
    if (!ks) return -1;
    M.kern = (prism_kernels *)ks->iface;
    int active = prism_is_active(h, "model.active", "model.mla", "model.llama2c");
    const char *path = h->cfg(h, "model.path", NULL);
    if (!path) {
        if (!active) return 0;
        h->log(h, PRISM_LOG_ERROR, "model.mla: config 'model.path' is not set (trunk file)");
        return -1;
    }

    int magic_ok = 1;
    FILE *mf = fopen(path, "rb");
    if (mf) {
        uint32_t mg = 0;
        if (fread(&mg, 4, 1, mf) == 1) magic_ok = (mg == MSLA_MAGIC);
        fclose(mf);
    }
    if (!magic_ok) {
        if (!active) {
            h->log(h, PRISM_LOG_INFO, "model.mla: %s is not an MLA trunk — declining (model.active=%s)",
                   path, h->cfg(h, "model.active", "model.llama2c"));
            return 0;
        }
        h->log(h, PRISM_LOG_ERROR, "model.mla: %s: bad magic/header", path);
        return -1;
    }
    return mla_load(&M, path);
}

static void mla_stop(prism_plugin *self) {
    (void)self;
    if (M.loaded) mla_unload_int(&M);
}

const prism_plugin *prism_plugin__model_mla(void) {
    static prism_plugin p = {
        .abi = PRISM_ABI, .name = "model.mla", .version = "0.1.0",
        .layer = PRISM_LAYER_MODEL, .priority = 120,
        .init = mla_init, .start = mla_start, .stop = mla_stop,
    };
    return &p;
}
