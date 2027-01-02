#ifndef PRISM_DENSE_H
#define PRISM_DENSE_H

#include "prism/prism.h"

enum { PDT_TOK = 0, PDT_WQ, PDT_WK, PDT_WV, PDT_WO, PDT_W1, PDT_W2, PDT_W3, PDT_WCLS, PDT_COUNT };
enum { DT_F32, DT_Q8, DT_Q4, DT_Q4_K, DT_Q5_K };
enum { LAYER_MATRICES = PDT_W3 - PDT_WQ + 1 };

typedef struct {
    const float *data;
    float *converted;
    uint8_t dtype;
} Matrix;

typedef struct {
    const float *attn_norm, *ffn_norm;
    Matrix matrix[LAYER_MATRICES];
} DenseLayer;

typedef struct {
    const float *tok_emb, *rms_att, *wq, *wk, *wv, *wo;
    const float *rms_ffn, *w1, *w2, *w3, *rms_final, *wcls;
    uint8_t dt[PDT_COUNT];

    const float *layer_att_norm, *layer_ffn_norm;
} Weights;

typedef struct {
    prism_host *host;
    prism_kernels *kern;
    float (*dot_k[2])(const uint8_t *, const float *, int, int);
    struct KBlock *k_input;
    size_t input_blocks;
    prism_model_meta meta;
    Weights w;
    float *x, *xb, *xb2, *hb, *hb2, *q, *k, *v, *att, *logits;
    float *kcache, *vcache;
    size_t kcache_bytes;
    float *kb, *vb;
    int kv_q8;
    uint8_t *cls_q8;
    int kv_filled;

    float *bx, *bxn, *bqn, *bo, *bq, *bkk, *bvv, *bh1, *bh3, *bsc;
    int batch_cap;
    float rope_base, rms_epsilon;
    Matrix embedding, output;
    prism_gguf *gguf;
    DenseLayer *layers;
    float *norms;
    void *map;
    size_t map_size;
    int dim, hidden, n_layers, n_heads, n_kv, seq_len, head_size, kv_dim, kv_mul, vocab;
    int loaded;
} Model;

int load_safetensors(Model *m, const char *path);

#endif
