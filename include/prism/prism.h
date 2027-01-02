#ifndef PRISM_H
#define PRISM_H

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PRISM_ABI 1u

typedef struct { char *key; char *val; } prism_kv;

typedef struct prism_config {
    prism_kv *items;
    size_t n, cap;
} prism_config;

void        prism_cfg_set(prism_config *c, const char *key, const char *val);
const char *prism_cfg_get(const prism_config *c, const char *key, const char *def);
long        prism_cfg_int(const prism_config *c, const char *key, long def);
double      prism_cfg_num(const prism_config *c, const char *key, double def);
void        prism_cfg_free(prism_config *c);

typedef struct prism_event { const char *topic; void *data; } prism_event;
typedef void (*prism_event_fn)(void *ud, const prism_event *ev);

typedef struct prism_token_evt { int token; const char *piece; int piece_len; int pos; } prism_token_evt;

typedef struct prism_service { const void *iface; void *state; } prism_service;

enum { PRISM_LOG_DEBUG = 0, PRISM_LOG_INFO = 1, PRISM_LOG_WARN = 2, PRISM_LOG_ERROR = 3 };

typedef struct prism_host prism_host;

struct prism_host {
    uint32_t host_abi;
    void *ud;

    void (*log)(prism_host *h, int level, const char *fmt, ...);
    const char *(*cfg)(prism_host *h, const char *key, const char *def);
    long (*cfg_int)(prism_host *h, const char *key, long def);
    double (*cfg_num)(prism_host *h, const char *key, double def);
    int (*provide)(prism_host *h, const char *service, const void *iface, void *state);
    /* Prefix optional service names with '?' to probe without an error log. */
    prism_service *(*require)(prism_host *h, const char *service);
    int (*on)(prism_host *h, const char *topic, prism_event_fn fn, void *ud);
    void (*emit)(prism_host *h, const char *topic, void *data);
    long (*now_ms)(prism_host *h);
};

static inline int prism_is_active(prism_host *h, const char *key,
                                  const char *name, const char *deflt) {
    const char *v = h->cfg(h, key, deflt);
    return v && strcmp(v, name) == 0;
}

enum {
    PRISM_LAYER_PLATFORM  = 0,
    PRISM_LAYER_KERNEL    = 10,
    PRISM_LAYER_TOKENIZER = 20,
    PRISM_LAYER_MODEL     = 30,
    PRISM_LAYER_SAMPLER   = 40,
    PRISM_LAYER_LOOP      = 50,
    PRISM_LAYER_IO        = 60
};

typedef struct prism_plugin {
    uint32_t    abi;
    const char *name;
    const char *version;
    int         layer;
    int         priority;
    const char *requires;
    int       (*init)(struct prism_plugin *self, prism_host *host);
    int       (*start)(struct prism_plugin *self);
    /* Called once per successful init, even if start was skipped or failed. */
    void      (*stop)(struct prism_plugin *self);
    void       *state;
} prism_plugin;

typedef const prism_plugin *(*prism_plugin_entry)(void);

typedef struct prism_kernels {
    uint32_t abi;
    int threads;

    void (*dotv_f32)(float *out, const float *w, const float *x, int n, int d);
    void (*dotv_q8_0)(float *out, const void *w, const float *x, int n, int d);
    void (*dotv_q4_0)(float *out, const void *w, const float *x, int n, int d);
    void (*quantize_q8_0)(void *dst, const float *src, int n, int d);
    void (*quantize_q4_0)(void *dst, const float *src, int n, int d);
    size_t (*q8_0_bytes)(int n, int d);
    size_t (*q4_0_bytes)(int n, int d);

    void (*rmsnorm)(float *out, const float *x, const float *w, int n, float eps);
    void (*softmax)(float *x, int n);
    void (*rope)(float *vec, int n_heads, int head_dim, int pos, float theta);
    void (*silu_mul)(float *out, const float *g, const float *u, int n);
    void (*add)(float *a, const float *b, int n);
    void (*copy)(float *dst, const float *src, int n);
    float (*dot_f32)(const float *a, const float *b, int n);

    void (*dotv_mxfp4)(float *out, const void *w, const float *x, int n, int d);
    void (*quantize_mxfp4)(void *dst, const float *src, int n, int d);
    size_t (*mxfp4_bytes)(int n, int d);
} prism_kernels;

typedef struct prism_model_meta {
    const char *arch;
    int vocab_size, dim, hidden_dim, n_layers, n_heads, n_kv_heads, seq_len, shared_classifier;
} prism_model_meta;

typedef struct prism_model_iface {
    uint32_t abi;
    const prism_model_meta *(*meta)(void *st);
    const float *(*forward)(void *st, int token, int pos);
    void (*reset)(void *st);
    void (*unload)(void *st);
} prism_model_iface;

typedef struct prism_model_iface_v2 {
    uint32_t abi;
    const prism_model_meta *(*meta)(void *st);
    const float *(*forward)(void *st, int token, int pos);
    void (*reset)(void *st);
    void (*unload)(void *st);

    int (*forward_batch)(void *st, const int *tokens, const int *positions,
                         const int *seq_ids, int n, float *out_logits);
} prism_model_iface_v2;

typedef struct prism_model_kv_iface {
    uint32_t abi;
    int (*kv_layers)(void *st, int *n_layers, int *kv_dim);
    int (*kv_store)(void *st, int layer, void *dst, size_t bytes);
    int (*kv_load)(void *st, int layer, const void *src, size_t bytes);
    int (*kv_positions)(void *st, int *pos_out);
    int (*kv_set_positions)(void *st, int pos);
} prism_model_kv_iface;

typedef struct prism_tok_iface {
    uint32_t abi;
    int (*encode)(void *st, const char *text, int *out, int max);
    const char *(*decode)(void *st, int token, int *len);
    int (*bos)(void *st);
    int (*eos)(void *st);
} prism_tok_iface;

typedef struct prism_sampler_iface {
    uint32_t abi;
    int (*sample)(void *st, const float *logits, int n);
    void (*set_params)(void *st, double temperature, double top_p, int top_k,
                       long seed);
} prism_sampler_iface;

typedef struct prism_loop_iface {
    uint32_t abi;
    int (*generate)(void *st, const char *prompt, int max_new);
} prism_loop_iface;

typedef struct prism_io_iface {
    uint32_t abi;
    int (*run)(void *st, const char *prompt);
} prism_io_iface;

typedef struct prism_bench_evt {
    int rep, reps, tokens;
    long long ms;
    double tps;
} prism_bench_evt;

typedef struct prism_bench_iface {
    uint32_t abi;
    int (*run)(void *st);
} prism_bench_iface;

float    prism_f16_to_f32(uint16_t h);
uint16_t prism_f32_to_f16(float f);

size_t prism_mxfp4_bytes(int n, int d);
void   prism_quantize_mxfp4(void *dst, const float *src, int n, int d);
void   prism_dotv_mxfp4(float *out, const void *w, const float *x, int n, int d);

void attention_scores(const float *q, const float *k, float *scores,
                      int seq_len, int head_size, int n_heads, int n_kv);

void attention_weighted_sum(const float *scores, const float *v, float *out,
                            int seq_len, int head_size, int n_heads, int n_kv);

void attention_fused(const float *q, const float *k, const float *v, float *out,
                     int seq_len, int head_size, int n_heads, int n_kv);

void kv_cache_update(float *kcache, float *vcache, const float *k, const float *v,
                     int layer, int pos, int seq_len, int kv_dim, int kv_q8);

void kv_cache_dequant(const char *cache, float *out, int pos, int kv_dim);

void dequant_row(float *dst, const void *src, int type, int n);

void matmul_blocked(const float *A, const float *B, float *C, int M, int N, int K);
void matvec_cache_optimized(const float *W, const float *x, float *out, int n, int d);
void attention_cache_blocked(const float *Q, const float *K, const float *V,
                              float *out, int seq_len, int head_size,
                              int n_heads, int n_kv);

typedef struct prism_llama2c_info {
    int version, dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len;
    int shared_classifier, has_freq_cis;
    size_t data_offset;
    long long n_weight_floats;
} prism_llama2c_info;

int prism_llama2c_scan(prism_host *h, const char *path, prism_llama2c_info *out);

#define PRISM_PACK_MAGIC 0x4D535250u

#define PRISM_PACK_MAX_TENSORS 12
typedef struct prism_pack_tensor {
    const char *name;
    long long n;
    long long d;
    long long nelem;
    int q8_ok;
} prism_pack_tensor;

int prism_pack_tensor_list(const prism_llama2c_info *li, prism_pack_tensor *out, int *n_out);
size_t prism_q8_row_bytes(long long n);

int prism_pack_quantize_q8(prism_host *h, const char *in_path, const char *out_path);

#define PRISM_GGUF_MAGIC 0x46554747u
enum { PRISM_GGUF_T_F32 = 0, PRISM_GGUF_T_F16 = 1, PRISM_GGUF_T_Q4_0 = 2,
       PRISM_GGUF_T_Q4_1 = 3, PRISM_GGUF_T_Q5_0 = 6, PRISM_GGUF_T_Q5_1 = 7,
       PRISM_GGUF_T_Q8_0 = 8, PRISM_GGUF_T_Q4_K = 12, PRISM_GGUF_T_Q5_K = 13,
       PRISM_GGUF_T_Q6_K = 14,
       PRISM_GGUF_T_BF16 = 30 };

typedef struct prism_gguf prism_gguf;

int prism_gguf_open(prism_host *h, const char *path, prism_gguf **out);
int prism_gguf_v1(const prism_gguf *g);
/* Typed scalar reads: 0 on success, 1 if absent, -1 for the wrong scalar type. */
int prism_gguf_get_i64(prism_gguf *g, const char *key, long long *out);
int prism_gguf_get_bool(prism_gguf *g, const char *key, int *out);
int prism_gguf_get_f64(prism_gguf *g, const char *key, double *out);
int prism_gguf_get_str(prism_gguf *g, const char *key, const char **out);
long long prism_gguf_i64(prism_gguf *g, const char *key, long long def);
const char *prism_gguf_str(prism_gguf *g, const char *key, const char *def);

typedef struct {
    const void *data;
    int type, rank;
    long long ne[4];
    size_t bytes;
} prism_gguf_tensor_info;

/* 0 on success, 1 for an absent tensor, -1 for invalid storage, -2 for unknown dtype. */
int prism_gguf_tensor_get(prism_gguf *g, const char *name, prism_gguf_tensor_info *out);
int prism_gguf_tensor_count(const prism_gguf *g);
long long prism_gguf_tensor_bytes(int type, long long nelem);

int prism_gguf_tensor(prism_gguf *g, const char *name, const void **data,
                      int *type, long long *ne0, long long *ne1);

int prism_gguf_array(prism_gguf *g, const char *key, int *elem_type,
                     long long *count, const void **payload);

const char *prism_gguf_str_at_v(const void *payload, long long idx, int *len, int v1_u32);
const char *prism_gguf_str_at(const void *payload, long long idx, int *len);

double prism_gguf_num_at(const void *payload, int elem_type, long long idx);
void prism_gguf_close(prism_gguf *g);

typedef struct prism_expert_stats {
    long long hits, misses, evictions, prefetches;
    long long bytes_loaded;
    size_t peak_bytes;
} prism_expert_stats;

typedef struct prism_expert_cache prism_expert_cache;

prism_expert_cache *prism_expert_cache_new(prism_host *h, const char *store_path, size_t budget);
long long prism_expert_cache_count(prism_expert_cache *c);

const void *prism_expert_cache_fetch(prism_expert_cache *c, int expert_id, size_t *bytes);
void prism_expert_cache_release(prism_expert_cache *c, int expert_id);

const prism_expert_stats *prism_expert_cache_stats(prism_expert_cache *c);

void prism_expert_cache_prefetch(prism_expert_cache *c, int expert_id);

void prism_expert_cache_prefetch_predictive(prism_expert_cache *c, int current_expert);

void prism_expert_cache_free(prism_expert_cache *c);

typedef struct kv_cache kv_cache_t;

kv_cache_t *kv_cache_create(prism_host *host, int n_layers, int kv_dim, size_t max_memory);

int kv_cache_lookup(kv_cache_t *c, const int *tokens, int n_tokens,
                    float **k_out, float **v_out, int *n_layers_out, int *kv_dim_out);

int kv_cache_store(kv_cache_t *c, const int *tokens, int n_tokens,
                   const float *k_data, const float *v_data);

int kv_cache_lookup_prefix(kv_cache_t *c, const int *tokens, int n_tokens,
                           float **k_out, float **v_out,
                           int *n_layers_out, int *kv_dim_out,
                           int *entry_tokens_out);

void kv_cache_release_ptr(kv_cache_t *c, const float *k_ptr);

void kv_cache_release(kv_cache_t *c, const int *tokens, int n_tokens);

void kv_cache_stats(kv_cache_t *c, long long *hits, long long *misses,
                    long long *evictions, int *n_pages, size_t *memory);

void kv_cache_free(kv_cache_t *c);

typedef struct prism_runtime prism_runtime;

#define PRISM_BOOT_NO_START 1u

prism_runtime *prism_boot(int argc, char **argv);
prism_runtime *prism_boot_ex(int argc, char **argv, unsigned flags);

prism_runtime *prism_boot_with_config(int argc, char **argv, unsigned flags,
                                      const prism_config *extra);

prism_config *prism_config_new(void);
void prism_config_load_file(prism_config *c, const char *path);

int prism_pipeline_prepare(prism_host *h, prism_config *pc);
int prism_pipeline_run(prism_host *h);

void           prism_shutdown(prism_runtime *rt);
prism_host    *prism_runtime_host(prism_runtime *rt);
void           prism_runtime_dump(prism_runtime *rt, FILE *out);

#ifdef __cplusplus
}
#endif
#endif
