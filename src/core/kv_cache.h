#ifndef KV_CACHE_H
#define KV_CACHE_H

#include <stddef.h>

typedef struct kv_cache kv_cache_t;

kv_cache_t *kv_cache_create(prism_host *host, int n_layers, int kv_dim, size_t max_memory);

int kv_cache_lookup(kv_cache_t *c, const int *tokens, int n_tokens,
                    float **k_out, float **v_out, int *n_layers_out, int *kv_dim_out);

int kv_cache_lookup_prefix(kv_cache_t *c, const int *tokens, int n_tokens,
                           float **k_out, float **v_out,
                           int *n_layers_out, int *kv_dim_out,
                           int *entry_tokens_out);

void kv_cache_release_ptr(kv_cache_t *c, const float *k_ptr);

int kv_cache_store(kv_cache_t *c, const int *tokens, int n_tokens,
                   const float *k_data, const float *v_data);

void kv_cache_release(kv_cache_t *c, const int *tokens, int n_tokens);

void kv_cache_stats(kv_cache_t *c, long long *hits, long long *misses,
                    long long *evictions, int *n_pages, size_t *memory);

void kv_cache_free(kv_cache_t *c);

#endif
