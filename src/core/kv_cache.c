#define _GNU_SOURCE
#include "prism/prism.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KV_PAGE_TOKENS 32

static uint64_t fnv1a_hash(const void *data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    const unsigned char *p = data;
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

typedef struct kv_page kv_page_t;
typedef struct kv_cache kv_cache_t;

struct kv_page {
    uint64_t content_hash;
    int *tokens;
    int n_tokens;
    float *k_data;
    float *v_data;
    int n_layers;
    int kv_dim;
    int page_tokens;
    uint32_t ref_count;
    uint32_t last_used;
    kv_page_t *lru_prev, *lru_next;
    kv_page_t *ht_next;
};

struct kv_cache {
    prism_host *host;
    pthread_mutex_t lock;

    size_t max_memory;
    size_t current_memory;
    int enabled;
    int n_layers;
    int kv_dim;

    kv_page_t **pages;
    int n_pages, page_cap;
    int page_tokens;

    kv_page_t **ht;
    int ht_size;
    int ht_mask;

    kv_page_t *lru_head, *lru_tail;

    uint32_t clock;

    struct {
        long long hits, misses, evictions;
        long long prefix_hits;
        long long tokens_saved;
    } stats;
};

static kv_page_t *page_create(kv_cache_t *c, const int *tokens, int n_tokens,
                               const float *k_data, const float *v_data,
                               uint64_t hash) {
    kv_page_t *p = calloc(1, sizeof(*p));
    if (!p) return NULL;

    p->content_hash = hash;
    p->n_layers = c->n_layers;
    p->kv_dim = c->kv_dim;
    p->page_tokens = n_tokens;

    p->tokens = malloc((size_t)n_tokens * sizeof(int));
    if (!p->tokens) {
        free(p);
        return NULL;
    }
    memcpy(p->tokens, tokens, (size_t)n_tokens * sizeof(int));
    p->n_tokens = n_tokens;

    size_t data_size = (size_t)c->n_layers * n_tokens * c->kv_dim * sizeof(float);
    p->k_data = malloc(data_size);
    p->v_data = malloc(data_size);
    if (!p->k_data || !p->v_data) {
        free(p->tokens);
        free(p->k_data);
        free(p->v_data);
        free(p);
        return NULL;
    }

    memcpy(p->k_data, k_data, data_size);
    memcpy(p->v_data, v_data, data_size);

    p->ref_count = 0;
    p->last_used = ++c->clock;

    return p;
}

static void page_destroy(kv_page_t *p) {
    if (!p) return;
    free(p->tokens);
    free(p->k_data);
    free(p->v_data);
    free(p);
}

static int page_matches(const kv_page_t *p, const int *tokens, int n_tokens) {
    if (p->n_tokens != n_tokens) return 0;
    return memcmp(p->tokens, tokens, (size_t)n_tokens * sizeof(int)) == 0;
}

static int page_common_prefix(const kv_page_t *p, const int *tokens, int n_tokens) {
    int lim = p->n_tokens < n_tokens ? p->n_tokens : n_tokens;
    int h = 0;
    while (h < lim && p->tokens[h] == tokens[h]) h++;
    return h;
}

static int ht_lookup(kv_cache_t *c, uint64_t hash, kv_page_t ***out_prev) {
    int bucket = (int)(hash & (uint64_t)c->ht_mask);
    kv_page_t **pp = &c->ht[bucket];
    while (*pp) {
        if ((*pp)->content_hash == hash) {
            *out_prev = pp;
            return 1;
        }
        pp = &(*pp)->ht_next;
    }
    *out_prev = pp;
    return 0;
}

static void ht_insert(kv_cache_t *c, kv_page_t *p) {
    int bucket = (int)(p->content_hash & (uint64_t)c->ht_mask);
    p->ht_next = c->ht[bucket];
    c->ht[bucket] = p;
}

static void ht_remove(kv_cache_t *c, kv_page_t *p) {
    int bucket = (int)(p->content_hash & (uint64_t)c->ht_mask);
    kv_page_t **pp = &c->ht[bucket];
    while (*pp) {
        if (*pp == p) {
            *pp = p->ht_next;
            return;
        }
        pp = &(*pp)->ht_next;
    }
}

static void lru_remove(kv_cache_t *c, kv_page_t *p) {
    if (p->lru_prev) {
        p->lru_prev->lru_next = p->lru_next;
    } else {
        c->lru_head = p->lru_next;
    }
    if (p->lru_next) {
        p->lru_next->lru_prev = p->lru_prev;
    } else {
        c->lru_tail = p->lru_prev;
    }
    p->lru_prev = p->lru_next = NULL;
}

static void lru_push_front(kv_cache_t *c, kv_page_t *p) {
    p->lru_next = c->lru_head;
    p->lru_prev = NULL;
    if (c->lru_head) c->lru_head->lru_prev = p;
    c->lru_head = p;
    if (!c->lru_tail) c->lru_tail = p;
}

static void lru_touch(kv_cache_t *c, kv_page_t *p) {
    lru_remove(c, p);
    lru_push_front(c, p);
}

static void evict_lru(kv_cache_t *c) {
    while (c->current_memory > c->max_memory) {
        kv_page_t *victim = c->lru_tail;
        while (victim && victim->ref_count > 0)
            victim = victim->lru_prev;
        if (!victim) break;

        ht_remove(c, victim);
        lru_remove(c, victim);
        size_t page_mem = (size_t)victim->n_layers * victim->page_tokens *
                          victim->kv_dim * sizeof(float) * 2;
        c->current_memory -= page_mem;
        c->n_pages--;
        c->stats.evictions++;

        page_destroy(victim);

        if (c->host) {
            c->host->emit(c->host, "cache.kv.evict", NULL);
        }
    }
}

static int evict_for(kv_cache_t *c, size_t need) {
    if (need > c->max_memory) return -1;
    while (c->current_memory + need > c->max_memory) {
        size_t before = c->current_memory;

        kv_page_t *victim = c->lru_tail;
        while (victim && victim->ref_count > 0)
            victim = victim->lru_prev;
        if (!victim) return -1;
        ht_remove(c, victim);
        lru_remove(c, victim);
        size_t victim_mem = (size_t)victim->n_layers * victim->page_tokens *
                            victim->kv_dim * sizeof(float) * 2;
        c->current_memory -= victim_mem;
        c->n_pages--;
        c->stats.evictions++;
        page_destroy(victim);
        if (c->host) c->host->emit(c->host, "cache.kv.evict", NULL);
        if (c->current_memory >= before) break;
    }
    return 0;
}

kv_cache_t *kv_cache_create(prism_host *host, int n_layers, int kv_dim, size_t max_memory) {
    kv_cache_t *c = calloc(1, sizeof(*c));
    if (!c) return NULL;

    c->host = host;
    c->enabled = 1;
    c->n_layers = n_layers;
    c->kv_dim = kv_dim;
    c->page_tokens = KV_PAGE_TOKENS;
    c->max_memory = max_memory ? max_memory : 100 * 1024 * 1024;

    c->ht_size = 1024;
    c->ht_mask = c->ht_size - 1;
    c->ht = calloc((size_t)c->ht_size, sizeof(kv_page_t *));
    if (!c->ht) {
        free(c);
        return NULL;
    }

    pthread_mutex_init(&c->lock, NULL);

    if (host) {
        host->log(host, PRISM_LOG_INFO,
                  "kv-cache: %d layers, kv_dim=%d, budget=%zu MB",
                  n_layers, kv_dim, c->max_memory / (1024 * 1024));
    }

    return c;
}

int kv_cache_lookup(kv_cache_t *c, const int *tokens, int n_tokens,
                    float **k_out, float **v_out, int *n_layers_out, int *kv_dim_out) {
    if (!c || !c->enabled || n_tokens == 0 || !tokens) return -1;

    pthread_mutex_lock(&c->lock);

    uint64_t hash = fnv1a_hash(tokens, (size_t)n_tokens * sizeof(int));

    kv_page_t **prev = NULL;
    if (ht_lookup(c, hash, &prev)) {
        for (kv_page_t *p = *prev; p; p = p->ht_next) {
            if (p->content_hash != hash) continue;
            if (!page_matches(p, tokens, n_tokens)) continue;
            p->ref_count++;
            p->last_used = ++c->clock;
            lru_touch(c, p);

            *k_out = p->k_data;
            *v_out = p->v_data;
            *n_layers_out = p->n_layers;
            *kv_dim_out = p->kv_dim;

            c->stats.hits++;
            c->stats.tokens_saved += n_tokens;

            if (c->host) c->host->emit(c->host, "cache.kv.hit", NULL);

            pthread_mutex_unlock(&c->lock);
            return p->page_tokens;
        }
    }

    c->stats.misses++;
    if (c->host) c->host->emit(c->host, "cache.kv.miss", NULL);

    pthread_mutex_unlock(&c->lock);
    return -1;
}

int kv_cache_lookup_prefix(kv_cache_t *c, const int *tokens, int n_tokens,
                           float **k_out, float **v_out,
                           int *n_layers_out, int *kv_dim_out,
                           int *entry_tokens_out) {
    if (!c || !c->enabled || n_tokens <= 0 || !tokens) return 0;

    pthread_mutex_lock(&c->lock);

    kv_page_t *best = NULL;
    int best_h = 0;
    for (kv_page_t *p = c->lru_head; p; p = p->lru_next) {
        if (p->n_layers != c->n_layers || p->kv_dim != c->kv_dim) continue;
        int h = page_common_prefix(p, tokens, n_tokens);
        if (h > best_h || (h > 0 && h == best_h && best &&
                           p->last_used > best->last_used)) {
            best = p;
            best_h = h;
        }
    }

    if (!best || best_h == 0) {
        c->stats.misses++;
        if (c->host) c->host->emit(c->host, "cache.kv.miss", NULL);
        pthread_mutex_unlock(&c->lock);
        return 0;
    }

    best->ref_count++;
    best->last_used = ++c->clock;
    lru_touch(c, best);

    *k_out = best->k_data;
    *v_out = best->v_data;
    *n_layers_out = best->n_layers;
    *kv_dim_out = best->kv_dim;
    if (entry_tokens_out) *entry_tokens_out = best->page_tokens;

    c->stats.hits++;
    c->stats.prefix_hits++;
    c->stats.tokens_saved += best_h;
    if (c->host) c->host->emit(c->host, "cache.kv.hit", NULL);

    pthread_mutex_unlock(&c->lock);
    return best_h;
}

int kv_cache_store(kv_cache_t *c, const int *tokens, int n_tokens,
                   const float *k_data, const float *v_data) {
    if (!c || !c->enabled || n_tokens == 0 || !tokens || !k_data || !v_data) return -1;

    pthread_mutex_lock(&c->lock);

    uint64_t hash = fnv1a_hash(tokens, (size_t)n_tokens * sizeof(int));

    kv_page_t **prev = NULL;
    if (ht_lookup(c, hash, &prev)) {
        for (kv_page_t *p = *prev; p; p = p->ht_next) {
            if (p->content_hash == hash && page_matches(p, tokens, n_tokens)) {
                pthread_mutex_unlock(&c->lock);
                return 0;
            }
        }
    }

    size_t page_mem = (size_t)c->n_layers * n_tokens * c->kv_dim * sizeof(float) * 2;

    if (page_mem > c->max_memory) {
        pthread_mutex_unlock(&c->lock);
        return -1;
    }

    if (evict_for(c, page_mem) != 0) {
        pthread_mutex_unlock(&c->lock);
        return -1;
    }

    evict_lru(c);

    kv_page_t *p = page_create(c, tokens, n_tokens, k_data, v_data, hash);
    if (!p) {
        pthread_mutex_unlock(&c->lock);
        return -1;
    }

    ht_insert(c, p);
    lru_push_front(c, p);
    c->current_memory += page_mem;
    c->n_pages++;

    pthread_mutex_unlock(&c->lock);
    return 0;
}

void kv_cache_release(kv_cache_t *c, const int *tokens, int n_tokens) {
    if (!c || n_tokens == 0 || !tokens) return;

    pthread_mutex_lock(&c->lock);

    uint64_t hash = fnv1a_hash(tokens, (size_t)n_tokens * sizeof(int));

    kv_page_t **prev = NULL;
    if (ht_lookup(c, hash, &prev)) {
        for (kv_page_t *p = *prev; p; p = p->ht_next) {
            if (p->content_hash == hash && page_matches(p, tokens, n_tokens)) {
                if (p->ref_count > 0) p->ref_count--;
                break;
            }
        }
    }

    pthread_mutex_unlock(&c->lock);
}

void kv_cache_release_ptr(kv_cache_t *c, const float *k_ptr) {
    if (!c || !k_ptr) return;

    pthread_mutex_lock(&c->lock);
    for (int i = 0; i < c->ht_size; i++) {
        for (kv_page_t *p = c->ht[i]; p; p = p->ht_next) {
            if (p->k_data == k_ptr) {
                if (p->ref_count > 0) p->ref_count--;
                pthread_mutex_unlock(&c->lock);
                return;
            }
        }
    }
    pthread_mutex_unlock(&c->lock);
}

void kv_cache_stats(kv_cache_t *c, long long *hits, long long *misses,
                    long long *evictions, int *n_pages, size_t *memory) {
    if (!c) return;

    pthread_mutex_lock(&c->lock);
    if (hits) *hits = c->stats.hits;
    if (misses) *misses = c->stats.misses;
    if (evictions) *evictions = c->stats.evictions;
    if (n_pages) *n_pages = c->n_pages;
    if (memory) *memory = c->current_memory;
    pthread_mutex_unlock(&c->lock);
}

void kv_cache_free(kv_cache_t *c) {
    if (!c) return;

    for (int i = 0; i < c->ht_size; i++) {
        kv_page_t *p = c->ht[i];
        while (p) {
            kv_page_t *next = p->ht_next;
            page_destroy(p);
            p = next;
        }
    }

    free(c->ht);

    pthread_mutex_destroy(&c->lock);
    free(c);
}
