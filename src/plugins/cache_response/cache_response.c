#define _GNU_SOURCE
#include "prism/prism.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t fnv1a_hash(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

typedef struct entry entry_t;
typedef struct cache cache_t;

struct entry {
    char *key;
    char *response;
    size_t response_len;
    long long stored_at;
    long long ttl_ms;
    size_t hits;
    entry_t *lru_prev, *lru_next;
    entry_t *ht_next;
};

#define HT_BUCKETS 1024

struct cache {
    prism_host *host;
    pthread_mutex_t lock;

    size_t max_memory;
    size_t current_memory;
    long long default_ttl_ms;
    int enabled;

    entry_t *buckets[HT_BUCKETS];

    entry_t *lru_head, *lru_tail;
    size_t n_entries;

    struct {
        long long hits, misses, evictions, inserts;
        long long bytes_served;
    } stats;
};

static void lru_remove(cache_t *c, entry_t *e) {
    if (e->lru_prev) {
        e->lru_prev->lru_next = e->lru_next;
    } else {
        c->lru_head = e->lru_next;
    }
    if (e->lru_next) {
        e->lru_next->lru_prev = e->lru_prev;
    } else {
        c->lru_tail = e->lru_prev;
    }
    e->lru_prev = e->lru_next = NULL;
}

static void lru_push_front(cache_t *c, entry_t *e) {
    e->lru_next = c->lru_head;
    e->lru_prev = NULL;
    if (c->lru_head) c->lru_head->lru_prev = e;
    c->lru_head = e;
    if (!c->lru_tail) c->lru_tail = e;
}

static void lru_touch(cache_t *c, entry_t *e) {
    lru_remove(c, e);
    lru_push_front(c, e);
}

static entry_t *ht_find(cache_t *c, const char *key) {
    uint64_t h = fnv1a_hash(key, strlen(key));
    size_t bucket = h % HT_BUCKETS;
    for (entry_t *e = c->buckets[bucket]; e; e = e->ht_next) {
        if (strcmp(e->key, key) == 0) return e;
    }
    return NULL;
}

static void ht_insert(cache_t *c, entry_t *e) {
    uint64_t h = fnv1a_hash(e->key, strlen(e->key));
    size_t bucket = h % HT_BUCKETS;
    e->ht_next = c->buckets[bucket];
    c->buckets[bucket] = e;
}

static void ht_remove(cache_t *c, entry_t *e) {
    uint64_t h = fnv1a_hash(e->key, strlen(e->key));
    size_t bucket = h % HT_BUCKETS;
    entry_t **pp = &c->buckets[bucket];
    while (*pp) {
        if (*pp == e) {
            *pp = e->ht_next;
            return;
        }
        pp = &(*pp)->ht_next;
    }
}

static void evict_lru(cache_t *c, size_t want) {
    while (c->current_memory + want > c->max_memory && c->lru_tail) {
        entry_t *victim = c->lru_tail;

        if (c->n_entries <= 1 && want > c->max_memory) break;

        ht_remove(c, victim);
        lru_remove(c, victim);
        c->current_memory -= victim->response_len + strlen(victim->key) + sizeof(*victim);
        c->n_entries--;
        c->stats.evictions++;

        free(victim->key);
        free(victim->response);
        free(victim);

        if (c->host) {
            c->host->emit(c->host, "cache.response.evict", NULL);
        }
    }
}

static void cache_init(cache_t *c, prism_host *host) {
    memset(c, 0, sizeof(*c));
    c->host = host;
    c->enabled = 1;
    c->max_memory = 100 * 1024 * 1024;
    c->default_ttl_ms = 60000;
    pthread_mutex_init(&c->lock, NULL);
}

static void cache_configure(cache_t *c, prism_host *host) {
    c->enabled = (int)host->cfg_int(host, "cache.response.enabled", 1);
    c->max_memory = (size_t)host->cfg_int(host, "cache.response.max_memory", 100 * 1024 * 1024);
    c->default_ttl_ms = host->cfg_int(host, "cache.response.ttl_ms", 60000);
    if (c->host) {
        c->host->log(c->host, PRISM_LOG_INFO,
                     "cache.response: enabled=%d, budget=%zu MB, ttl=%lld ms",
                     c->enabled, c->max_memory / (1024 * 1024), c->default_ttl_ms);
    }
}

static char *make_cache_key(const char *prompt, const char *model, double temperature,
                            int max_tokens) {
    char buf[8192];
    snprintf(buf, sizeof buf, "%s|%s|%.4f|%d", prompt, model, temperature, max_tokens);

    uint64_t h = fnv1a_hash(buf, strlen(buf));
    char *key = malloc(17);
    if (key) snprintf(key, 17, "%016llx", (unsigned long long)h);
    return key;
}

static int is_deterministic(double temperature) {
    return temperature == 0.0;
}

static int do_cache_lookup(cache_t *c, const char *prompt, const char *model,
                           double temperature, int max_tokens,
                           char **response, size_t *response_len) {
    if (!c->enabled) return -1;

    pthread_mutex_lock(&c->lock);

    char *key = make_cache_key(prompt, model, temperature, max_tokens);
    entry_t *e = ht_find(c, key);
    free(key);

    if (!e) {
        c->stats.misses++;
        if (c->host) c->host->emit(c->host, "cache.response.miss", NULL);
        pthread_mutex_unlock(&c->lock);
        return -1;
    }

    if (e->ttl_ms > 0) {
        long long now = c->host ? c->host->now_ms(c->host) : (long long)time(NULL) * 1000;
        if (now - e->stored_at > e->ttl_ms) {

            ht_remove(c, e);
            lru_remove(c, e);
            c->current_memory -= e->response_len + strlen(e->key) + sizeof(*e);
            c->n_entries--;
            free(e->key);
            free(e->response);
            free(e);
            c->stats.misses++;
            pthread_mutex_unlock(&c->lock);
            return -1;
        }
    }

    *response = e->response;
    *response_len = e->response_len;
    e->hits++;
    c->stats.hits++;
    c->stats.bytes_served += e->response_len;
    lru_touch(c, e);

    if (c->host) c->host->emit(c->host, "cache.response.hit", NULL);

    pthread_mutex_unlock(&c->lock);
    return 0;
}

static int do_cache_store(cache_t *c, const char *prompt, const char *model,
                          double temperature, int max_tokens,
                          const char *response, size_t response_len) {
    if (!c->enabled || response_len == 0) return -1;

    if (response_len > c->max_memory / 4) return -1;

    pthread_mutex_lock(&c->lock);

    char *key = make_cache_key(prompt, model, temperature, max_tokens);

    if (ht_find(c, key)) {
        free(key);
        pthread_mutex_unlock(&c->lock);
        return 0;
    }

    evict_lru(c, response_len + strlen(key) + sizeof(entry_t));

    entry_t *e = calloc(1, sizeof(*e));
    if (!e) {
        free(key);
        pthread_mutex_unlock(&c->lock);
        return -1;
    }

    e->key = key;
    e->response = malloc(response_len);
    if (!e->response) {
        free(e->key);
        free(e);
        pthread_mutex_unlock(&c->lock);
        return -1;
    }
    memcpy(e->response, response, response_len);
    e->response_len = response_len;
    e->stored_at = c->host ? c->host->now_ms(c->host) : (long long)time(NULL) * 1000;
    e->ttl_ms = is_deterministic(temperature) ? 0 : c->default_ttl_ms;

    ht_insert(c, e);
    lru_push_front(c, e);
    c->current_memory += response_len + strlen(key) + sizeof(*e);
    c->n_entries++;
    c->stats.inserts++;

    pthread_mutex_unlock(&c->lock);
    return 0;
}

static void do_cache_free(cache_t *c) {
    entry_t *e = c->lru_head;
    while (e) {
        entry_t *next = e->lru_next;
        free(e->key);
        free(e->response);
        free(e);
        e = next;
    }
    pthread_mutex_destroy(&c->lock);
}

static void do_cache_stats(cache_t *c, long long *hits, long long *misses,
                           size_t *entries, size_t *memory) {
    pthread_mutex_lock(&c->lock);
    if (hits) *hits = c->stats.hits;
    if (misses) *misses = c->stats.misses;
    if (entries) *entries = c->n_entries;
    if (memory) *memory = c->current_memory;
    pthread_mutex_unlock(&c->lock);
}

typedef struct {
    prism_host *host;
    cache_t cache;
} CachePlugin;

typedef struct {
    uint32_t abi;
    int (*lookup)(void *st, const char *prompt, const char *model,
                  double temperature, int max_tokens,
                  char **response, size_t *response_len);
    int (*store)(void *st, const char *prompt, const char *model,
                 double temperature, int max_tokens,
                 const char *response, size_t response_len);
    void (*stats)(void *st, long long *hits, long long *misses,
                  size_t *entries, size_t *memory);
} cache_response_iface_t;

#define CAST_FN(f, t) ((t)(void(*)(void))(f))

static cache_response_iface_t CACHE_IFACE = {
    .abi = PRISM_ABI,
    .lookup = CAST_FN(do_cache_lookup, int (*)(void*, const char*, const char*, double, int, char**, size_t*)),
    .store = CAST_FN(do_cache_store, int (*)(void*, const char*, const char*, double, int, const char*, size_t)),
    .stats = CAST_FN(do_cache_stats, void (*)(void*, long long*, long long*, size_t*, size_t*)),
};

static int plugin_init(prism_plugin *self, prism_host *host) {
    CachePlugin *p = calloc(1, sizeof(*p));
    if (!p) return -1;
    p->host = host;
    cache_init(&p->cache, host);
    self->state = p;

    return host->provide(host, "cache.response", &CACHE_IFACE, &p->cache);
}

static int plugin_start(prism_plugin *self) {
    CachePlugin *p = self->state;
    cache_configure(&p->cache, p->host);
    return 0;
}

static void plugin_stop(prism_plugin *self) {
    CachePlugin *p = self->state;
    if (p) {
        do_cache_free(&p->cache);
        free(p);
    }
}

const prism_plugin *prism_plugin__cache_response(void) {
    static prism_plugin p = {
        .abi = PRISM_ABI, .name = "cache.response", .version = "0.1.0",
        .layer = 65,
        .priority = 50,
        .init = plugin_init, .start = plugin_start, .stop = plugin_stop,
    };
    return &p;
}
