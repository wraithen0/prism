#define _GNU_SOURCE
#include "prism/prism.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define EXPERT_STORE_MAGIC 0x5854534Du

typedef struct lru_node {
    int expert_id;
    struct lru_node *prev, *next;
    void *buf;
    int pins;
    unsigned gen;
} lru_node_t;

struct prism_expert_cache {
    prism_host *host;
    int fd;
    long long n_experts, expert_bytes;
    size_t budget, used;
    long long tick;

    lru_node_t *lru_head, *lru_tail;

    lru_node_t *nodes;

    int *history;
    int history_pos;
    int history_cap;
    int *co_occurrence;
    int prefetch_window;

    prism_expert_stats st;
};

static void lru_remove(prism_expert_cache *c, lru_node_t *node) {
    if (node->prev) {
        node->prev->next = node->next;
    } else {
        c->lru_head = node->next;
    }
    if (node->next) {
        node->next->prev = node->prev;
    } else {
        c->lru_tail = node->prev;
    }
    node->prev = node->next = NULL;
}

static void lru_push_front(prism_expert_cache *c, lru_node_t *node) {
    node->next = c->lru_head;
    node->prev = NULL;
    if (c->lru_head) c->lru_head->prev = node;
    c->lru_head = node;
    if (!c->lru_tail) c->lru_tail = node;
}

static void lru_touch(prism_expert_cache *c, lru_node_t *node) {
    lru_remove(c, node);
    lru_push_front(c, node);
}

static void record_transition(prism_expert_cache *c, int from, int to) {
    if (!c->co_occurrence || from < 0 || to < 0) return;
    if (from >= c->n_experts || to >= c->n_experts) return;

    int idx = from * c->n_experts + to;
    if (c->co_occurrence[idx] < 0x7FFFFFFF) {
        c->co_occurrence[idx]++;
    }
}

static void update_history(prism_expert_cache *c, int expert_id) {
    if (!c->history || c->history_cap <= 0) return;

    int prev = c->history[c->history_pos];
    if (prev >= 0) {
        record_transition(c, prev, expert_id);
    }

    c->history_pos = (c->history_pos + 1) % c->history_cap;
    c->history[c->history_pos] = expert_id;
}

static int get_predicted_experts(prism_expert_cache *c, int current,
                                  int *out_ids, int max_out) {
    if (!c->co_occurrence || current < 0 || current >= c->n_experts) return 0;

    typedef struct { int id; int count; } pair_t;
    int n = (int)c->n_experts;

    pair_t *top = calloc((size_t)max_out, sizeof(pair_t));
    if (!top) return 0;
    int n_top = 0;

    for (int i = 0; i < n; i++) {
        if (i == current) continue;
        int count = c->co_occurrence[current * n + i];

        int pos = n_top;
        for (int j = 0; j < n_top; j++) {
            if (count > top[j].count) {
                pos = j;
                break;
            }
        }
        if (pos < max_out) {

            int move = (n_top < max_out ? n_top : max_out - 1) - pos;
            if (move > 0) {
                memmove(&top[pos + 1], &top[pos], (size_t)move * sizeof(pair_t));
            }
            top[pos].id = i;
            top[pos].count = count;
            if (n_top < max_out) n_top++;
        }
    }

    int count = 0;
    for (int i = 0; i < n_top && i < max_out; i++) {
        if (top[i].count > 0) {
            out_ids[count++] = top[i].id;
        }
    }

    free(top);
    return count;
}

prism_expert_cache *prism_expert_cache_new(prism_host *h, const char *store_path, size_t budget) {
    int fd = open(store_path, O_RDONLY);
    if (fd < 0) {
        if (h) h->log(h, PRISM_LOG_ERROR, "expert-cache: cannot open store %s", store_path);
        return NULL;
    }
    int32_t hdr[4];
    if (pread(fd, hdr, sizeof hdr, 0) != sizeof hdr || hdr[0] != (int32_t)EXPERT_STORE_MAGIC ||
        hdr[2] <= 0 || hdr[3] <= 0) {
        if (h) h->log(h, PRISM_LOG_ERROR, "expert-cache: %s: bad store header", store_path);
        close(fd);
        return NULL;
    }
    prism_expert_cache *c = calloc(1, sizeof *c);
    c->host = h;
    c->fd = fd;
    c->n_experts = hdr[2];
    c->expert_bytes = hdr[3];
    c->budget = budget;
    c->nodes = calloc((size_t)c->n_experts, sizeof *c->nodes);
    if (!c->nodes) { close(fd); free(c); return NULL; }

    for (long long i = 0; i < c->n_experts; i++) {
        c->nodes[i].expert_id = (int)i;
        c->nodes[i].buf = NULL;
        c->nodes[i].pins = 0;
        c->nodes[i].gen = 0;
        c->nodes[i].prev = c->nodes[i].next = NULL;
    }

    c->history_cap = 256;
    c->history = calloc((size_t)c->history_cap, sizeof(int));
    if (c->history) {
        for (int i = 0; i < c->history_cap; i++) c->history[i] = -1;
        c->history_pos = c->history_cap - 1;
    }
    c->co_occurrence = calloc((size_t)c->n_experts * (size_t)c->n_experts, sizeof(int));
    c->prefetch_window = 4;

    if (h) h->log(h, PRISM_LOG_INFO,
                  "expert-cache: %s: %lld expert(s) x %lld bytes, budget %zu, prefetch=%d",
                  store_path, c->n_experts, c->expert_bytes, budget, c->prefetch_window);
    return c;
}

long long prism_expert_cache_count(prism_expert_cache *c) { return c ? c->n_experts : 0; }

static int evict_for(prism_expert_cache *c, size_t want) {
    while (c->used + want > c->budget) {

        lru_node_t *victim = NULL;
        for (lru_node_t *n = c->lru_tail; n; n = n->prev) {
            if (n->buf && n->pins == 0) {
                victim = n;
                break;
            }
        }
        if (!victim) return -1;

        free(victim->buf);
        c->used -= (size_t)c->expert_bytes;
        victim->buf = NULL;
        victim->gen++;
        lru_remove(c, victim);
        c->st.evictions++;
        if (c->host) {
            int id = victim->expert_id;
            c->host->emit(c->host, "expert.evict", &id);
        }
    }
    return 0;
}

static int load_slot(prism_expert_cache *c, int id) {
    lru_node_t *node = &c->nodes[id];
    if (evict_for(c, (size_t)c->expert_bytes) != 0) {
        if (c->host)
            c->host->log(c->host, PRISM_LOG_ERROR,
                         "expert-cache: budget %zu exhausted with all slots pinned", c->budget);
        return -1;
    }
    node->buf = malloc((size_t)c->expert_bytes);
    if (!node->buf) return -1;
    size_t got = 0;
    while (got < (size_t)c->expert_bytes) {
        ssize_t r = pread(c->fd, (char *)node->buf + got, (size_t)c->expert_bytes - got,
                          16 + (long long)id * c->expert_bytes + (long long)got);
        if (r <= 0) {
            free(node->buf);
            node->buf = NULL;
            return -1;
        }
        got += (size_t)r;
    }
    node->pins = 0;

    lru_push_front(c, node);
    c->used += (size_t)c->expert_bytes;
    if (c->used > c->st.peak_bytes) c->st.peak_bytes = c->used;
    c->st.misses++;
    c->st.bytes_loaded += c->expert_bytes;
    if (c->host) c->host->emit(c->host, "expert.miss", &id);
    return 0;
}

const void *prism_expert_cache_fetch(prism_expert_cache *c, int expert_id, size_t *bytes) {
    if (!c || expert_id < 0 || expert_id >= c->n_experts) return NULL;
    lru_node_t *node = &c->nodes[expert_id];
    int resident = node->buf != NULL;
    if (!resident && load_slot(c, expert_id) != 0) return NULL;
    node->pins++;
    c->tick++;
    if (resident) {

        lru_touch(c, node);
        c->st.hits++;
    }

    if (bytes) *bytes = (size_t)c->expert_bytes;

    update_history(c, expert_id);

    return node->buf;
}

void prism_expert_cache_release(prism_expert_cache *c, int expert_id) {
    if (!c || expert_id < 0 || expert_id >= c->n_experts) return;
    lru_node_t *node = &c->nodes[expert_id];
    if (node->pins > 0) node->pins--;
}

const prism_expert_stats *prism_expert_cache_stats(prism_expert_cache *c) {
    return c ? &c->st : NULL;
}

void prism_expert_cache_prefetch(prism_expert_cache *c, int expert_id) {
    if (!c || expert_id < 0 || expert_id >= c->n_experts) return;
    if (c->nodes[expert_id].buf) return;
#ifdef POSIX_FADV_WILLNEED
    posix_fadvise(c->fd, 16 + (long long)expert_id * c->expert_bytes,
                  (size_t)c->expert_bytes, POSIX_FADV_WILLNEED);
#endif
    c->st.prefetches++;
}

void prism_expert_cache_prefetch_predictive(prism_expert_cache *c, int current_expert) {
    if (!c || current_expert < 0 || current_expert >= c->n_experts) return;

    int predicted[8];
    int n_pred = get_predicted_experts(c, current_expert, predicted, c->prefetch_window);

    for (int i = 0; i < n_pred; i++) {
        prism_expert_cache_prefetch(c, predicted[i]);
    }
}

void prism_expert_cache_free(prism_expert_cache *c) {
    if (!c) return;
    for (long long i = 0; i < c->n_experts; i++) free(c->nodes[i].buf);
    free(c->nodes);
    free(c->history);
    free(c->co_occurrence);
    close(c->fd);
    free(c);
}
