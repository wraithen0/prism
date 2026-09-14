#define _GNU_SOURCE
#include "prism/prism.h"
#include "kvpool.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct kvpool_block {
    float *k_data;
    float *v_data;
    int seq_id;
    int block_index;
    uint32_t last_used;
    kvpool_block_t *lru_prev, *lru_next;
};

struct kvpool {
    pthread_mutex_t lock;

    kvpool_block_t *blocks;
    int n_blocks;
    int block_tokens;
    int n_layers;
    int kv_dim;

    int *free_list;
    int n_free;

    kvpool_block_t *lru_head, *lru_tail;

    int *seq_block_counts;
    int seq_cap;
    int n_sequences;

    uint32_t clock;

    long long allocs, frees, evictions;
};

static void lru_remove(kvpool_t *c, kvpool_block_t *b) {
    if (b->lru_prev) {
        b->lru_prev->lru_next = b->lru_next;
    } else {
        c->lru_head = b->lru_next;
    }
    if (b->lru_next) {
        b->lru_next->lru_prev = b->lru_prev;
    } else {
        c->lru_tail = b->lru_prev;
    }
    b->lru_prev = b->lru_next = NULL;
}

static void lru_push_front(kvpool_t *c, kvpool_block_t *b) {
    b->lru_next = c->lru_head;
    b->lru_prev = NULL;
    if (c->lru_head) c->lru_head->lru_prev = b;
    c->lru_head = b;
    if (!c->lru_tail) c->lru_tail = b;
}

__attribute__((unused)) static void lru_touch(kvpool_t *c, kvpool_block_t *b) {
    lru_remove(c, b);
    lru_push_front(c, b);
}

kvpool_t *kvpool_create(int n_blocks, int block_tokens, int n_layers, int kv_dim) {
    kvpool_t *c = calloc(1, sizeof(*c));
    if (!c) return NULL;

    c->n_blocks = n_blocks;
    c->block_tokens = block_tokens;
    c->n_layers = n_layers;
    c->kv_dim = kv_dim;

    c->blocks = calloc((size_t)n_blocks, sizeof(kvpool_block_t));
    c->free_list = malloc((size_t)n_blocks * sizeof(int));
    if (!c->blocks || !c->free_list) {
        free(c->blocks);
        free(c->free_list);
        free(c);
        return NULL;
    }

    size_t block_bytes = (size_t)block_tokens * n_layers * kv_dim * sizeof(float);

    for (int i = 0; i < n_blocks; i++) {
        c->blocks[i].k_data = malloc(block_bytes);
        c->blocks[i].v_data = malloc(block_bytes);
        c->blocks[i].seq_id = -1;
        c->blocks[i].block_index = i;
        c->blocks[i].lru_prev = c->blocks[i].lru_next = NULL;

        if (!c->blocks[i].k_data || !c->blocks[i].v_data) {

            for (int j = 0; j <= i; j++) {
                free(c->blocks[j].k_data);
                free(c->blocks[j].v_data);
            }
            free(c->blocks);
            free(c->free_list);
            free(c);
            return NULL;
        }

        c->free_list[i] = i;
    }
    c->n_free = n_blocks;

    c->seq_cap = 64;
    c->seq_block_counts = calloc((size_t)c->seq_cap, sizeof(int));

    pthread_mutex_init(&c->lock, NULL);

    return c;
}

kvpool_block_t *kvpool_alloc(kvpool_t *c, int seq_id, int *out_block_index) {
    if (!c || c->n_free == 0) return NULL;

    int idx = c->free_list[--c->n_free];
    kvpool_block_t *b = &c->blocks[idx];

    b->seq_id = seq_id;
    b->last_used = ++c->clock;

    size_t block_bytes = (size_t)c->block_tokens * c->n_layers * c->kv_dim * sizeof(float);
    memset(b->k_data, 0, block_bytes);
    memset(b->v_data, 0, block_bytes);

    lru_push_front(c, b);

    if (seq_id >= c->seq_cap) {
        int new_cap = c->seq_cap * 2;
        while (new_cap <= seq_id) new_cap *= 2;
        c->seq_block_counts = realloc(c->seq_block_counts, (size_t)new_cap * sizeof(int));
        memset(c->seq_block_counts + c->seq_cap, 0, (size_t)(new_cap - c->seq_cap) * sizeof(int));
        c->seq_cap = new_cap;
    }
    c->seq_block_counts[seq_id]++;
    if (seq_id >= c->n_sequences) c->n_sequences = seq_id + 1;

    c->allocs++;
    if (out_block_index) *out_block_index = idx;

    return b;
}

void kvpool_free(kvpool_t *c, int block_index) {
    if (!c || block_index < 0 || block_index >= c->n_blocks) return;

    kvpool_block_t *b = &c->blocks[block_index];
    if (b->seq_id < 0) return;

    lru_remove(c, b);

    int seq_id = b->seq_id;
    if (seq_id < c->seq_cap && c->seq_block_counts[seq_id] > 0) {
        c->seq_block_counts[seq_id]--;
    }

    b->seq_id = -1;
    b->lru_prev = b->lru_next = NULL;

    c->free_list[c->n_free++] = block_index;
    c->frees++;
}

void kvpool_free_seq(kvpool_t *c, int seq_id) {
    if (!c || seq_id < 0) return;

    for (int i = 0; i < c->n_blocks; i++) {
        if (c->blocks[i].seq_id == seq_id) {
            kvpool_free(c, i);
        }
    }
}

float *kvpool_block_k(kvpool_block_t *block) {
    return block ? block->k_data : NULL;
}

float *kvpool_block_v(kvpool_block_t *block) {
    return block ? block->v_data : NULL;
}

int kvpool_block_tokens(kvpool_t *c) {
    return c ? c->block_tokens : 0;
}

int kvpool_n_layers(kvpool_t *c) {
    return c ? c->n_layers : 0;
}

int kvpool_kv_dim(kvpool_t *c) {
    return c ? c->kv_dim : 0;
}

void kvpool_stats(kvpool_t *c, int *free_blocks, int *used_blocks, int *n_sequences) {
    if (!c) return;
    if (free_blocks) *free_blocks = c->n_free;
    if (used_blocks) *used_blocks = c->n_blocks - c->n_free;
    if (n_sequences) *n_sequences = c->n_sequences;
}

void kvpool_free_pool(kvpool_t *c) {
    if (!c) return;

    for (int i = 0; i < c->n_blocks; i++) {
        free(c->blocks[i].k_data);
        free(c->blocks[i].v_data);
    }
    free(c->blocks);
    free(c->free_list);
    free(c->seq_block_counts);
    pthread_mutex_destroy(&c->lock);
    free(c);
}
