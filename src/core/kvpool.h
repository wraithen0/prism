#ifndef KVPOOL_H
#define KVPOOL_H

#include <stddef.h>
#include <stdint.h>

typedef struct kvpool kvpool_t;
typedef struct kvpool_block kvpool_block_t;

kvpool_t *kvpool_create(int n_blocks, int block_tokens, int n_layers, int kv_dim);

kvpool_block_t *kvpool_alloc(kvpool_t *c, int seq_id, int *out_block_index);

void kvpool_free(kvpool_t *c, int block_index);

void kvpool_free_seq(kvpool_t *c, int seq_id);

float *kvpool_block_k(kvpool_block_t *block);

float *kvpool_block_v(kvpool_block_t *block);

int kvpool_block_tokens(kvpool_t *c);
int kvpool_n_layers(kvpool_t *c);
int kvpool_kv_dim(kvpool_t *c);

void kvpool_stats(kvpool_t *c, int *free_blocks, int *used_blocks, int *n_sequences);

void kvpool_free_pool(kvpool_t *c);

#endif
