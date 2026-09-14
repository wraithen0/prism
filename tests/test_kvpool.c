#include "../src/core/kvpool.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int test_count = 0;
static int pass_count = 0;

#define TEST(name) do { test_count++; printf("  %s: ", name); } while(0)
#define PASS() do { pass_count++; printf("OK\n"); } while(0)
#define FAIL(msg) do { printf("FAIL: %s\n", msg); } while(0)

int main(void) {
    printf("=== KV Pool Tests ===\n\n");

    TEST("create pool");
    {
        kvpool_t *p = kvpool_create(16, 32, 2, 64);
        if (p && kvpool_block_tokens(p) == 32 && kvpool_n_layers(p) == 2 && kvpool_kv_dim(p) == 64) {
            PASS();
        } else {
            FAIL("create failed");
        }
        kvpool_free_pool(p);
    }

    TEST("allocate and free");
    {
        kvpool_t *p = kvpool_create(4, 32, 2, 64);
        int idx;
        kvpool_block_t *b = kvpool_alloc(p, 0, &idx);
        if (b && idx >= 0) {

            float *k = kvpool_block_k(b);
            float *v = kvpool_block_v(b);
            if (k && v) {
                k[0] = 1.0f;
                v[0] = 2.0f;
                PASS();
            } else {
                FAIL("null data pointer");
            }
        } else {
            FAIL("alloc failed");
        }
        kvpool_free(p, idx);
        kvpool_free_pool(p);
    }

    TEST("exhaust pool");
    {
        kvpool_t *p = kvpool_create(3, 32, 2, 64);
        int idx1, idx2, idx3, idx4;
        kvpool_block_t *b1 = kvpool_alloc(p, 0, &idx1);
        kvpool_block_t *b2 = kvpool_alloc(p, 1, &idx2);
        kvpool_block_t *b3 = kvpool_alloc(p, 2, &idx3);
        kvpool_block_t *b4 = kvpool_alloc(p, 3, &idx4);
        if (b1 && b2 && b3 && b4 == NULL) {
            PASS();
        } else {
            FAIL("expected NULL on exhausted pool");
        }
        kvpool_free_pool(p);
    }

    TEST("sequence tracking");
    {
        kvpool_t *p = kvpool_create(8, 32, 2, 64);
        int idx1, idx2, idx3;
        kvpool_alloc(p, 0, &idx1);
        kvpool_alloc(p, 0, &idx2);
        kvpool_alloc(p, 1, &idx3);

        int free, used, seqs;
        kvpool_stats(p, &free, &used, &seqs);
        if (used == 3 && seqs == 2) {
            PASS();
        } else {
            printf("(used=%d, seqs=%d) ", used, seqs);
            FAIL("wrong stats");
        }
        kvpool_free_pool(p);
    }

    TEST("free sequence");
    {
        kvpool_t *p = kvpool_create(8, 32, 2, 64);
        int idx1, idx2, idx3, idx4;
        kvpool_alloc(p, 0, &idx1);
        kvpool_alloc(p, 0, &idx2);
        kvpool_alloc(p, 1, &idx3);
        kvpool_alloc(p, 1, &idx4);

        kvpool_free_seq(p, 0);

        int free, used, seqs;
        kvpool_stats(p, &free, &used, &seqs);
        if (used == 2) {
            PASS();
        } else {
            printf("(used=%d) ", used);
            FAIL("free_seq failed");
        }
        kvpool_free_pool(p);
    }

    printf("\n=== Results: %d/%d passed ===\n", pass_count, test_count);
    return (pass_count == test_count) ? 0 : 1;
}
