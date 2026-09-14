#include "prism/prism.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int test_matvec_correctness(void) {

    int n = 3, d = 4;
    float W[] = {
        1.0f, 2.0f, 3.0f,
        4.0f, 5.0f, 6.0f,
        7.0f, 8.0f, 9.0f,
        10.0f, 11.0f, 12.0f
    };
    float x[] = {1.0f, 2.0f, 3.0f};
    float out[4] = {0};

    matvec_cache_optimized(W, x, out, n, d);

    float expected[] = {14.0f, 32.0f, 50.0f, 68.0f};

    for (int i = 0; i < d; i++) {
        if (fabsf(out[i] - expected[i]) > 1e-5f) {
            fprintf(stderr, "matvec: out[%d] = %f, expected %f\n", i, out[i], expected[i]);
            return 1;
        }
    }

    return 0;
}

static int test_matmul_correctness(void) {

    int M = 2, N = 2, K = 3;
    float A[] = {1, 2, 3, 4, 5, 6};
    float B[] = {7, 8, 9, 10, 11, 12};
    float C[4] = {0};

    matmul_blocked(A, B, C, M, N, K);

    float expected[] = {58.0f, 64.0f, 139.0f, 154.0f};

    for (int i = 0; i < M * N; i++) {
        if (fabsf(C[i] - expected[i]) > 1e-3f) {
            fprintf(stderr, "matmul: C[%d] = %f, expected %f\n", i, C[i], expected[i]);
            return 1;
        }
    }

    return 0;
}

static int test_attention_cache_blocked_finite(void) {

    enum { SEQ = 4, HS = 8, NH = 2, NKV = 1 };
    float Q[SEQ * NH * HS], K[SEQ * NKV * HS], V[SEQ * NKV * HS], out[SEQ * NH * HS];
    for (int i = 0; i < SEQ * NH * HS; i++) {
        Q[i] = (float)(i % 7) * 0.1f - 0.3f;
        out[i] = 0.0f;
    }
    for (int i = 0; i < SEQ * NKV * HS; i++) {
        K[i] = (float)(i % 5) * 0.1f;
        V[i] = (float)(i % 3) * 0.2f - 0.1f;
    }
    attention_cache_blocked(Q, K, V, out, SEQ, HS, NH, NKV);
    for (int i = 0; i < SEQ * NH * HS; i++) {
        if (!isfinite(out[i])) {
            fprintf(stderr, "attention_cache_blocked: out[%d] not finite (%f)\n", i, out[i]);
            return 1;
        }
    }
    return 0;
}

int main(void) {
    int failures = 0;

    typedef int (test_fn)(void);
    struct { const char *name; test_fn *fn; } tests[] = {
        {"matvec correctness", test_matvec_correctness},
        {"matmul correctness", test_matmul_correctness},
        {"attention_cache_blocked finite", test_attention_cache_blocked_finite},
    };

    int n_tests = sizeof(tests) / sizeof(tests[0]);
    for (int i = 0; i < n_tests; i++) {
        int rc = tests[i].fn();
        if (rc) {
            fprintf(stderr, "FAIL: %s\n", tests[i].name);
            failures++;
        } else {
            printf("  %s: OK\n", tests[i].name);
        }
    }

    printf("\n=== Results: %d/%d passed ===\n", n_tests - failures, n_tests);
    return failures ? 1 : 0;
}
