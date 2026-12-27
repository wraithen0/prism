#include "prism/prism.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint32_t rs = 777;
static float frand(void) {
    rs = rs * 1664525u + 1013904223u;
    return (float)(rs >> 9) / 4194304.0f - 1.0f;
}

static double bench_mode(const prism_kernels *k, int mode, float *out, const void *w,
                         const float *x, int n, int d, int reps) {
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int r = 0; r < reps; r++) {
        if (mode == 0) k->dotv_f32(out, w, x, n, d);
        else if (mode == 1) k->dotv_q8_0(out, w, x, n, d);
        else k->dotv_q4_0(out, w, x, n, d);
    }
    clock_gettime(CLOCK_MONOTONIC, &b);
    return (b.tv_sec - a.tv_sec) * 1e3 + (b.tv_nsec - a.tv_nsec) / 1e6;
}

int main(void) {
    char *argv[] = { "test_avx2", "--boot.plugins", "kernel.ref,kernel.avx2", NULL };
    prism_runtime *rt = prism_boot(3, argv);
    assert(rt);
    prism_host *h = prism_runtime_host(rt);
    prism_service *svc_ref = h->require(h, "kernel.ref");
    prism_service *svc_avx = h->require(h, "kernel.avx2");
    if (!svc_avx) {
        printf("test_avx2 SKIPPED (CPU without AVX2/FMA)\n");
        prism_shutdown(rt);
        return 0;
    }
    const prism_kernels *ref = svc_ref->iface, *avx = svc_avx->iface;

    const int N = 1024, D = 512;
    float *X = malloc(N * 4), *Wf = malloc((size_t)N * D * 4);
    float *o_ref = malloc(D * 4), *o_avx = malloc(D * 4);
    void *wq8 = malloc(ref->q8_0_bytes(N, D));
    void *wq4 = malloc(ref->q4_0_bytes(N, D));
    void *wq8_avx = malloc(avx->q8_0_bytes(N, D));
    void *wq4_avx = malloc(avx->q4_0_bytes(N, D));
    if (!X || !Wf || !o_ref || !o_avx || !wq8 || !wq4 || !wq8_avx || !wq4_avx) return 1;
    for (int i = 0; i < N; i++) X[i] = frand();
    for (size_t i = 0; i < (size_t)N * D; i++) Wf[i] = frand();

    float v1[64], w1[64], out1[64], out2[64];
    for (int i = 0; i < 64; i++) { v1[i] = frand(); w1[i] = frand() + 1.5f; }
    ref->rmsnorm(out1, v1, w1, 64, 1e-5f);
    avx->rmsnorm(out2, v1, w1, 64, 1e-5f);
    for (int i = 0; i < 64; i++) assert(fabsf(out1[i] - out2[i]) < 1e-4f * (fabsf(out1[i]) + 1e-3f));
    assert(fabsf(ref->dot_f32(v1, w1, 64) - avx->dot_f32(v1, w1, 64)) < 1e-3f * 64);

    for (int width = 1; width <= 65; ++width) {
        ref->dotv_f32(o_ref, Wf, X, width, 5);
        avx->dotv_f32(o_avx, Wf, X, width, 5);
        for (int row = 0; row < 5; ++row)
            assert(fabsf(o_avx[row] - o_ref[row]) < 1e-5f);
    }
    const uint8_t scales[][34] = {{1, 0, 3}, {0, 0xbc, 2}, {0, 0x40, 4}};
    const float unit[32] = {1};
    avx->dotv_q8_0(o_avx, scales, unit, 32, 3);
    assert(o_avx[0] == 3 * 0x1p-24f && o_avx[1] == -2 && o_avx[2] == 8);

    ref->dotv_f32(o_ref, Wf, X, N, D);
    avx->dotv_f32(o_avx, Wf, X, N, D);
    float maxerr = 0, mag = 0;
    for (int i = 0; i < D; i++) {
        maxerr = fmaxf(maxerr, fabsf(o_ref[i] - o_avx[i]));
        mag = fmaxf(mag, fabsf(o_ref[i]));
    }
    assert(maxerr / mag < 1e-3f);

    ref->quantize_q8_0(wq8, Wf, N, D);
    avx->quantize_q8_0(wq8_avx, Wf, N, D);
    if (memcmp(wq8, wq8_avx, ref->q8_0_bytes(N, D)) != 0) {
        printf("test_avx2 FAIL: q8_0 format differs between backends\n");
        return 1;
    }
    ref->dotv_q8_0(o_ref, wq8, X, N, D);
    avx->dotv_q8_0(o_avx, wq8, X, N, D);
    float e8 = 0;
    for (int i = 0; i < D; i++) e8 = fmaxf(e8, fabsf(o_ref[i] - o_avx[i]));
    assert(e8 / mag < 1e-4f);

    ref->quantize_q4_0(wq4, Wf, N, D);
    avx->quantize_q4_0(wq4_avx, Wf, N, D);
    if (memcmp(wq4, wq4_avx, ref->q4_0_bytes(N, D)) != 0) {
        printf("test_avx2 FAIL: q4_0 format differs between backends\n");
        return 1;
    }
    ref->dotv_q4_0(o_ref, wq4, X, N, D);
    avx->dotv_q4_0(o_avx, wq4, X, N, D);
    float e4 = 0;
    for (int i = 0; i < D; i++) e4 = fmaxf(e4, fabsf(o_ref[i] - o_avx[i]));
    assert(e4 / mag < 1e-4f);

    double t_ref = bench_mode(ref, 0, o_ref, Wf, X, N, D, 30);
    double t_avx = bench_mode(avx, 0, o_avx, Wf, X, N, D, 30);
    double t_q8 = bench_mode(avx, 1, o_avx, wq8, X, N, D, 30);
    printf("test_avx2 OK — f32 maxrel err %.2e, q8 %.2e, q4 %.2e | f32 ref %.1f ms vs avx2 %.1f ms (%.2fx) | q8_0 avx2 %.1f ms\n",
           maxerr / mag, e8 / mag, e4 / mag, t_ref, t_avx, t_ref / t_avx, t_q8);

    free(X); free(Wf); free(o_ref); free(o_avx);
    free(wq8); free(wq4); free(wq8_avx); free(wq4_avx);
    prism_shutdown(rt);
    return 0;
}
