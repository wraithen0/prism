#include "prism/prism.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rs = 2024;
static float frand(void) {
    rs = rs * 1664525u + 1013904223u;
    return (float)(rs >> 9) / 4194304.0f - 1.0f;
}

int main(void) {
    char *argv[] = { "test_mxfp4", "--boot.plugins", "kernel.ref,kernel.avx2", NULL };
    prism_runtime *rt = prism_boot(3, argv);
    assert(rt);
    prism_host *h = prism_runtime_host(rt);
    const prism_kernels *ref = h->require(h, "kernel.ref")->iface;
    prism_service *avx_svc = h->require(h, "kernel.avx2");
    const prism_kernels *avx = avx_svc ? avx_svc->iface : ref;

    assert(ref->mxfp4_bytes(32, 1) == 17);
    assert(ref->mxfp4_bytes(256, 4) == 8 * 17 * 4);
    assert(ref->mxfp4_bytes(31, 1) == 0);

    {
        float row[32] = { 0 };
        row[0] = 6.f; row[1] = -6.f; row[2] = 0.25f; row[3] = -0.26f;
        uint8_t out[17];
        ref->quantize_mxfp4(out, row, 32, 1);
        assert(out[0] == 127);
        assert((out[1] & 0xF) == 7);
        assert((out[1] >> 4) == 15);
        assert(out[2] == 0x90);

        float x[32] = { 0 }, y;
        x[0] = 1;
        ref->dotv_mxfp4(&y, out, x, 32, 1);
        assert(fabsf(y - 6.f) < 1e-6f);
    }

    {
        float row[32] = { 0 };
        row[0] = 48.f;
        uint8_t out[17];
        ref->quantize_mxfp4(out, row, 32, 1);
        assert(out[0] == 130);
        float x[32] = { 0 }, y;
        x[0] = 1;
        ref->dotv_mxfp4(&y, out, x, 32, 1);
        assert(fabsf(y - 48.f) < 1e-5f);
    }

    const int N = 256, D = 64;
    float *X = malloc(N * 4), *Wf = malloc((size_t)N * D * 4);
    float *o32 = malloc(D * 4), *om4 = malloc(D * 4), *om4a = malloc(D * 4);
    void *w4 = malloc(ref->mxfp4_bytes(N, D));
    void *w4a = malloc(avx->mxfp4_bytes(N, D));
    assert(X && Wf && o32 && om4 && om4a && w4 && w4a);
    for (int i = 0; i < N; i++) X[i] = frand();
    for (int i = 0; i < N * D; i++) Wf[i] = frand();

    ref->quantize_mxfp4(w4, Wf, N, D);
    avx->quantize_mxfp4(w4a, Wf, N, D);
    assert(memcmp(w4, w4a, ref->mxfp4_bytes(N, D)) == 0 && "mxfp4 must be bit-identical");

    ref->dotv_f32(o32, Wf, X, N, D);
    ref->dotv_mxfp4(om4, w4, X, N, D);
    avx->dotv_mxfp4(om4a, w4, X, N, D);
    for (int i = 0; i < D; i++) assert(om4[i] == om4a[i]);

    float err = 0, mag = 0;
    for (int i = 0; i < D; i++) {
        err = fmaxf(err, fabsf(om4[i] - o32[i]));
        mag = fmaxf(mag, fabsf(o32[i]));
    }
    printf("mxfp4 dot rel err vs fp32: %.4f (magnitude %.2f)\n", err / mag, mag);
    assert(err / mag < 0.10f);

    assert(ref->mxfp4_bytes(N, D) < (size_t)N * D * 4 / 3);

    free(X); free(Wf); free(o32); free(om4); free(om4a); free(w4); free(w4a);
    prism_shutdown(rt);
    printf("test_mxfp4 OK (e2m1 coding exact, scale E8M0, bit-identical backends, %.1fx smaller)\n",
           (double)((size_t)N * D * 4) / ref->mxfp4_bytes(N, D));
    return 0;
}
