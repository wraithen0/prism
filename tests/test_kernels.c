#include "prism/prism.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rs = 12345;
static float frand(void) {
    rs = rs * 1664525u + 1013904223u;
    return (float)(rs >> 9) / 4194304.0f - 1.0f;
}

int main(void) {
    char *argv[] = { "test_kernels", "--boot.plugins", "kernel.ref", NULL };
    prism_runtime *rt = prism_boot(3, argv);
    assert(rt);
    prism_host *h = prism_runtime_host(rt);
    prism_service *svc = h->require(h, "kernel.ref");
    assert(svc);
    const prism_kernels *k = svc->iface;

    /* Binary16 subnormals are integer multiples of 2^-24 in GGUF block scales. */
    for (uint16_t i = 1; i < 0x400; ++i) {
        assert(prism_f16_to_f32(i) == i * 0x1p-24f);
        assert(prism_f16_to_f32(i | 0x8000u) == -i * 0x1p-24f);
    }
    assert(signbit(prism_f16_to_f32(0x8000)));

    float a[4] = { 1, 2, 3, 4 }, b[4] = { 5, 6, 7, 8 };
    assert(fabsf(k->dot_f32(a, b, 4) - 70.f) < 1e-5f);

    float W[6] = { 1, 0, 2, 0, 1, 1 }, x[3] = { 1, 2, 3 }, out[2];
    k->dotv_f32(out, W, x, 3, 2);
    assert(fabsf(out[0] - 7.f) < 1e-5f && fabsf(out[1] - 5.f) < 1e-5f);

    float xn[4] = { 3, 4, 0, 0 }, w4[4] = { 1, 1, 1, 1 }, on[4];
    k->rmsnorm(on, xn, w4, 4, 1e-5f);
    assert(fabsf(on[0] - 1.2f) < 1e-3f && fabsf(on[1] - 1.6f) < 1e-3f);

    float s[3] = { 1, 2, 3 };
    k->softmax(s, 3);
    assert(fabsf(s[0] + s[1] + s[2] - 1.f) < 1e-5f);
    assert(s[2] > s[1] && s[1] > s[0]);

    float v[4] = { 1, 0, 0, 1 }, v0[4];
    memcpy(v0, v, sizeof v);
    k->rope(v, 1, 4, 0, 10000.f);
    assert(memcmp(v, v0, sizeof v) == 0);
    k->rope(v, 1, 4, 1, 10000.f);
    for (int i = 0; i < 2; i++)
        assert(fabsf(v[2 * i] * v[2 * i] + v[2 * i + 1] * v[2 * i + 1] - 1.f) < 1e-4f);

    float g[1] = { 1 }, u[1] = { 2 }, sm[1];
    k->silu_mul(sm, g, u, 1);
    assert(fabsf(sm[0] - 2.f / (1.f + expf(-1.f))) < 1e-4f);

    const int N = 256, D = 64;
    float *X = malloc(N * 4), *Wf = malloc((size_t)N * D * 4);
    float *o32 = malloc(D * 4), *oq = malloc(D * 4);
    void *wq8 = malloc(k->q8_0_bytes(N, D));
    void *wq4 = malloc(k->q4_0_bytes(N, D));
    assert(X && Wf && o32 && oq && wq8 && wq4);
    for (int i = 0; i < N; i++) X[i] = frand();
    for (int i = 0; i < (int)((size_t)N * D); i++) Wf[i] = frand();

    k->dotv_f32(o32, Wf, X, N, D);
    k->quantize_q8_0(wq8, Wf, N, D);
    k->dotv_q8_0(oq, wq8, X, N, D);
    float err8 = 0, mag = 0;
    for (int i = 0; i < D; i++) {
        err8 = fmaxf(err8, fabsf(oq[i] - o32[i]));
        mag = fmaxf(mag, fabsf(o32[i]));
    }
    assert(err8 / mag < 0.02f);

    k->quantize_q4_0(wq4, Wf, N, D);
    k->dotv_q4_0(oq, wq4, X, N, D);
    float err4 = 0;
    for (int i = 0; i < D; i++) err4 = fmaxf(err4, fabsf(oq[i] - o32[i]));
    assert(err4 / mag < 0.15f);

    printf("test_kernels OK (q8 err %.2e, q4 err %.2e, magnitude %.2e)\n", err8, err4, mag);
    free(X); free(Wf); free(o32); free(oq); free(wq8); free(wq4);
    prism_shutdown(rt);
    return 0;
}
