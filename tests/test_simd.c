#include "prism/prism.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

static void compare(const float *ref, const float *y, int n) {
    for (int i = 0; i < n; i++) assert(fabsf(ref[i] - y[i]) < 2e-4f * (1 + fabsf(ref[i])));
}

static void check(char *name, int supported) {
    char *args[] = {"test", "--boot.plugins", "kernel.ref,kernel.sse2,kernel.avx512",
                    "--kernels.active", name, "--kernels.threads", "2"};
    prism_runtime *rt = prism_boot(7, args);
    if (!supported) {
        assert(!rt);
        printf("%s unavailable: rejected explicit selection\n", name);
        return;
    }
    assert(rt);
    prism_host *h = prism_runtime_host(rt);
    const prism_kernels *k = h->require(h, name)->iface, *ref = h->require(h, "kernel.ref")->iface;
    enum { N = 288, D = 1821 };
    static float x[N + 1], w[N * D + 1], expected[D], actual[D];
    static uint8_t packed[N / 32 * D * 34 + 1];
    for (int i = 0; i <= N; i++) x[i] = (i % 19 - 9) / 17.f;
    for (int i = 0; i <= N * D; i++) w[i] = (i % 31 - 15) / 29.f;
    for (int n = 1; n <= 129; n++) {
        ref->dotv_f32(expected, w + 1, x + 1, n, 5);
        k->dotv_f32(actual, w + 1, x + 1, n, 5);
        compare(expected, actual, 5);
        assert(fabsf(expected[0] - k->dot_f32(x + 1, w + 1, n)) < 1e-5f);
    }
    ref->dotv_f32(expected, w, x, N, D);
    k->dotv_f32(actual, w, x, N, D);
    compare(expected, actual, D);
    ref->quantize_q8_0(packed + 1, w, N, D);
    packed[3] = 128;
    packed[4] = 127;
    ref->dotv_q8_0(expected, packed + 1, x, N, D);
    k->dotv_q8_0(actual, packed + 1, x, N, D);
    compare(expected, actual, D);
    ref->quantize_q4_0(packed + 1, w, N, D);
    ref->dotv_q4_0(expected, packed + 1, x, N, D);
    k->dotv_q4_0(actual, packed + 1, x, N, D);
    compare(expected, actual, D);
    uint8_t subnormal[34] = {1, 0, 3};
    const float unit[32] = {1};
    k->dotv_q8_0(actual, subnormal, unit, 32, 1);
    assert(actual[0] == 3 * 0x1p-24f);
    prism_shutdown(rt);
    printf("%s OK (F32 tails, Q8_0, Q4_0, unaligned inputs)\n", name);
}

int main(void) {
    check("kernel.sse2", 1);
    check("kernel.avx512", __builtin_cpu_supports("avx512f"));
    return 0;
}
