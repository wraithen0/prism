#ifndef PRISM_KERNEL_SIMD_H
#define PRISM_KERNEL_SIMD_H

#include "prism/prism.h"
#include <immintrin.h>

static prism_kernels kernels;
static int simd_supported(void);

static float simd_dot(const float *a, const float *b, int n);
static float simd_quant(const uint8_t *row, const float *x, int n, int q4);

static void matvec(float *out, const float *w, const float *x, int n, int d) {
#ifdef _OPENMP
    int threshold = kernels.threads <= 4 ? (1 << 16) : (1 << 19);
#pragma omp parallel for schedule(static) num_threads(kernels.threads) if ((long long)n * d >= threshold)
#endif
    for (int j = 0; j < d; j++) out[j] = simd_dot(w + (size_t)j * n, x, n);
}

static void quant_matvec(float *out, const void *w, const float *x, int n, int d, int q4) {
    size_t stride = (size_t)(n / 32) * (q4 ? 18 : 34);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(kernels.threads) if ((long long)n * d >= (1 << 19))
#endif
    for (int j = 0; j < d; j++)
        out[j] = simd_quant((const uint8_t *)w + (size_t)j * stride, x, n, q4);
}

static void matvec_q8(float *out, const void *w, const float *x, int n, int d) {
    quant_matvec(out, w, x, n, d, 0);
}

static void matvec_q4(float *out, const void *w, const float *x, int n, int d) {
    quant_matvec(out, w, x, n, d, 1);
}

static int simd_init(prism_plugin *self, prism_host *host) {
    self->state = host;
    return 0;
}

static int simd_start(prism_plugin *self) {
    prism_host *host = self->state;
    if (!simd_supported()) {
        if (!prism_is_active(host, "kernels.active", self->name, "kernel.ref")) return 0;
        host->log(host, PRISM_LOG_ERROR, "%s unavailable on this CPU; use kernel.ref", self->name);
        return -1;
    }
    prism_service *base = NULL;
    if (!strcmp(self->name, "kernel.avx512")) base = host->require(host, "?kernel.avx2");
    if (!base) base = host->require(host, "kernel.ref");
    if (!base) return -1;
    kernels = *(const prism_kernels *)base->iface;
    kernels.dot_f32 = simd_dot;
    kernels.dotv_f32 = matvec;
    kernels.dotv_q8_0 = matvec_q8;
    kernels.dotv_q4_0 = matvec_q4;
    return host->provide(host, self->name, &kernels, self);
}

static const prism_plugin *simd_plugin(const char *name) {
    static prism_plugin plugin = {
        .abi = PRISM_ABI, .version = "0.1.0", .layer = PRISM_LAYER_KERNEL,
        .priority = 110, .requires = "kernel.ref", .init = simd_init, .start = simd_start,
    };
    plugin.name = name;
    return &plugin;
}

#endif
