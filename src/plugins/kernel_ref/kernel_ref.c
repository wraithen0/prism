#include "prism/prism.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static int g_threads = 1;

#define OMP_MIN_WORK (1 << 19)

static uint16_t load_h(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static void dotv_f32(float *out, const float *w, const float *x, int n, int d) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(g_threads) if ((long long)n * d >= OMP_MIN_WORK)
#endif
    for (int j = 0; j < d; j++) {
        const float *row = w + (size_t)j * n;
        float s = 0.f;
        for (int i = 0; i < n; i++) s += row[i] * x[i];
        out[j] = s;
    }
}

static void dotv_q8_0(float *out, const void *w, const float *x, int n, int d) {
    const uint8_t *W = w;
    const size_t row_bytes = (size_t)(n / 32) * 34;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(g_threads) if ((long long)n * d >= OMP_MIN_WORK)
#endif
    for (int j = 0; j < d; j++) {
        const uint8_t *row = W + (size_t)j * row_bytes;
        float acc = 0.f;
        for (int b = 0; b < n; b += 32) {
            float s = prism_f16_to_f32(load_h(row));
            const int8_t *q = (const int8_t *)(row + 2);
            float sum = 0.f;
            for (int i = 0; i < 32; i++) sum += (float)q[i] * x[b + i];
            acc += s * sum;
            row += 34;
        }
        out[j] = acc;
    }
}

static void dotv_q4_0(float *out, const void *w, const float *x, int n, int d) {
    const uint8_t *W = w;
    const size_t row_bytes = (size_t)(n / 32) * 18;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(g_threads) if ((long long)n * d >= OMP_MIN_WORK)
#endif
    for (int j = 0; j < d; j++) {
        const uint8_t *row = W + (size_t)j * row_bytes;
        float acc = 0.f;
        for (int b = 0; b < n; b += 32) {
            float s = prism_f16_to_f32(load_h(row));
            const uint8_t *q = row + 2;
            float sum = 0.f;

            for (int i = 0; i < 16; i++) {
                int lo = (q[i] & 0xF) - 8;
                int hi = (q[i] >> 4) - 8;
                sum += (float)lo * x[b + i] + (float)hi * x[b + i + 16];
            }
            acc += s * sum;
            row += 18;
        }
        out[j] = acc;
    }
}

static void quantize_q8_0(void *dst, const float *src, int n, int d) {
    uint8_t *out = dst;
    for (int j = 0; j < d; j++) {
        const float *row = src + (size_t)j * n;
        for (int b = 0; b < n; b += 32) {
            float amax = 0.f;
            for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(row[b + i]));
            float dd = amax > 0.f ? amax / 127.f : 1.f;
            uint16_t dh = prism_f32_to_f16(dd);
            memcpy(out, &dh, 2);
            int8_t *q = (int8_t *)(out + 2);
            for (int i = 0; i < 32; i++) {
                int v = (int)lrintf(row[b + i] / dd);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                q[i] = (int8_t)v;
            }
            out += 34;
        }
    }
}

static void quantize_q4_0(void *dst, const float *src, int n, int d) {
    uint8_t *out = dst;
    for (int j = 0; j < d; j++) {
        const float *row = src + (size_t)j * n;
        for (int b = 0; b < n; b += 32) {
            float smax = 0.f;
            for (int i = 0; i < 32; i++) { float v = row[b + i]; if (fabsf(v) > fabsf(smax)) smax = v; }
            float dd = smax / -8.f;
            float id = dd != 0.f ? 1.f / dd : 0.f;
            uint16_t dh = prism_f32_to_f16(dd);
            memcpy(out, &dh, 2);

            for (int i = 0; i < 16; i++) {
                int lo = (int)lrintf(row[b + i] * id) + 8;
                int hi = (int)lrintf(row[b + i + 16] * id) + 8;
                if (lo > 15) lo = 15;
                if (lo < 0) lo = 0;
                if (hi > 15) hi = 15;
                if (hi < 0) hi = 0;
                out[2 + i] = (uint8_t)(lo | (hi << 4));
            }
            out += 18;
        }
    }
}

static size_t q8_0_bytes(int n, int d) { return (size_t)(n / 32) * 34 * d; }
static size_t q4_0_bytes(int n, int d) { return (size_t)(n / 32) * 18 * d; }

static void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    float ss = 0.f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.f / sqrtf(ss / n + eps);
    for (int i = 0; i < n; i++) out[i] = w[i] * (ss * x[i]);
}

static void softmax(float *x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

static void rope(float *vec, int n_heads, int head_dim, int pos, float theta) {
    for (int h = 0; h < n_heads; h++) {
        float *v = vec + (size_t)h * head_dim;
        for (int i = 0; i < head_dim; i += 2) {

            float freq = powf(theta, -(float)i / (float)head_dim);
            float val = (float)pos * freq;
            float c = cosf(val), s = sinf(val);
            float v0 = v[i], v1 = v[i + 1];
            v[i] = v0 * c - v1 * s;
            v[i + 1] = v0 * s + v1 * c;
        }
    }
}

static void silu_mul(float *out, const float *g, const float *u, int n) {
    for (int i = 0; i < n; i++) {
        float sg = 1.f / (1.f + expf(-g[i]));
        out[i] = g[i] * sg * u[i];
    }
}

static void add(float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) a[i] += b[i];
}

static void copy(float *dst, const float *src, int n) {
    memcpy(dst, src, (size_t)n * sizeof(float));
}

static float dot_f32(const float *a, const float *b, int n) {
    float s = 0.f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static prism_kernels KERNELS = {
    .abi = PRISM_ABI,
    .threads = 1,
    .dotv_f32 = dotv_f32,
    .dotv_q8_0 = dotv_q8_0,
    .dotv_q4_0 = dotv_q4_0,
    .quantize_q8_0 = quantize_q8_0,
    .quantize_q4_0 = quantize_q4_0,
    .q8_0_bytes = q8_0_bytes,
    .q4_0_bytes = q4_0_bytes,
    .rmsnorm = rmsnorm,
    .softmax = softmax,
    .rope = rope,
    .silu_mul = silu_mul,
    .add = add,
    .copy = copy,
    .dot_f32 = dot_f32,
    .dotv_mxfp4 = prism_dotv_mxfp4,
    .quantize_mxfp4 = prism_quantize_mxfp4,
    .mxfp4_bytes = prism_mxfp4_bytes,
};

static prism_host *g_host;

static int kern_init(prism_plugin *self, prism_host *host) {
    (void)self;
    g_host = host;
    return host->provide(host, "kernel.ref", &KERNELS, self);
}

static int kern_start(prism_plugin *self) {
    (void)self;
    const char *ts = g_host->cfg(g_host, "kernels.threads", "0");
    long t = strtol(ts, NULL, 10);
    if (t <= 0) {
#ifdef _OPENMP
        t = omp_get_max_threads();
#else
        t = 1;
#endif
    }
    g_threads = (int)t;
    KERNELS.threads = (int)t;
    g_host->log(g_host, PRISM_LOG_DEBUG, "kernel.ref: %d thread(s)%s", (int)t,
#ifdef _OPENMP
                " (openmp)"
#else
                ""
#endif
    );
    return 0;
}

const prism_plugin *prism_plugin__kernel_ref(void) {
    static prism_plugin p = {
        .abi = PRISM_ABI, .name = "kernel.ref", .version = "0.1.0",
        .layer = PRISM_LAYER_KERNEL, .priority = 100,
        .init = kern_init, .start = kern_start,
    };
    return &p;
}
