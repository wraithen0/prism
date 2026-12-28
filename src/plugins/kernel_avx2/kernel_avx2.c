#include "prism/prism.h"

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static int g_threads = 1;

#define OMP_MIN_WORK (1 << 19)

static void dotv_f32(float *out, const float *w, const float *x, int n, int d) {
#ifdef _OPENMP
    /* Small teams amortize the barrier on 256 KiB projections; larger teams need more work. */
    const int min_work = g_threads <= 4 ? (1 << 16) : OMP_MIN_WORK;
#pragma omp parallel for schedule(static) num_threads(g_threads) if ((long long)n * d >= min_work)
#endif
    for (int j = 0; j < d; j++) {
        const float *row = w + (size_t)j * n;
        /* Stream both cache lines per iteration, staying inside the mapped weights. */
        enum { ahead = 384 };
        const float *prefetch = (size_t)(d - j - 1) * n >= ahead ? row + ahead : row;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
        int i = 0;
        for (; i + 32 <= n; i += 32) {
            _mm_prefetch((const char *)(prefetch + i), _MM_HINT_T0);
            _mm_prefetch((const char *)(prefetch + i + 16), _MM_HINT_T0);
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + i),      _mm256_loadu_ps(x + i),      acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(row + i + 8),  _mm256_loadu_ps(x + i + 8),  acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(row + i + 16), _mm256_loadu_ps(x + i + 16), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(row + i + 24), _mm256_loadu_ps(x + i + 24), acc3);
        }
        __m256 acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        for (; i + 8 <= n; i += 8)
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(row + i), _mm256_loadu_ps(x + i), acc);
        if (i < n) {
            __attribute__((aligned(32))) float tmp[8] = { 0 };
            memcpy(tmp, row + i, (size_t)(n - i) * 4);
            __attribute__((aligned(32))) float xtmp[8] = { 0 };
            memcpy(xtmp, x + i, (size_t)(n - i) * 4);
            acc = _mm256_fmadd_ps(_mm256_load_ps(tmp), _mm256_load_ps(xtmp), acc);
        }
        __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
        lo = _mm_add_ps(lo, hi);
        __m128 shuf = _mm_movehdup_ps(lo);
        __m128 sums = _mm_add_ps(lo, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        sums = _mm_add_ss(sums, shuf);
        out[j] = _mm_cvtss_f32(sums);
    }
}

/* Keep the normal block-scale path inline without requiring F16C on AVX2 hosts. */
static inline float h2f(uint16_t h) {
    unsigned magnitude = h & 0x7fffu;
    if (magnitude - 0x0400u >= 0x7c00u - 0x0400u) return prism_f16_to_f32(h);
    uint32_t bits = ((uint32_t)(h & 0x8000u) << 16) |
                    ((magnitude << 13) + (112u << 23));
    return _mm_cvtss_f32(_mm_castsi128_ps(_mm_cvtsi32_si128((int)bits)));
}

static void dotv_q8_0(float *out, const void *w, const float *x, int n, int d) {
    const uint8_t *W = w;
    const size_t row_bytes = (size_t)(n / 32) * 34;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(g_threads) if ((long long)n * d >= OMP_MIN_WORK)
#endif
    for (int j = 0; j < d; j++) {
        const uint8_t *row = W + (size_t)j * row_bytes;
        __m256 acc = _mm256_setzero_ps();
        for (int b = 0; b < n; b += 32) {
            float s = h2f(row[0] | (row[1] << 8));
            /* Widen eight signed bytes directly from memory, in the original FMA order. */
            __m256 blk = _mm256_setzero_ps();
            for (int i = 24; i >= 0; i -= 8) {
                __m128i q = _mm_loadl_epi64((const __m128i *)(row + 2 + i));
                __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
                blk = _mm256_fmadd_ps(f, _mm256_loadu_ps(x + b + i), blk);
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(s), blk, acc);
            row += 34;
        }

        __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
        lo = _mm_add_ps(lo, hi);
        __m128 shuf = _mm_movehdup_ps(lo);
        __m128 sums = _mm_add_ps(lo, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        sums = _mm_add_ss(sums, shuf);
        out[j] = _mm_cvtss_f32(sums);
    }
}

static inline float hsum256(__m256 v) {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

static void dotv_q4_0(float *out, const void *w, const float *x, int n, int d) {
    const uint8_t *W = w;
    const size_t row_bytes = (size_t)(n / 32) * 18;
    const __m128i msk = _mm_set1_epi8(0x0F), bias = _mm_set1_epi8(8);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(g_threads) if ((long long)n * d >= OMP_MIN_WORK)
#endif
    for (int j = 0; j < d; j++) {
        const uint8_t *row = W + (size_t)j * row_bytes;
        const float *xx = x;

        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        int b = 0;
        for (; b + 128 <= n; b += 128, row += 72, xx += 128) {
            for (int blk = 0; blk < 4; blk++) {
                const uint8_t *q = row + (size_t)blk * 18;
                float s = h2f(q[0] | (q[1] << 8));
                __m256 sv = _mm256_set1_ps(s);
                __m128i codes = _mm_loadu_si128((const __m128i *)(q + 2));

                __m128i e0  = _mm_sub_epi8(_mm_and_si128(codes, msk), bias);
                __m128i e16 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(codes, 4), msk), bias);
                __m256 c0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e0)), sv);
                __m256 c1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e0, 8))), sv);
                __m256 c2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(e16)), sv);
                __m256 c3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(e16, 8))), sv);
                const float *xq = xx + (size_t)blk * 32;
                a0 = _mm256_fmadd_ps(c0, _mm256_loadu_ps(xq),      a0);
                a1 = _mm256_fmadd_ps(c1, _mm256_loadu_ps(xq + 8),  a1);
                a2 = _mm256_fmadd_ps(c2, _mm256_loadu_ps(xq + 16), a2);
                a3 = _mm256_fmadd_ps(c3, _mm256_loadu_ps(xq + 24), a3);
            }
        }
        float acc = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        for (; b < n; b += 32, row += 18, xx += 32) {
            float s = h2f(row[0] | (row[1] << 8));
            const uint8_t *q = row + 2;
            for (int i = 0; i < 16; i++)
                acc += s * ((float)((q[i] & 0xF) - 8) * xx[i] + (float)((q[i] >> 4) - 8) * xx[i + 16]);
        }
        out[j] = acc;
    }
}

static void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    float ss = 0.f;
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    ss = _mm_cvtss_f32(sums);
    for (; i < n; i++) ss += x[i] * x[i];
    float inv = 1.f / sqrtf(ss / n + eps);
    __m256 vinV = _mm256_set1_ps(inv);
    for (i = 0; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 ww = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(ww, _mm256_mul_ps(vinV, v)));
    }
    for (; i < n; i++) out[i] = w[i] * (inv * x[i]);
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

            float val = (float)pos * powf(theta, -(float)i / (float)head_dim);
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
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(a + i, _mm256_add_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i)));
    for (; i < n; i++) a[i] += b[i];
}

static void copy(float *dst, const float *src, int n) { memcpy(dst, src, (size_t)n * 4); }

static float dot_f32(const float *a, const float *b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    float s = 0.f;
    for (; i < n; i++) s += a[i] * b[i];
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums) + s;
}

static void q8_0_block(const float *row, uint8_t *out, int b) {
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
}

static void quantize_q8_0(void *dst, const float *src, int n, int d) {
    uint8_t *out = dst;
    for (int j = 0; j < d; j++) {
        const float *row = src + (size_t)j * n;
        for (int b = 0; b < n; b += 32) { q8_0_block(row, out, b); out += 34; }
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

static prism_host *g_host;

/* Discovery and startup also run on SSE2-only hosts. */
__attribute__((target("no-avx,no-avx2,no-fma")))
static int kern_init(prism_plugin *self, prism_host *host) {
    (void)self;
    g_host = host;
    return 0;
}

static prism_kernels K;

__attribute__((target("no-avx,no-avx2,no-fma")))
static int kern_start(prism_plugin *self) {
    (void)self;
    prism_host *h = g_host;
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {

        if (!prism_is_active(h, "kernels.active", "kernel.avx2", "kernel.ref")) {
            h->log(h, PRISM_LOG_INFO, "kernel.avx2: CPU lacks AVX2/FMA — declining (use kernel.ref)");
            return 0;
        }
        h->log(h, PRISM_LOG_ERROR, "kernel.avx2: CPU lacks AVX2/FMA; use kernel.ref");
        return -1;
    }
    long t = h->cfg_int(h, "kernels.threads", 0);
    if (t <= 0) {
#ifdef _OPENMP
        t = omp_get_max_threads();
#else
        t = 1;
#endif
    }
    g_threads = (int)t;
    K = (prism_kernels){
        .abi = PRISM_ABI, .threads = (int)t,
        .dotv_f32 = dotv_f32, .dotv_q8_0 = dotv_q8_0, .dotv_q4_0 = dotv_q4_0,
        .quantize_q8_0 = quantize_q8_0, .quantize_q4_0 = quantize_q4_0,
        .q8_0_bytes = q8_0_bytes, .q4_0_bytes = q4_0_bytes,
    .rmsnorm = rmsnorm, .softmax = softmax, .rope = rope,
    .silu_mul = silu_mul, .add = add, .copy = copy, .dot_f32 = dot_f32,

    .dotv_mxfp4 = prism_dotv_mxfp4,
    .quantize_mxfp4 = prism_quantize_mxfp4,
    .mxfp4_bytes = prism_mxfp4_bytes,
};
    h->log(h, PRISM_LOG_DEBUG, "kernel.avx2: %d thread(s), avx2+fma", (int)t);
    return h->provide(h, "kernel.avx2", &K, self);
}

__attribute__((target("no-avx,no-avx2,no-fma")))
const prism_plugin *prism_plugin__kernel_avx2(void) {
    static prism_plugin p = {
        .abi = PRISM_ABI, .name = "kernel.avx2", .version = "0.1.0",
        .layer = PRISM_LAYER_KERNEL, .priority = 90,
        .init = kern_init, .start = kern_start,
    };
    return &p;
}
