#include "../kernel_simd.h"

static int simd_supported(void) { return __builtin_cpu_supports("sse2"); }

static inline float sum4(__m128 a) {
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_shuffle_ps(a, a, 1)));
}

static float simd_dot(const float *a, const float *b, int n) {
    __m128 u = _mm_setzero_ps(), v = u;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        u = _mm_add_ps(u, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
        v = _mm_add_ps(v, _mm_mul_ps(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4)));
    }
    float sum = sum4(_mm_add_ps(u, v));
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

static inline __m128 dot8(__m128i words, const float *x) {
    __m128i sign = _mm_srai_epi16(words, 15);
    __m128 lo = _mm_cvtepi32_ps(_mm_unpacklo_epi16(words, sign));
    __m128 hi = _mm_cvtepi32_ps(_mm_unpackhi_epi16(words, sign));
    return _mm_add_ps(_mm_mul_ps(lo, _mm_loadu_ps(x)), _mm_mul_ps(hi, _mm_loadu_ps(x + 4)));
}

static inline __m128 dot16(__m128i bytes, const float *x) {
    __m128i sign = _mm_cmpgt_epi8(_mm_setzero_si128(), bytes);
    return _mm_add_ps(dot8(_mm_unpacklo_epi8(bytes, sign), x), dot8(_mm_unpackhi_epi8(bytes, sign), x + 8));
}

static float simd_quant(const uint8_t *row, const float *x, int n, int q4) {
    __m128 sum = _mm_setzero_ps();
    for (int i = 0; i < n; i += 32, row += q4 ? 18 : 34) {
        float scale = prism_f16_to_f32(row[0] | (row[1] << 8));
        __m128i a = _mm_loadu_si128((const __m128i *)(row + 2)), b;
        if (q4) {
            __m128i mask = _mm_set1_epi8(15), bias = _mm_set1_epi8(8);
            b = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(a, 4), mask), bias);
            a = _mm_sub_epi8(_mm_and_si128(a, mask), bias);
        } else b = _mm_loadu_si128((const __m128i *)(row + 18));
        __m128 block = _mm_add_ps(dot16(a, x + i), dot16(b, x + i + 16));
        sum = _mm_add_ps(sum, _mm_mul_ps(block, _mm_set1_ps(scale)));
    }
    return sum4(sum);
}

const prism_plugin *prism_plugin__kernel_sse2(void) {
    return simd_plugin("kernel.sse2");
}
