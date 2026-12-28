#include "../kernel_simd.h"

static int simd_supported(void) { return __builtin_cpu_supports("avx512f"); }

/* Plugin discovery and the CPU check must run before any AVX-512 instruction. */
__attribute__((target("avx512f")))
static float simd_dot(const float *a, const float *b, int n) {
    __m512 u = _mm512_setzero_ps(), v = u, w = u, z = u;
    int i = 0;
    for (; i + 64 <= n; i += 64) {
        u = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), u);
        v = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), v);
        w = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), w);
        z = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), z);
    }
    u = _mm512_add_ps(_mm512_add_ps(u, v), _mm512_add_ps(w, z));
    for (; i + 16 <= n; i += 16)
        u = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), u);
    if (i < n) {
        __mmask16 mask = (1u << (n - i)) - 1;
        u = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, a + i), _mm512_maskz_loadu_ps(mask, b + i), u);
    }
    return _mm512_reduce_add_ps(u);
}

__attribute__((target("avx512f")))
static float simd_quant(const uint8_t *row, const float *x, int n, int q4) {
    __m512 sum = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 32, row += q4 ? 18 : 34) {
        float scale = prism_f16_to_f32(row[0] | (row[1] << 8));
        __m128i codes = _mm_loadu_si128((const __m128i *)(row + 2));
        __m512i a, b;
        if (q4) {
            __m512i bytes = _mm512_cvtepu8_epi32(codes), bias = _mm512_set1_epi32(8);
            a = _mm512_sub_epi32(_mm512_and_si512(bytes, _mm512_set1_epi32(15)), bias);
            b = _mm512_sub_epi32(_mm512_srli_epi32(bytes, 4), bias);
        } else {
            a = _mm512_cvtepi8_epi32(codes);
            b = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(row + 18)));
        }
        __m512 block = _mm512_mul_ps(_mm512_cvtepi32_ps(a), _mm512_loadu_ps(x + i));
        block = _mm512_fmadd_ps(_mm512_cvtepi32_ps(b), _mm512_loadu_ps(x + i + 16), block);
        sum = _mm512_fmadd_ps(block, _mm512_set1_ps(scale), sum);
    }
    return _mm512_reduce_add_ps(sum);
}

const prism_plugin *prism_plugin__kernel_avx512(void) {
    return simd_plugin("kernel.avx512");
}
