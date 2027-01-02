#ifndef PRISM_VNNI_H
#define PRISM_VNNI_H

#include "prism/prism.h"
#include <immintrin.h>
#include <string.h>

/* Keep two signed byte planes instead of rounding activations to int8.
 * Each group shares the same activation scale and 32-element sum. */
typedef struct KBlock {
    int8_t hi[256], lo[256];
    int32_t sums[8];
    float scale;
} KBlock;

#define VNNI __attribute__((target("avx512f,avx512bw,avx512vnni")))

static inline int vnni_supported(void) {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vnni");
}

VNNI static int pack_k_input(KBlock *dst, const float *x, int n) {
    for (size_t b = 0; b < (size_t)n; b += 256, dst++) {
        int count = n - b < 256 ? (int)(n - b) : 256;
        __m512 peak = _mm512_setzero_ps();
        for (int j = 0; j < count; j += 16) {
            __m512 v = _mm512_abs_ps(_mm512_loadu_ps(x + b + j));
            if (_mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q)) return 0;
            peak = _mm512_max_ps(peak, v);
        }
        float amax = _mm512_reduce_max_ps(peak);
        /* 127 * 256 leaves room for rounding the high plane. */
        float inv = amax == 0 ? 0 : 32512.f / amax;
        if (!__builtin_isfinite(inv) || !__builtin_isfinite(amax)) return 0;
        dst->scale = amax / 32512.f;
        for (int g = 0; g < count / 32; g++) {
            __m512i sum = _mm512_setzero_si512();
            for (int j = 32 * g; j < 32 * (g + 1); j += 16) {
                __m512i v = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x + b + j), _mm512_set1_ps(inv)));
                __m512i hi = _mm512_srai_epi32(_mm512_add_epi32(v, _mm512_set1_epi32(128)), 8);
                _mm_storeu_si128((__m128i *)(dst->hi + j), _mm512_cvtepi32_epi8(hi));
                _mm_storeu_si128((__m128i *)(dst->lo + j), _mm512_cvtepi32_epi8(v));
                sum = _mm512_add_epi32(sum, v);
            }
            dst->sums[g] = _mm512_reduce_add_epi32(sum);
        }
        /* The last Q4_0/Q8_0 pair can contain just one 32-value group. */
        if (count % 64) {
            memset(dst->hi + count, 0, 32);
            memset(dst->lo + count, 0, 32);
            dst->sums[count / 32] = 0;
        }
    }
    return 1;
}

VNNI static inline __attribute__((always_inline))
float vnni_dot_k(const uint8_t *row, const KBlock *x, int n, int five) {
    __m512d acc = _mm512_setzero_pd();
    for (int b = 0; b < n; b += 256, row += five ? 176 : 144, x++) {
        const uint8_t *low = row + (five ? 48 : 16);
        __m512i high = five ? _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(row + 16)))
                            : _mm512_setzero_si512();
        /* Unpack the eight six-bit scales and eight minima four at a time. */
        uint32_t s, m, tail;
        memcpy(&s, row + 4, 4); memcpy(&m, row + 8, 4); memcpy(&tail, row + 12, 4);
        const unsigned mask = 0x0f0f0f0fu, top = 0xc0c0c0c0u;
        __m128i sm = _mm_setr_epi32(s & ~top, (tail & mask) | ((s & top) >> 2),
                                   m & ~top, ((tail >> 4) & mask) | ((m & top) >> 2));
        __m512i factors = _mm512_cvtepu8_epi32(sm);
        __m512i total = _mm512_setzero_si512();
        for (int g = 0; g < 8; g += 2) {
            __m512i bytes = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *)(low + g * 16)));
            __m512i q = _mm512_and_si512(_mm512_mask_srli_epi16(bytes, 0xffff0000u, bytes, 4),
                                         _mm512_set1_epi8(15));
            if (five) {
                __m512i bits = _mm512_mask_blend_epi32(0xff00, _mm512_set1_epi8(1 << g),
                                                       _mm512_set1_epi8(2 << g));
                q = _mm512_mask_add_epi8(q, _mm512_test_epi8_mask(high, bits), q, _mm512_set1_epi8(16));
            }
            __m512i dots = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q, _mm512_loadu_si512(x->hi + g * 32));
            dots = _mm512_dpbusd_epi32(_mm512_slli_epi32(dots, 8), q, _mm512_loadu_si512(x->lo + g * 32));
            __m512i idx = _mm512_mask_blend_epi32(0xff00, _mm512_set1_epi32(g), _mm512_set1_epi32(g + 1));
            total = _mm512_add_epi32(total, _mm512_mullo_epi32(dots, _mm512_permutexvar_epi32(idx, factors)));
        }
        /* Fold pairs before conversion: 32 * 31 * 32512 * 63 < INT32_MAX.
         * Keep partials in double so a cancelling block cannot erase a small one. */
        __m256i dots = _mm256_add_epi32(_mm512_castsi512_si256(total), _mm512_extracti64x4_epi64(total, 1));
        __m256i mins = _mm256_cvtepu8_epi32(_mm_srli_si128(sm, 8));
        __m256i offset = _mm256_mullo_epi32(mins, _mm256_loadu_si256((const __m256i *)x->sums));
        double d = prism_f16_to_f32(row[0] | (row[1] << 8)) * (double)x->scale;
        double dm = prism_f16_to_f32(row[2] | (row[3] << 8)) * (double)x->scale;
        acc = _mm512_fmadd_pd(_mm512_cvtepi32_pd(dots), _mm512_set1_pd(d), acc);
        acc = _mm512_fnmadd_pd(_mm512_cvtepi32_pd(offset), _mm512_set1_pd(dm), acc);
    }
    return (float)_mm512_reduce_add_pd(acc);
}

VNNI static float vnni_row(const uint8_t *row, const KBlock *x, int n, int five) {
    return five ? vnni_dot_k(row, x, n, 1) : vnni_dot_k(row, x, n, 0);
}

/* Each half of a register covers one 32-value block. Broadcast its own
 * FP16 multiplier and reuse the unpacked weights across prompt tokens. */
VNNI static inline __attribute__((always_inline))
void vnni_blocks(float *out, int ld, const uint8_t *row, const KBlock *x,
                 int n, int count, int q4) {
    const int bytes = q4 ? 18 : 34;
    size_t stride = ((size_t)n + 255) / 256;
    __m512 acc[4] = {0};
    for (int left = n; left > 0; left -= 64) {
        const uint8_t *p = left >= 64 ? row + bytes : row;
        __m512i q;
        if (q4) {
            __m256i codes = _mm256_loadu2_m128i((const __m128i *)(p + 2), (const __m128i *)(row + 2));
            __m512i pair = _mm512_inserti64x4(_mm512_castsi256_si512(codes), _mm256_srli_epi16(codes, 4), 1);
            q = _mm512_and_si512(_mm512_shuffle_i32x4(pair, pair, 0xd8), _mm512_set1_epi8(15));
        } else {
            __m256i a = _mm256_loadu_si256((const __m256i *)(row + 2));
            __m256i b = _mm256_loadu_si256((const __m256i *)(p + 2));
            q = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1),
                                 _mm512_set1_epi8(-128));
        }
        __m128i d0 = _mm_set1_epi16(row[0] | (row[1] << 8));
        __m128i d1 = _mm_set1_epi16(p[0] | (p[1] << 8));
        __m512 scales = _mm512_cvtph_ps(_mm256_set_m128i(d1, d0));
        int i = (n - left) % 256;
        for (int t = 0; t < count; t++) {
            const KBlock *a = x + t * stride + (n - left) / 256;
            __m512i v = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q, _mm512_loadu_si512(a->hi + i));
            v = _mm512_dpbusd_epi32(_mm512_slli_epi32(v, 8), q, _mm512_loadu_si512(a->lo + i));
            /* Subtract the unsigned bias once per group, before scaling. */
            __m512i sums = _mm512_maskz_expandloadu_epi32(0x0101, a->sums + i / 32);
            v = _mm512_sub_epi32(v, _mm512_slli_epi32(sums, q4 ? 3 : 7));
            __m512 mul = _mm512_mul_ps(scales, _mm512_set1_ps(a->scale));
            acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(v), mul, acc[t]);
        }
        row = p + bytes;
    }
    for (int t = 0; t < count; t++) out[(size_t)t * ld] = _mm512_reduce_add_ps(acc[t]);
}

VNNI static void vnni_rows(float *out, int ld, const uint8_t *row, const KBlock *x,
                           int n, int count, int q4) {
    size_t stride = ((size_t)n + 255) / 256;
    while (count >= 4) {
        if (q4) vnni_blocks(out, ld, row, x, n, 4, 1);
        else vnni_blocks(out, ld, row, x, n, 4, 0);
        if (count == 4) return;
        out += (size_t)4 * ld;
        x += 4 * stride;
        count -= 4;
    }
    for (int t = 0; t < count; t++) {
        if (q4) vnni_blocks(out + (size_t)t * ld, ld, row, x + t * stride, n, 1, 1);
        else vnni_blocks(out + (size_t)t * ld, ld, row, x + t * stride, n, 1, 0);
    }
}

#undef VNNI
#endif
