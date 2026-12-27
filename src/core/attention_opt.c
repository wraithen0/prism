#include "prism/prism.h"

#include <immintrin.h>
#include <math.h>
#include <string.h>

void attention_scores(const float *q, const float *k, float *scores,
                      int seq_len, int head_size, int n_heads, int n_kv) {
    float scale = 1.0f / sqrtf((float)head_size);
    int kv_mul = n_heads / n_kv;

    for (int hh = 0; hh < n_heads; hh++) {
        const float *q_h = q + (size_t)hh * head_size;
        int kv_head = hh / kv_mul;
        float *scores_h = scores + (size_t)hh * seq_len;

        for (int t = 0; t < seq_len; t++) {
            const float *k_t = k + (size_t)(t * n_kv + kv_head) * head_size;
            float dot = 0.0f;

            int i = 0;
            __m256 acc = _mm256_setzero_ps();
            for (; i + 8 <= head_size; i += 8) {
                __m256 a = _mm256_loadu_ps(q_h + i);
                __m256 b = _mm256_loadu_ps(k_t + i);
                acc = _mm256_fmadd_ps(a, b, acc);
            }

            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            lo = _mm_add_ps(lo, hi);
            __m128 shuf = _mm_movehdup_ps(lo);
            __m128 sums = _mm_add_ps(lo, shuf);
            shuf = _mm_movehl_ps(shuf, sums);
            sums = _mm_add_ss(sums, shuf);
            dot = _mm_cvtss_f32(sums);

            for (; i < head_size; i++) {
                dot += q_h[i] * k_t[i];
            }

            scores_h[t] = dot * scale;
        }
    }
}

void attention_weighted_sum(const float *scores, const float *v, float *out,
                            int seq_len, int head_size, int n_heads, int n_kv) {
    int kv_mul = n_heads / n_kv;

    for (int hh = 0; hh < n_heads; hh++) {
        const float *scores_h = scores + (size_t)hh * seq_len;
        int kv_head = hh / kv_mul;
        float *out_h = out + (size_t)hh * head_size;

        memset(out_h, 0, (size_t)head_size * sizeof(float));

        for (int t = 0; t < seq_len; t++) {
            float weight = scores_h[t];
            const float *v_t = v + (size_t)(t * n_kv + kv_head) * head_size;

            int i = 0;
            __m256 w = _mm256_set1_ps(weight);
            for (; i + 8 <= head_size; i += 8) {
                __m256 acc = _mm256_loadu_ps(out_h + i);
                __m256 val = _mm256_loadu_ps(v_t + i);
                acc = _mm256_fmadd_ps(w, val, acc);
                _mm256_storeu_ps(out_h + i, acc);
            }

            for (; i < head_size; i++) {
                out_h[i] += weight * v_t[i];
            }
        }
    }
}

void attention_scores_batched(const prism_kernels *k, const float *Q, const float *K,
                              float *scores, int scores_stride, int kv_dim,
                              const int *upto, int n_q, int head_size,
                              int n_heads, int n_kv) {
    float sh = sqrtf((float)head_size);
    int kv_mul = n_heads / n_kv;
    int max_pos = 0;
    for (int qi = 0; qi < n_q; qi++)
        if (upto[qi] > max_pos) max_pos = upto[qi];

    for (int t = 0; t < max_pos; t++) {
        const float *k_t = K + (size_t)t * kv_dim;
        for (int qi = 0; qi < n_q; qi++) {
            if (t >= upto[qi]) continue;
            const float *q_h = Q + (size_t)qi * n_heads * head_size;
            float *s_q = scores + (size_t)qi * n_heads * scores_stride + t;
            for (int hh = 0; hh < n_heads; hh++)
                s_q[(size_t)hh * scores_stride] =
                    k->dot_f32(q_h + (size_t)hh * head_size,
                               k_t + (size_t)(hh / kv_mul) * head_size,
                               head_size) / sh;
        }
    }
}

void attention_fused(const float *q, const float *k, const float *v, float *out,
                     int seq_len, int head_size, int n_heads, int n_kv) {
    float scale = 1.0f / sqrtf((float)head_size);
    int kv_mul = n_heads / n_kv;

    for (int hh = 0; hh < n_heads; hh++) {
        const float *q_h = q + (size_t)hh * head_size;
        int kv_head = hh / kv_mul;
        float *out_h = out + (size_t)hh * head_size;

        memset(out_h, 0, (size_t)head_size * sizeof(float));

        float scores[2048];
        float max_score = -1e30f;

        for (int t = 0; t < seq_len; t++) {
            const float *k_t = k + (size_t)(t * n_kv + kv_head) * head_size;
            float dot = 0.0f;

            int i = 0;
            __m256 acc = _mm256_setzero_ps();
            for (; i + 8 <= head_size; i += 8) {
                __m256 a = _mm256_loadu_ps(q_h + i);
                __m256 b = _mm256_loadu_ps(k_t + i);
                acc = _mm256_fmadd_ps(a, b, acc);
            }
            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            lo = _mm_add_ps(lo, hi);
            __m128 shuf = _mm_movehdup_ps(lo);
            __m128 sums = _mm_add_ps(lo, shuf);
            shuf = _mm_movehl_ps(shuf, sums);
            sums = _mm_add_ss(sums, shuf);
            dot = _mm_cvtss_f32(sums);
            for (; i < head_size; i++) dot += q_h[i] * k_t[i];

            scores[t] = dot * scale;
            if (scores[t] > max_score) max_score = scores[t];
        }

        float sum_exp = 0.0f;
        for (int t = 0; t < seq_len; t++) {
            scores[t] = expf(scores[t] - max_score);
            sum_exp += scores[t];
        }
        float inv_sum = 1.0f / sum_exp;

        for (int t = 0; t < seq_len; t++) {
            float weight = scores[t] * inv_sum;
            const float *v_t = v + (size_t)(t * n_kv + kv_head) * head_size;

            int i = 0;
            __m256 w = _mm256_set1_ps(weight);
            for (; i + 8 <= head_size; i += 8) {
                __m256 acc = _mm256_loadu_ps(out_h + i);
                __m256 val = _mm256_loadu_ps(v_t + i);
                acc = _mm256_fmadd_ps(w, val, acc);
                _mm256_storeu_ps(out_h + i, acc);
            }
            for (; i < head_size; i++) {
                out_h[i] += weight * v_t[i];
            }
        }
    }
}

static void dequant_q8_0_row(float *dst, const uint8_t *src, int n) {
    for (int i = 0; i < n; i += 32) {
        float scale = prism_f16_to_f32(src[0] | (src[1] << 8));
        const int8_t *q = (const int8_t *)(src + 2);
        for (int j = 0; j < 32; j++) {
            dst[i + j] = scale * (float)q[j];
        }
        src += 34;
    }
}

void kv_cache_dequant(const char *cache, float *out, int pos, int kv_dim) {
    dequant_q8_0_row(out, (const uint8_t *)cache + (size_t)pos * prism_q8_row_bytes(kv_dim), kv_dim);
}

static void quantize_row_q8_0(char *dst, const float *src, int n) {
    for (int i = 0; i < n; i += 32) {

        float max_abs = 0.0f;
        for (int j = 0; j < 32; j++) {
            float abs_val = fabsf(src[i + j]);
            if (abs_val > max_abs) max_abs = abs_val;
        }

        float scale = max_abs / 127.0f;
        if (scale == 0.0f) scale = 1.0f;
        uint16_t scale_f16 = prism_f32_to_f16(scale);

        dst[0] = (uint8_t)(scale_f16 & 0xFF);
        dst[1] = (uint8_t)((scale_f16 >> 8) & 0xFF);

        int8_t *q = (int8_t *)(dst + 2);
        for (int j = 0; j < 32; j++) {
            q[j] = (int8_t)roundf(src[i + j] / scale);
        }
        dst += 34;
    }
}

void kv_cache_update(float *kcache, float *vcache, const float *k, const float *v,
                     int layer, int pos, int seq_len, int kv_dim, int kv_q8) {
    if (kv_q8) {
        size_t rb = prism_q8_row_bytes(kv_dim);
        quantize_row_q8_0((char *)kcache + ((size_t)layer * seq_len + pos) * rb, k, kv_dim);
        quantize_row_q8_0((char *)vcache + ((size_t)layer * seq_len + pos) * rb, v, kv_dim);
    } else {
        float *kc = kcache + ((size_t)layer * seq_len + pos) * kv_dim;
        float *vc = vcache + ((size_t)layer * seq_len + pos) * kv_dim;
        memcpy(kc, k, (size_t)kv_dim * sizeof(float));
        memcpy(vc, v, (size_t)kv_dim * sizeof(float));
    }
}

void dequant_row(float *dst, const void *src, int type, int n) {
    if (type == 1) {

        dequant_q8_0_row(dst, src, n);
    }

}
