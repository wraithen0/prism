#include "prism/prism.h"

#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define L1_CACHE_SIZE  32768
#define L2_CACHE_SIZE  262144
#define L3_CACHE_SIZE  8388608
#define CACHE_LINE_SIZE 64

#define MC  64
#define KC  256
#define NC  64

static void micro_kernel_4x12(const float *A, const float *B, float *C,
                               int K, int N, int lda, int ldc) {

    __m256 c00 = _mm256_setzero_ps();
    __m256 c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps();
    __m256 c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps();
    __m256 c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps();
    __m256 c31 = _mm256_setzero_ps();

    for (int k = 0; k < K; k++) {

        if (k + 1 < K) {
            _mm_prefetch((const char *)&A[(k + 1) * lda], _MM_HINT_T0);
            _mm_prefetch((const char *)&B[(k + 1) * N], _MM_HINT_T0);
        }

        __m256 b0 = _mm256_loadu_ps(&B[k * N]);
        __m256 b1 = _mm256_loadu_ps(&B[k * N + 8]);

        __m256 a;

        a = _mm256_broadcast_ss(&A[k * lda + 0]);
        c00 = _mm256_fmadd_ps(a, b0, c00);
        c01 = _mm256_fmadd_ps(a, b1, c01);

        a = _mm256_broadcast_ss(&A[k * lda + 1]);
        c10 = _mm256_fmadd_ps(a, b0, c10);
        c11 = _mm256_fmadd_ps(a, b1, c11);

        a = _mm256_broadcast_ss(&A[k * lda + 2]);
        c20 = _mm256_fmadd_ps(a, b0, c20);
        c21 = _mm256_fmadd_ps(a, b1, c21);

        a = _mm256_broadcast_ss(&A[k * lda + 3]);
        c30 = _mm256_fmadd_ps(a, b0, c30);
        c31 = _mm256_fmadd_ps(a, b1, c31);
    }

    _mm256_storeu_ps(&C[0 * ldc], _mm256_add_ps(_mm256_loadu_ps(&C[0 * ldc]), c00));
    _mm256_storeu_ps(&C[0 * ldc + 8], _mm256_add_ps(_mm256_loadu_ps(&C[0 * ldc + 8]), c01));
    _mm256_storeu_ps(&C[1 * ldc], _mm256_add_ps(_mm256_loadu_ps(&C[1 * ldc]), c10));
    _mm256_storeu_ps(&C[1 * ldc + 8], _mm256_add_ps(_mm256_loadu_ps(&C[1 * ldc + 8]), c11));
    _mm256_storeu_ps(&C[2 * ldc], _mm256_add_ps(_mm256_loadu_ps(&C[2 * ldc]), c20));
    _mm256_storeu_ps(&C[2 * ldc + 8], _mm256_add_ps(_mm256_loadu_ps(&C[2 * ldc + 8]), c21));
    _mm256_storeu_ps(&C[3 * ldc], _mm256_add_ps(_mm256_loadu_ps(&C[3 * ldc]), c30));
    _mm256_storeu_ps(&C[3 * ldc + 8], _mm256_add_ps(_mm256_loadu_ps(&C[3 * ldc + 8]), c31));
}

void matmul_blocked(const float *A, const float *B, float *C,
                    int M, int N, int K) {
    memset(C, 0, (size_t)M * N * sizeof(float));

    void *A_raw = malloc((size_t)MC * KC * sizeof(float) + 64);
    void *B_raw = malloc((size_t)KC * NC * sizeof(float) + 64);
    float *A_packed = (void *)(((uintptr_t)A_raw + 63) & ~63);
    float *B_packed = (void *)(((uintptr_t)B_raw + 63) & ~63);

    for (int mc = 0; mc < M; mc += MC) {
        int m_end = mc + MC < M ? mc + MC : M;

        for (int nc = 0; nc < N; nc += NC) {
            int n_end = nc + NC < N ? nc + NC : N;

            for (int kc = 0; kc < K; kc += KC) {
                int k_end = kc + KC < K ? kc + KC : K;

                for (int k = kc; k < k_end; k++) {
                    memcpy(B_packed + (size_t)(k - kc) * (n_end - nc),
                           &B[(size_t)k * N + nc],
                           (size_t)(n_end - nc) * sizeof(float));
                }

                for (int m = mc; m < m_end; m++) {
                    memcpy(A_packed + (size_t)(m - mc) * (k_end - kc),
                           &A[(size_t)m * K + kc],
                           (size_t)(k_end - kc) * sizeof(float));
                }

                for (int m = 0; m < m_end - mc; m += 4) {
                    for (int n = 0; n < n_end - nc; n += 12) {
                        int m_end2 = m + 4 <= m_end - mc ? 4 : m_end - mc - m;
                        int n_end2 = n + 12 <= n_end - nc ? 12 : n_end - nc - n;

                        if (m_end2 == 4 && n_end2 == 12) {
                            micro_kernel_4x12(
                                A_packed + (size_t)m * (k_end - kc),
                                B_packed + (size_t)n,
                                C + (size_t)(mc + m) * N + nc + n,
                                k_end - kc, 12,
                                k_end - kc, N
                            );
                        } else {

                            for (int i = 0; i < m_end2; i++) {
                                for (int j = 0; j < n_end2; j++) {
                                    float sum = 0.0f;
                                    for (int k = 0; k < k_end - kc; k++) {
                                        sum += A_packed[(m + i) * (k_end - kc) + k] *
                                               B_packed[k * (n_end - nc) + n + j];
                                    }
                                    C[(mc + m + i) * N + nc + n + j] += sum;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    free(A_raw);
    free(B_raw);
}

void matvec_cache_optimized(const float *W, const float *x, float *out,
                             int n, int d) {
    memset(out, 0, (size_t)d * sizeof(float));

    for (int i = 0; i < d; i++) {
        const float *wi = &W[(size_t)i * n];
        float sum = 0.0f;
        int j = 0;

        __m256 acc = _mm256_setzero_ps();
        for (; j + 7 < n; j += 8) {
            __m256 w = _mm256_loadu_ps(wi + j);
            __m256 xv = _mm256_loadu_ps(x + j);
            acc = _mm256_fmadd_ps(w, xv, acc);
        }

        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        lo = _mm_add_ps(lo, hi);
        __m128 shuf = _mm_movehdup_ps(lo);
        __m128 sums = _mm_add_ps(lo, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        sums = _mm_add_ss(sums, shuf);
        sum = _mm_cvtss_f32(sums);

        for (; j < n; j++) {
            sum += wi[j] * x[j];
        }

        out[i] = sum;
    }
}

static size_t matvec_row_bytes(int dt, int n) {
    if (dt == 1) return prism_q8_row_bytes(n);
    if (dt == 2) return n % 32 ? 0 : (size_t)(n / 32) * 18;
    return (size_t)n * 4;
}

static void matvec_dispatch(const prism_kernels *k, int dt, float *out,
                            const float *w, const float *x, int n, int d) {
    if (dt == 1) k->dotv_q8_0(out, w, x, n, d);
    else if (dt == 2) k->dotv_q4_0(out, w, x, n, d);
    else k->dotv_f32(out, w, x, n, d);
}

static int matvec_pick_block(int d, int want, size_t row_bytes) {
    int rb = want > 0 ? want : 64;
#ifdef _OPENMP
    int threads = omp_get_max_threads();
#else
    int threads = 1;
#endif
    if (threads < 1) threads = 1;
    while (rb > 16 && d / rb < threads * 2) rb /= 2;
    while (rb > 16 && (size_t)rb * row_bytes > 256u * 1024u) rb /= 2;
    if (rb > d) rb = d;
    return rb > 0 ? rb : 1;
}

int matvec_batch_blocked(const prism_kernels *k, int dt, const void *W,
                         const float *X, float *out,
                         int n, int d, int n_tok, int row_block) {
    if (!k || n <= 0 || d <= 0 || n_tok < 1 || !W || !X || !out) return -1;
    size_t row_bytes = matvec_row_bytes(dt, n);
    if (row_bytes == 0) return -1;

    if (n_tok == 1) {
        matvec_dispatch(k, dt, out, (const float *)W, X, n, d);
        return 0;
    }

    const int rb = matvec_pick_block(d, row_block, row_bytes);
    const int nblk = (d + rb - 1) / rb;

#pragma omp parallel for schedule(static) if (nblk > 1)
    for (int b = 0; b < nblk; b++) {
        int i0 = b * rb;
        int rows = d - i0 < rb ? d - i0 : rb;
        const float *Wb = (const float *)((const char *)W + (size_t)i0 * row_bytes);
        for (int t = 0; t < n_tok; t++)
            matvec_dispatch(k, dt, out + (size_t)t * d + i0, Wb,
                            X + (size_t)t * n, n, rows);
    }
    return 0;
}

void attention_cache_blocked(const float *Q, const float *K, const float *V,
                              float *out, int seq_len, int head_size,
                              int n_heads, int n_kv) {
    float scale = 1.0f / sqrtf((float)head_size);
    int kv_mul = n_heads / n_kv;

    const int Q_BLOCK = 32;
    const int KV_BLOCK = 64;

    for (int q_start = 0; q_start < seq_len; q_start += Q_BLOCK) {
        int q_end = q_start + Q_BLOCK < seq_len ? q_start + Q_BLOCK : seq_len;

        for (int kv_start = 0; kv_start < seq_len; kv_start += KV_BLOCK) {
            int kv_end = kv_start + KV_BLOCK < seq_len ? kv_start + KV_BLOCK : seq_len;

            for (int hh = 0; hh < n_heads; hh++) {
                int kv_head = hh / kv_mul;
                float *scores = alloca((size_t)(q_end - q_start) * (kv_end - kv_start) * sizeof(float));

                for (int qi = q_start; qi < q_end; qi++) {
                    const float *q_vec = &Q[qi * n_heads * head_size + hh * head_size];
                    for (int kvi = kv_start; kvi < kv_end; kvi++) {
                        const float *k_vec = &K[kvi * n_kv * head_size + kv_head * head_size];
                        float dot = 0.0f;

                        int i = 0;
                        __m256 acc = _mm256_setzero_ps();
                        for (; i + 7 < head_size; i += 8) {
                            __m256 a = _mm256_loadu_ps(q_vec + i);
                            __m256 b = _mm256_loadu_ps(k_vec + i);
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
                            dot += q_vec[i] * k_vec[i];
                        }

                        scores[(qi - q_start) * (kv_end - kv_start) + (kvi - kv_start)] = dot * scale;
                    }
                }

                for (int qi = q_start; qi < q_end; qi++) {
                    float *row = &scores[(qi - q_start) * (kv_end - kv_start)];
                    float max_val = -1e30f;
                    for (int kvi = 0; kvi < kv_end - kv_start; kvi++) {
                        if (row[kvi] > max_val) max_val = row[kvi];
                    }
                    float sum = 0.0f;
                    for (int kvi = 0; kvi < kv_end - kv_start; kvi++) {
                        row[kvi] = expf(row[kvi] - max_val);
                        sum += row[kvi];
                    }
                    float inv_sum = 1.0f / sum;
                    for (int kvi = 0; kvi < kv_end - kv_start; kvi++) {
                        row[kvi] *= inv_sum;
                    }
                }

                for (int qi = q_start; qi < q_end; qi++) {
                    float *row = &scores[(qi - q_start) * (kv_end - kv_start)];
                    float *out_vec = &out[qi * n_heads * head_size + hh * head_size];

                    for (int kvi = kv_start; kvi < kv_end; kvi++) {
                        float weight = row[kvi - kv_start];
                        const float *v_vec = &V[kvi * n_kv * head_size + kv_head * head_size];

                        int i = 0;
                        __m256 w_vec = _mm256_set1_ps(weight);
                        for (; i + 7 < head_size; i += 8) {
                            __m256 v = _mm256_loadu_ps(v_vec + i);
                            __m256 o = _mm256_loadu_ps(out_vec + i);
                            o = _mm256_fmadd_ps(w_vec, v, o);
                            _mm256_storeu_ps(out_vec + i, o);
                        }
                        for (; i < head_size; i++) {
                            out_vec[i] += weight * v_vec[i];
                        }
                    }
                }
            }
        }
    }
}
