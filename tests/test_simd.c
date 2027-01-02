#include "prism/prism.h"
#include "../src/plugins/model_llama2c/vnni.h"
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

static void check_vnni(void) {
    if (!vnni_supported()) return;
    /* Both planes, including a low byte of -128, at distinct block scales. */
    float x[768];
    KBlock packed[3];
    for (int j = 0; j < 256; j++) {
        x[j] = 0;
        x[j + 256] = (j & 1) ? 32512 : -32512;
        x[j + 512] = (j == 0 ? 32512 : j * 128 - 16384) / 1024.f;
    }
    assert(pack_k_input(packed, x, 768));
    for (int five = 0; five <= 1; five++) {
        uint8_t storage[1 + 3 * 176] = {0};
        uint8_t *row = storage + 1;
        double expected = 0;
        for (int b = 0; b < 3; b++) {
            uint8_t *p = row + b * (five ? 176 : 144);
            p[1] = 4; p[3] = 8;
            memset(p + 4, 255, 12); /* All scales and minima are 63. */
            for (int j = 0; j < 256; j++) {
                int q = (j * 7 + j / 32 + b) % (five ? 32 : 16);
                if (five) p[16 + j % 32] |= (q >> 4) << (j / 32);
                p[(five ? 48 : 16) + j / 64 * 32 + j % 32] |= (q & 15) << (j / 32 % 2 * 4);
                expected += x[256 * b + j] * (q - 2) * 63.0 / 16384;
            }
        }
        float actual = vnni_row(row, packed, 768, five);
        assert(fabs(expected - actual) < 1e-5 * (1 + fabs(expected)));
    }
    puts("VNNI Q4_K/Q5_K OK (zero block, signed extremes, mixed scales, unaligned rows)");
}

static void check_vnni_blocks(void) {
    if (!vnni_supported()) return;
    enum { N = 288, NT = 9, LD = 3 };
    float x[N], out[NT * LD];
    KBlock packed[NT * 2];
    for (int q4 = 0; q4 <= 1; q4++) {
        int bytes = q4 ? 18 : 34;
        uint8_t storage[1 + N / 32 * 34] = {0};
        uint8_t *row = storage + 1;
        double expected[NT] = {0};
        for (int t = 0; t < NT; t++) {
            for (int i = 0; i < N; i++) {
                int g = i / 32, j = i % 32;
                uint8_t *p = row + g * bytes;
                p[1] = (g & 1) ? 0xa4 : 0x20; /* -1/64 or +1/128 */
                int q = (j * 13 + g * 7) % (q4 ? 16 : 256);
                if (j == 1) q = q4 ? 15 : 255;
                if (q4) p[2 + j % 16] |= q << (4 * (j / 16));
                else p[2 + j] = q - 128;
                /* Exactly representable signed planes, including all-zero input. */
                x[i] = t == 0 ? 0 : (i % 256 == 0 ? 32512 : ((i * t * 127) % 65025) - 32512) / 32768.f;
                expected[t] += x[i] * (q - (q4 ? 8 : 128)) * ((g & 1) ? -1./64 : 1./128);
            }
            assert(pack_k_input(packed + t * 2, x, N));
        }
        for (int t = 0; t < NT * LD; t++) out[t] = -99;
        vnni_rows(out + 1, LD, row, packed, N, NT, q4);
        for (int t = 0; t < NT; t++) {
            float one;
            vnni_rows(&one, 1, row, packed + t * 2, N, 1, q4);
            assert(one == out[t * LD + 1]);
            assert(fabs(one - expected[t]) < 2e-5 * (1 + fabs(expected[t])));
            assert(out[t * LD] == -99 && out[t * LD + 2] == -99);
        }
    }
    puts("VNNI Q4_0/Q8_0 OK (9 tokens, odd blocks, negative scales, strided output)");
}

int main(void) {
    check("kernel.sse2", 1);
    check("kernel.avx512", __builtin_cpu_supports("avx512f"));
    check_vnni();
    check_vnni_blocks();
    return 0;
}
