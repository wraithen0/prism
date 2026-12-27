/* Compare two AVX2 plugin directories with the same input and runtime. */
#include "prism/prism.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { SAMPLES = 11 };

static uint32_t seed = 57;
static float random_float(void) {
    seed = seed * 1664525u + 1013904223u;
    return (int32_t)seed * 0x1p-31f;
}

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec * 1e-3;
}

static int order(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int measure(const prism_kernels *k[2], int n, int d) {
    size_t cells = (size_t)n * d;
    int reps = 1 + 12000000 / cells;
    float *x = malloc(n * sizeof *x), *w = malloc(cells * sizeof *w);
    float *y = malloc(2 * d * sizeof *y);
    void *q8 = malloc(k[1]->q8_0_bytes(n, d));
    int rc = 1;
    if (!x || !w || !y || !q8) goto done;
    for (int i = 0; i < n; ++i) x[i] = random_float();
    for (size_t i = 0; i < cells; ++i) w[i] = random_float();
    k[1]->quantize_q8_0(q8, w, n, d);
    for (int quant = 0; quant < 2; ++quant) {
        double times[2][SAMPLES];
        for (int sample = -1; sample < SAMPLES; ++sample) {
            for (int turn = 0; turn < 2; ++turn) {
                int i = (sample + 1 + turn) % 2;
                double start = now_us();
                if (quant) {
                    for (int r = 0; r < reps; ++r) k[i]->dotv_q8_0(y + i*d, q8, x, n, d);
                } else {
                    for (int r = 0; r < reps; ++r) k[i]->dotv_f32(y + i*d, w, x, n, d);
                }
                if (sample >= 0) times[i][sample] = (now_us() - start) / reps;
            }
        }
        double diff = 0, scale = 0;
        for (int j = 0; j < d; ++j) {
            if (!isfinite(y[j]) || !isfinite(y[d + j])) goto done;
            diff = fmax(diff, fabs(y[j] - y[d + j]));
            scale = fmax(scale, fabs(y[j]));
        }
        if (scale == 0 || diff > 1e-4 * scale) goto done;
        for (int i = 0; i < 2; ++i) qsort(times[i], SAMPLES, sizeof(double), order);
        double before = times[0][SAMPLES/2], after = times[1][SAMPLES/2];
        printf("%s,%d,%d,%d,%.2f,%.2f,%.3f,%.3g\n", quant ? "q8_0" : "f32",
               n, d, reps, before, after, before / after, diff / scale);
    }
    rc = 0;
done:
    free(q8); free(y); free(w); free(x);
    return rc;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s OLD_PLUGIN_DIR NEW_PLUGIN_DIR\n", argv[0]);
        return 2;
    }
    prism_runtime *rt[2] = {0};
    const prism_kernels *k[2];
    int rc = 1;
    for (int i = 0; i < 2; ++i) {
        char *args[] = {argv[0], "--plugins.path", argv[i + 1], "--boot.plugins", "kernel.avx2",
                        "--kernels.active", "kernel.avx2", "--kernels.threads", "1"};
        rt[i] = prism_boot(sizeof(args) / sizeof(*args), args);
        if (!rt[i]) goto done;
        prism_host *h = prism_runtime_host(rt[i]);
        prism_service *s = h->require(h, "kernel.avx2");
        if (!s) goto done;
        k[i] = s->iface;
    }
    if (k[0] == k[1]) {
        fprintf(stderr, "both paths loaded the same plugin\n");
        goto done;
    }
    const int sizes[][2] = {{288, 768}, {512, 1376}, {768, 2048}, {2048, 768}, {288, 32000}};
    puts("weights,cols,rows,reps,old_us,new_us,speedup,max_relative_scale_error");
    for (size_t i = 0; i < sizeof sizes / sizeof sizes[0]; ++i) {
        if (measure(k, sizes[i][0], sizes[i][1])) {
            fprintf(stderr, "kernel comparison failed at %dx%d\n", sizes[i][0], sizes[i][1]);
            goto done;
        }
    }
    rc = 0;
done:
    prism_shutdown(rt[1]);
    prism_shutdown(rt[0]);
    return rc;
}
