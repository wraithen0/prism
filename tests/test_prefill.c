#include "prism/prism.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int  matvec_batch_blocked(const prism_kernels *k, int dt, const void *W,
                          const float *X, float *out,
                          int n, int d, int n_tok, int row_block);
void matmul_blocked(const float *A, const float *B, float *C, int M, int N, int K);
void attention_scores_batched(const prism_kernels *k, const float *Q, const float *K,
                              float *scores, int scores_stride, int kv_dim,
                              const int *upto, int n_q, int head_size,
                              int n_heads, int n_kv);

static uint32_t rs = 12345;
static float frand(void) {
    rs = rs * 1664525u + 1013904223u;
    return (float)(rs >> 9) / 4194304.0f - 1.0f;
}

static void wblock(FILE *f, size_t n, float scale, int ones) {
    for (size_t i = 0; i < n; i++) {
        float v = ones ? 1.0f : frand() * scale;
        fwrite(&v, 4, 1, f);
    }
}

#define M_DIM 64
#define M_HIDDEN 128
#define M_LAYERS 2
#define M_HEADS 8
#define M_KV 4
#define M_VOCAB 256
#define M_SEQ 64

static int write_tiny_model(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    const int32_t magic = 0x616b3432, version = 1, shared = 1;
    const int32_t hyper[7] = { M_DIM, M_HIDDEN, M_LAYERS, M_HEADS, M_KV, M_VOCAB, M_SEQ };
    fwrite(&magic, 4, 1, f);
    fwrite(&version, 4, 1, f);
    fwrite(hyper, 4, 7, f);
    fwrite(&shared, 4, 1, f);
    int head = M_DIM / M_HEADS;
    wblock(f, (size_t)M_VOCAB * M_DIM, 0.1f, 0);
    wblock(f, (size_t)M_LAYERS * M_DIM, 0, 1);
    wblock(f, (size_t)M_LAYERS * M_DIM * M_DIM, 0.05f, 0);
    wblock(f, (size_t)M_LAYERS * M_DIM * M_KV * head, 0.05f, 0);
    wblock(f, (size_t)M_LAYERS * M_DIM * M_KV * head, 0.05f, 0);
    wblock(f, (size_t)M_LAYERS * M_DIM * M_DIM, 0.05f, 0);
    wblock(f, (size_t)M_LAYERS * M_DIM, 0, 1);
    wblock(f, (size_t)M_LAYERS * M_HIDDEN * M_DIM, 0.05f, 0);
    wblock(f, (size_t)M_LAYERS * M_DIM * M_HIDDEN, 0.05f, 0);
    wblock(f, (size_t)M_LAYERS * M_HIDDEN * M_DIM, 0.05f, 0);
    wblock(f, (size_t)M_DIM, 0, 1);
    wblock(f, (size_t)M_SEQ * head, 0, 0);
    fclose(f);
    return 0;
}

static void fake_dotv_f32(float *out, const float *w, const float *x, int n, int d) {
    for (int j = 0; j < d; j++) {
        const float *row = w + (size_t)j * n;
        float s = 0.f;
        for (int i = 0; i < n; i++) s += row[i] * x[i];
        out[j] = s;
    }
}
static float fake_dot_f32(const float *a, const float *b, int n) {
    float s = 0.f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}
static prism_kernels FAKE = {
    .abi = PRISM_ABI, .threads = 1,
    .dotv_f32 = fake_dotv_f32, .dot_f32 = fake_dot_f32,
};

static int diff_bits(const float *a, const float *b, int n, float *max_abs) {
    float mx = 0.f;
    int diff = 0;
    for (int i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
        if (memcmp(&a[i], &b[i], 4) != 0) diff++;
    }
    if (max_abs) *max_abs = mx;
    return diff;
}

static void test_core_helpers(void) {
    enum { N = 96, D = 64, NT = 5 };
    static float W[D][N], X[NT][N], ref[NT][D], got[NT][D];
    for (int i = 0; i < D; i++)
        for (int j = 0; j < N; j++) W[i][j] = frand() * 0.2f;
    for (int t = 0; t < NT; t++)
        for (int j = 0; j < N; j++) X[t][j] = frand();

    for (int t = 0; t < NT; t++) fake_dotv_f32(ref[t], &W[0][0], X[t], N, D);

    float mx = 0.f;
    assert(matvec_batch_blocked(&FAKE, 0, W, &X[0][0], &got[0][0], N, D, NT, 0) == 0);
    assert(diff_bits(&ref[0][0], &got[0][0], NT * D, &mx) == 0 && mx == 0.f);
    for (int rb = 1; rb <= D + 7; rb++) {
        assert(matvec_batch_blocked(&FAKE, 0, W, &X[0][0], &got[0][0], N, D, NT, rb) == 0);
        assert(diff_bits(&ref[0][0], &got[0][0], NT * D, &mx) == 0);
    }
    assert(matvec_batch_blocked(&FAKE, 0, W, X[2], &got[0][0], N, D, 1, 0) == 0);
    assert(memcmp(got, ref[2], sizeof(float) * D) == 0);
    assert(matvec_batch_blocked(&FAKE, 1, W, &X[0][0], &got[0][0], N - 1, D, NT, 0) == -1);
    assert(matvec_batch_blocked(NULL, 0, W, &X[0][0], &got[0][0], N, D, NT, 0) == -1);
    printf("matvec_batch_blocked: bit-exact vs %d per-token dotvs, %d tile sizes\n", NT, D + 7);

    enum { NW = 300 };
    static float Wd[D][NW], Xd[NT][NW], refw[NT][D], Xt2[NW][NT], C[D][NT];
    for (int i = 0; i < D; i++)
        for (int j = 0; j < NW; j++) Wd[i][j] = frand() * 0.2f;
    for (int t = 0; t < NT; t++)
        for (int j = 0; j < NW; j++) Xd[t][j] = frand();
    for (int t = 0; t < NT; t++) fake_dotv_f32(refw[t], &Wd[0][0], Xd[t], NW, D);
    for (int t = 0; t < NT; t++)
        for (int i = 0; i < NW; i++) Xt2[i][t] = Xd[t][i];
    matmul_blocked(&Wd[0][0], &Xt2[0][0], &C[0][0], D, NT, NW);
    float gemm_max = 0.f;
    int gemm_diff = 0;
    for (int t = 0; t < NT; t++)
        for (int i = 0; i < D; i++) {
            float d = fabsf(C[i][t] - refw[t][i]);
            if (d > gemm_max) gemm_max = d;
            if (d != 0.f) gemm_diff++;
        }
    printf("matmul_blocked at K=%d (>KC 256): max abs err %.3g, %d/%d elements differ "
           "from the per-token order\n", NW, gemm_max, gemm_diff, D * NT);
    assert(gemm_max < 1e-3f && "blocked GEMM must at least be numerically close");

    static float gotw[NT][D];
    assert(matvec_batch_blocked(&FAKE, 0, Wd, &Xd[0][0], &gotw[0][0], NW, D, NT, 0) == 0);
    assert(diff_bits(&refw[0][0], &gotw[0][0], NT * D, &mx) == 0);
    printf("matvec_batch_blocked at K=%d: bit-exact (why the hot path uses this one)\n", NW);

    enum { HH = 4, HS = 16, NP = 12, KVD = HH * HS, STRIDE = 16, KVM = 2 };
    static float Q[3][HH * HS], Kc[NP][KVD], naive[3][HH][STRIDE], batched[3][HH][STRIDE];
    int upto[3] = { 5, 9, 12 };
    for (int q = 0; q < 3; q++)
        for (int i = 0; i < HH * HS; i++) Q[q][i] = frand();
    for (int p = 0; p < NP; p++)
        for (int i = 0; i < KVD; i++) Kc[p][i] = frand();
    for (int q = 0; q < 3; q++)
        for (int hh = 0; hh < HH; hh++)
            for (int t = 0; t < upto[q]; t++)
                naive[q][hh][t] =
                    fake_dot_f32(Q[q] + hh * HS, Kc[t] + (hh / KVM) * HS, HS) /
                    sqrtf((float)HS);
    attention_scores_batched(&FAKE, &Q[0][0], &Kc[0][0], &batched[0][0][0], STRIDE,
                             KVD, upto, 3, HS, HH, HH / KVM);
    assert(diff_bits(&naive[0][0][0], &batched[0][0][0], 3 * HH * STRIDE, &mx) == 0);
    printf("attention_scores_batched: bit-exact vs per-query dot_f32, causal bounds honored\n");
}

static int g_narg;
static char *g_args[20];

static void args_reset(const char *plugins) {
    g_narg = 0;
    g_args[g_narg++] = (char *)"test_prefill";
    g_args[g_narg++] = (char *)"--boot.plugins";
    g_args[g_narg++] = (char *)plugins;
    g_args[g_narg++] = (char *)"--tokenizer.active"; g_args[g_narg++] = (char *)"tok.byte";
    g_args[g_narg++] = (char *)"--sampler.temperature"; g_args[g_narg++] = (char *)"0";
    g_args[g_narg++] = (char *)"--log.level"; g_args[g_narg++] = (char *)"error";
}
static void args_kv(const char *k, const char *v) {
    assert(g_narg + 2 < (int)(sizeof g_args / sizeof g_args[0]));
    g_args[g_narg++] = (char *)k;
    g_args[g_narg++] = (char *)v;
}
static prism_runtime *args_boot(void) {
    g_args[g_narg] = NULL;
    prism_runtime *rt = prism_boot(g_narg, g_args);
    assert(rt && "boot failed (build plugins first: make plugins)");
    return rt;
}

static void test_model_batch_parity(const char *model, const char *label) {
    enum { NT = 4, DECODE = 3 };
    args_reset("kernel.ref,model.llama2c");
    args_kv("--model.path", model);
    prism_runtime *rt = args_boot();
    prism_host *h = prism_runtime_host(rt);

    prism_service *v1 = h->require(h, "model.llama2c");
    assert(v1 && v1->iface);
    const prism_model_iface *mi = v1->iface;
    const prism_model_meta *meta = mi->meta(v1->state);
    assert(meta->vocab_size == M_VOCAB && meta->n_layers == M_LAYERS);

    prism_service *v2 = h->require(h, "model.llama2c.v2");
    assert(v2 && v2->iface && "v2 capability service must exist");
    const prism_model_iface_v2 *m2 = v2->iface;
    assert(m2->forward_batch && "v2 must carry forward_batch");
    assert(v2->state == v1->state && "the v2 alias shares the model state pointer");

    int toks[NT] = { 'O', 'n', 'c', 'e' };
    int pos[NT] = { 0, 1, 2, 3 };
    int bad_gap[NT] = { 0, 1, 3, 4 };
    int seq0[NT] = { 0, 0, 0, 0 };
    static float want[M_VOCAB], got[M_VOCAB], cont[M_VOCAB], cont2[M_VOCAB];

    mi->reset(v1->state);
    const float *lg = NULL;
    for (int i = 0; i < NT; i++) assert((lg = mi->forward(v1->state, toks[i], i)));
    memcpy(want, lg, sizeof want);
    for (int i = 0; i < DECODE; i++) assert((lg = mi->forward(v1->state, 100 + i, NT + i)));
    memcpy(cont, lg, sizeof cont);

    mi->reset(v1->state);
    assert(m2->forward_batch(v2->state, toks, pos, NULL, NT, got) == 0);
    float mx = 0.f;
    int diff = diff_bits(want, got, M_VOCAB, &mx);
    printf("%s forward_batch(4) vs 4 per-token forwards: %d/%d logits differ (max abs %.3g)\n",
           label, diff, M_VOCAB, mx);
    assert(diff == 0 && "batched prefill must be bit-identical to per-token prefill");
    assert(mx < 1e-4f);
    for (int i = 0; i < DECODE; i++) assert((lg = mi->forward(v1->state, 100 + i, NT + i)));
    memcpy(cont2, lg, sizeof cont2);
    assert(memcmp(cont, cont2, sizeof cont) == 0 &&
           "KV left by batched prefill must equal per-token KV");

    mi->reset(v1->state);
    static float one[M_VOCAB];
    assert(m2->forward_batch(v2->state, toks, pos, NULL, 1, one) == 0);
    mi->reset(v1->state);
    assert((lg = mi->forward(v1->state, toks[0], 0)));
    assert(memcmp(one, lg, sizeof one) == 0);

    assert(m2->forward_batch(v2->state, toks, bad_gap, NULL, NT, got) == -1);
    assert(m2->forward_batch(v2->state, toks, pos, seq0, NT, got) == -1);
    assert(m2->forward_batch(v2->state, toks, pos, NULL, NT, NULL) == -1);
    assert(m2->forward_batch(v2->state, toks, pos, NULL, 0, got) == -1);
    int oob[2] = { M_SEQ - 1, M_SEQ };
    assert(m2->forward_batch(v2->state, toks, oob, NULL, 2, got) == -1);
    mi->reset(v1->state);
    assert(m2->forward_batch(v2->state, toks, pos, NULL, NT, got) == 0);
    assert(memcmp(got, want, sizeof want) == 0 && "declined batch left no trace");

    prism_shutdown(rt);
}

enum { STREAM_MAX = 32, STREAM_TOKENS = 8 };
static int g_cap[STREAM_MAX];
static int g_cap_n;
static void on_token(void *ud, const prism_event *ev) {
    (void)ud;
    if (g_cap_n < STREAM_MAX) g_cap[g_cap_n++] = ((const prism_token_evt *)ev->data)->token;
}

static void run_stream(const char *model, const char *pb, const char *v2svcs,
                       const char *prompt, int *out) {
    g_cap_n = 0;
    args_reset("kernel.ref,model.llama2c,tok.byte,sampler.basic,loop.generate");
    args_kv("--model.path", model);
    args_kv("--generate.prefill_batch", pb);
    if (v2svcs) args_kv("--model.v2_services", v2svcs);
    prism_runtime *rt = args_boot();
    prism_host *h = prism_runtime_host(rt);
    assert(h->on(h, "token", on_token, NULL) == 0);
    prism_service *ls = h->require(h, "loop.generate");
    assert(ls && ls->iface);
    const prism_loop_iface *lp = ls->iface;
    int n = lp->generate(ls->state, prompt, STREAM_TOKENS);
    assert(n == STREAM_TOKENS && g_cap_n == STREAM_TOKENS);
    memcpy(out, g_cap, sizeof(int) * STREAM_TOKENS);
    prism_shutdown(rt);
}

int main(void) {
    setbuf(stdout, NULL);
    const char *path = "/tmp/prism-prefill.bin";
    const char *q8path = "/tmp/prism-prefill.q8.prism";
    assert(write_tiny_model(path) == 0);

    test_core_helpers();
    test_model_batch_parity(path, "f32 ");

    assert(prism_pack_quantize_q8(NULL, path, q8path) == 0);
    test_model_batch_parity(q8path, "q8_0");

    const char *prompt = "batched prefill must stream exactly as per token does";
    int s_batch[STREAM_TOKENS], s_single[STREAM_TOKENS], s_nov2[STREAM_TOKENS],
        s_ragged[STREAM_TOKENS];
    run_stream(path, "8", NULL, prompt, s_batch);
    run_stream(path, "1", NULL, prompt, s_single);
    run_stream(path, "8", "", prompt, s_nov2);
    run_stream(path, "3", NULL, prompt, s_ragged);
    assert(memcmp(s_batch, s_single, sizeof s_batch) == 0);
    assert(memcmp(s_batch, s_nov2, sizeof s_batch) == 0);
    assert(memcmp(s_batch, s_ragged, sizeof s_batch) == 0);
    printf("loop.generate stream identical for prefill_batch 8 / 1 / 3 and with the v2"
           " gate closed (ids %d %d %d ...)\n", s_batch[0], s_batch[1], s_batch[2]);

    printf("test_prefill OK\n");
    return 0;
}
