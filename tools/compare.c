/* Optional llama.cpp comparison. Both engines replay the same token IDs, one at a time. */
#include "prism/prism.h"
#include <llama.h>

#include <math.h>
#include <stdlib.h>
#include <time.h>

enum { STEPS = 32, REPS = 4 };

static double seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int top_token(const float *logits, int vocab) {
    int best = 0;
    for (int i = 0; i < vocab; ++i) {
        if (!isfinite(logits[i])) return -1;
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

static const float *llama_step(struct llama_context *ctx, struct llama_batch_ext *batch,
                               llama_token id, llama_pos pos) {
    llama_batch_ext_clear(batch);
    int i = llama_batch_ext_add_token(batch, 0, id);
    if (i < 0 || !llama_batch_ext_set_pos(batch, i, &pos) ||
        !llama_batch_ext_set_output_logits(batch, i, true) ||
        llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) return NULL;
    return llama_get_logits_ith(ctx, -1);
}

static int compare(prism_service *model, struct llama_context *ctx,
                   struct llama_batch_ext *batch, const struct llama_vocab *vocab) {
    const prism_model_iface *mi = model->iface;
    const prism_model_meta *meta = mi->meta(model->state);
    const char prompt[] = "Once upon a time";
    llama_token ids[64 + STEPS + 1];
    int n = llama_tokenize(vocab, prompt, sizeof(prompt) - 1, ids, 64, true, false);
    if (n <= 0 || meta->vocab_size != llama_vocab_n_tokens(vocab) ||
        n + STEPS > meta->seq_len) {
        fprintf(stderr, "incompatible prompt (%d tokens), context (%d) or vocabulary (%d vs %d)\n",
                n, meta->seq_len, meta->vocab_size, llama_vocab_n_tokens(vocab));
        return 1;
    }

    /* The warmup first records llama.cpp's greedy continuation, then measures
       top-1 agreement at identical positions, not two diverging generations. */
    int matches = 0;
    double elapsed[2] = {0};
    for (int rep = 0; rep <= REPS; ++rep) {
        for (int turn = 0; turn < 2; ++turn) {
            int prism = (rep + turn) % 2;
            if (prism) mi->reset(model->state);
            else llama_memory_clear(llama_get_memory(ctx), true);
            double start = 0;
            for (int pos = 0; pos < n + STEPS; ++pos) {
                if (pos == n) start = seconds();
                const float *logits = prism ? mi->forward(model->state, ids[pos], pos)
                                            : llama_step(ctx, batch, ids[pos], pos);
                if (!logits) {
                    fprintf(stderr, "%s: decode failed at position %d (id %d)\n",
                            prism ? "Prism" : "llama.cpp", pos, ids[pos]);
                    return 1;
                }
                if (rep == 0 && pos >= n - 1) {
                    int token = top_token(logits, meta->vocab_size);
                    if (token < 0) {
                        fprintf(stderr, "%s: nonfinite logits at position %d (id %d)\n",
                                prism ? "Prism" : "llama.cpp", pos, ids[pos]);
                        return 1;
                    }
                    if (prism) matches += token == ids[pos + 1];
                    else ids[pos + 1] = token;
                }
            }
            if (rep > 0) elapsed[prism] += seconds() - start;
        }
    }
    printf("%d,%d,%d,%d,%d,%.6f,%.6f,%.2f,%.2f\n", n, REPS, STEPS, matches,
           STEPS + 1, elapsed[1], elapsed[0], REPS * STEPS / elapsed[1],
           REPS * STEPS / elapsed[0]);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s MODEL.gguf THREADS\n", argv[0]);
        return 2;
    }
    char *end;
    long threads = strtol(argv[2], &end, 10);
    if (*end || threads < 1 || threads > INT32_MAX) return 2;
    char *args[] = { argv[0], "--boot.plugins", "kernel.ref,kernel.avx2,model.llama2c",
        "--model.path", argv[1], "--kernels.active", "kernel.avx2",
        "--kernels.threads", argv[2], "--model.kv_q8", "0", "--log.level", "warn" };
    prism_runtime *rt = prism_boot(sizeof(args) / sizeof(*args), args);
    if (!rt) return 1;
    prism_host *h = prism_runtime_host(rt);
    prism_service *model = h->require(h, "model.llama2c");
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *lm = llama_model_load_from_file(argv[1], mp);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_threads = cp.n_threads_batch = (int)threads;
    cp.n_ctx = 0;
    cp.n_batch = cp.n_ubatch = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    struct llama_context *ctx = lm ? llama_init_from_model(lm, cp) : NULL;
    struct llama_batch_ext *batch = ctx ? llama_batch_ext_init(ctx) : NULL;
    int rc = model && batch ? compare(model, ctx, batch, llama_model_get_vocab(lm)) : 1;
    if (rc) fprintf(stderr, "comparison failed for %s\n", argv[1]);
    if (batch) llama_batch_ext_free(batch);
    if (ctx) llama_free(ctx);
    if (lm) llama_model_free(lm);
    llama_backend_free();
    prism_shutdown(rt);
    return rc;
}
