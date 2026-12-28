#include "prism/prism.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { DIM = 16, HIDDEN = 32, VOCAB = 32, HEAD = 8 };
static const struct { const char *name; int rows, cols; } tensors[] = {
    {"model.embed_tokens", VOCAB, DIM}, {"model.layers.0.input_layernorm", 1, DIM},
    {"model.layers.0.self_attn.q_proj", DIM, DIM}, {"model.layers.0.self_attn.k_proj", HEAD, DIM},
    {"model.layers.0.self_attn.v_proj", HEAD, DIM}, {"model.layers.0.self_attn.o_proj", DIM, DIM},
    {"model.layers.0.post_attention_layernorm", 1, DIM}, {"model.layers.0.mlp.gate_proj", HIDDEN, DIM},
    {"model.layers.0.mlp.down_proj", DIM, HIDDEN}, {"model.layers.0.mlp.up_proj", HIDDEN, DIM},
    {"model.norm", 1, DIM}, {"lm_head", VOCAB, DIM}
};

enum { VALID, WITH_FREQ, OVERLAP, BAD_SHAPE, BAD_TYPE, EXTRA_DATA, MISSING_HEAD, SCALED };

static void fixture(const char *cfg, const char *path, const char *bin, int tied, int dtype, int fault) {
    FILE *f = fopen(cfg, "w");
    assert(f);
    fprintf(f, "{\"model_type\":\"llama\",\"hidden_size\":16,\"intermediate_size\":32,"
               "\"num_hidden_layers\":1,\"num_attention_heads\":2,\"num_key_value_heads\":1,"
               "\"vocab_size\":32,\"max_position_embeddings\":16,\"rms_norm_eps\":1e-5,"
               "\"tie_word_embeddings\":%s,\"rope_scaling\":%s}", tied ? "true" : "false",
               fault == SCALED ? "{\"type\":\"linear\",\"factor\":2}" : "null");
    fclose(f);
    FILE *legacy = fopen(bin, "wb");
    f = fopen(path, "wb");
    assert(f && legacy);
    int32_t dims[] = {DIM, HIDDEN, 1, 2, 1, VOCAB, 16};
    fwrite(dims, sizeof dims, 1, legacy);
    uint64_t len = 0;
    fwrite(&len, 8, 1, f);
    fputs("{\"__metadata__\":{\"format\":\"pt\"}", f);
    int count = 12 - (tied || fault == MISSING_HEAD), off = 0;
    const char *types[] = {"F32", "F16", "BF16"};
    for (int i = 0; i < count; i++) {
        int rows = tensors[i].rows, cols = tensors[i].cols;
        int bytes = rows * cols * (dtype ? 2 : 4);
        fprintf(f, ",\"%s.weight\":{\"dtype\":\"%s\",\"shape\":[", tensors[i].name,
                i == 2 && fault == BAD_TYPE ? "I32" : types[dtype]);
        if (rows > 1) fprintf(f, "%d,", rows);
        int start = i == 1 && fault == OVERLAP ? 0 : off;
        fprintf(f, "%d],\"data_offsets\":[%d,%d]}", cols + (i == 2 && fault == BAD_SHAPE), start, start + bytes);
        off += bytes;
    }
    fputc('}', f);
    while (ftell(f) % 8) fputc(' ', f);
    len = ftell(f) - 8;
    uint32_t seed = 123;
    for (int i = 0; i < count; i++) {
        int rows = tensors[i].rows, cols = tensors[i].cols;
        float data[HIDDEN * DIM];
        for (int j = 0; j < rows * cols; j++) {
            seed = seed * 1664525u + 1013904223u;
            data[j] = rows == 1 ? 1.f : ((int)(seed >> 27) - 16) / 64.f;
        }
        if (i == 11 && fault == WITH_FREQ) {
            float freq[16 * HEAD] = {0};
            fwrite(freq, sizeof freq, 1, legacy);
        }
        fwrite(data, sizeof(float), rows * cols, legacy);
        for (int r = 0; r < rows; r++) {
            int row = r;
            if (i == 2 || i == 3) row = r / HEAD * HEAD + (r % (HEAD / 2)) * 2 + r % HEAD / (HEAD / 2);
            for (int c = 0; c < cols; c++) {
                float x = data[row * cols + c];
                uint32_t bits;
                memcpy(&bits, &x, 4);
                uint16_t h = dtype == 1 ? prism_f32_to_f16(x) : (uint16_t)(bits >> 16);
                if (dtype) fwrite(&h, 2, 1, f);
                else fwrite(&x, 4, 1, f);
            }
        }
    }
    if (fault == EXTRA_DATA) fputc(0, f);
    rewind(f);
    fwrite(&len, 8, 1, f);
    fclose(f);
    fclose(legacy);
}

static int replay(char *path, int tied, float *out) {
    char *args[] = {"test", "--boot.plugins", "kernel.ref,model.llama2c", "--model.path", path};
    prism_runtime *rt = prism_boot(5, args);
    if (!rt) return -1;
    prism_host *h = prism_runtime_host(rt);
    prism_service *svc = h->require(h, "model.llama2c");
    const prism_model_iface *m = svc->iface;
    assert(m->meta(svc->state)->shared_classifier == tied);
    for (int pos = 0; pos < 8; pos++) {
        const float *y = m->forward(svc->state, 3 * pos + 1, pos);
        assert(y);
        memcpy(out + pos * VOCAB, y, VOCAB * sizeof(float));
    }
    prism_shutdown(rt);
    return 0;
}

int main(void) {
    char dir[] = "/tmp/prism-st-XXXXXX", cfg[128], path[128], bin[128];
    assert(mkdtemp(dir));
    snprintf(cfg, sizeof cfg, "%s/config.json", dir);
    snprintf(path, sizeof path, "%s/model.safetensors", dir);
    snprintf(bin, sizeof bin, "%s/model.bin", dir);
    float ref[8 * VOCAB], actual[8 * VOCAB];
    for (int tied = 0; tied <= 1; tied++) {
        for (int dtype = 0; dtype < 3; dtype++) {
            fixture(cfg, path, bin, tied, dtype, VALID);
            assert(!replay(bin, tied, ref));
            assert(!replay(path, tied, actual));
            assert(!memcmp(ref, actual, sizeof ref));
            if (!tied) {
                char packed[128];
                snprintf(packed, sizeof packed, "%s/packed", dir);
                assert(!prism_pack_quantize_q8(NULL, bin, packed));
                assert(!replay(packed, 0, ref));
                fixture(cfg, path, bin, 0, dtype, WITH_FREQ);
                float with_freq[8 * VOCAB];
                assert(!replay(bin, 0, with_freq));
                assert(!memcmp(with_freq, actual, sizeof actual));
                assert(!prism_pack_quantize_q8(NULL, bin, packed));
                assert(!replay(packed, 0, with_freq));
                assert(!memcmp(with_freq, ref, sizeof ref));
                unlink(packed);
            }
        }
    }
    for (int fault = OVERLAP; fault <= SCALED; fault++) {
        fixture(cfg, path, bin, 0, 0, fault);
        assert(replay(path, 0, actual) == -1);
    }
    fixture(cfg, path, bin, 0, 0, VALID);
    unlink(cfg);
    assert(replay(path, 0, actual) == -1);
    unlink(path); unlink(bin); rmdir(dir);
    puts("test_safetensors OK (GQA, tied/untied, F32/F16/BF16, invalid headers and config)");
    return 0;
}
