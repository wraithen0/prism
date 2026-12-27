#include "prism/prism.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void wstr(FILE *f, const char *s) {
    uint64_t n = strlen(s);
    fwrite(&n, 8, 1, f);
    fwrite(s, 1, n, f);
}
static void wmeta_u32(FILE *f, const char *key, uint32_t v) {
    wstr(f, key);
    uint32_t t = 4;
    fwrite(&t, 4, 1, f);
    fwrite(&v, 4, 1, f);
}
static void wmeta_bool(FILE *f, const char *key, uint8_t v) {
    wstr(f, key);
    uint32_t t = 7;
    fwrite(&t, sizeof(t), 1, f);
    fwrite(&v, sizeof(v), 1, f);
}
static void wmeta_str(FILE *f, const char *key, const char *val) {
    wstr(f, key);
    uint32_t t = 8;
    fwrite(&t, 4, 1, f);
    wstr(f, val);
}
static void wmeta_strarr(FILE *f, const char *key, char **items, int n) {
    wstr(f, key);
    uint32_t t = 9, et = 8;
    uint64_t cnt = (uint64_t)n;
    fwrite(&t, 4, 1, f);
    fwrite(&et, 4, 1, f);
    fwrite(&cnt, 8, 1, f);
    for (int i = 0; i < n; i++) wstr(f, items[i]);
}

typedef struct { char name[64]; long long ne0, ne1; const void *data; size_t bytes; } tent_t;
static tent_t g_t[32];
static int g_nt;
static void add_tensor(const char *name, long long ne0, long long ne1, const void *d, size_t b) {
    snprintf(g_t[g_nt].name, sizeof g_t[g_nt].name, "%s", name);
    g_t[g_nt].ne0 = ne0; g_t[g_nt].ne1 = ne1; g_t[g_nt].data = d; g_t[g_nt].bytes = b;
    g_nt++;
}

#define DIM 32
#define HID 64
#define NL 1
#define NH 4
#define NKV 2
#define SEQ 32

#define V 269
static char *g_tok[V];
static char *g_merges[5];

static void build_vocab(void) {
    g_tok[0] = strdup("<unk>");
    g_tok[1] = strdup("<s>");
    g_tok[2] = strdup("</s>");
    g_tok[3] = strdup("\xE2\x96\x81");
    g_tok[4] = strdup("h");
    g_tok[5] = strdup("e");
    g_tok[6] = strdup("l");
    g_tok[7] = strdup("o");
    g_tok[8] = strdup("he");
    g_tok[9] = strdup("hel");
    g_tok[10] = strdup("hell");
    g_tok[11] = strdup("hello");
    g_tok[12] = strdup("\xE2\x96\x81" "hello");
    for (int b = 0; b < 256; b++) {
        g_tok[13 + b] = malloc(8);
        snprintf(g_tok[13 + b], 8, "<0x%02X>", b);
    }

    g_merges[0] = strdup("h e");
    g_merges[1] = strdup("he l");
    g_merges[2] = strdup("hel l");
    g_merges[3] = strdup("hell o");
    g_merges[4] = strdup("\xE2\x96\x81 hello");
}

static int write_gguf(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t magic = 0x46554747u, version = 3;
    uint64_t n_tensors = (uint64_t)g_nt, n_kv = 12;
    fwrite(&magic, 4, 1, f);
    fwrite(&version, 4, 1, f);
    fwrite(&n_tensors, 8, 1, f);
    fwrite(&n_kv, 8, 1, f);
    wmeta_str(f, "general.architecture", "llama");
    wmeta_u32(f, "llama.embedding_length", DIM);
    wmeta_u32(f, "llama.feed_forward_length", HID);
    wmeta_u32(f, "llama.block_count", NL);
    wmeta_u32(f, "llama.attention.head_count", NH);
    wmeta_u32(f, "llama.attention.head_count_kv", NKV);
    wmeta_u32(f, "llama.vocab_size", V);
    wmeta_u32(f, "llama.context_length", SEQ);
    wmeta_u32(f, "llama.bos_token_id", 1);
    wmeta_u32(f, "llama.eos_token_id", 2);
    wmeta_strarr(f, "tokenizer.ggml.tokens", g_tok, V);
    wmeta_strarr(f, "tokenizer.ggml.merges", g_merges, 5);

    long long off = 0;
    for (int i = 0; i < g_nt; i++) {
        wstr(f, g_t[i].name);
        uint32_t nd = g_t[i].ne1 > 1 ? 2 : 1;
        fwrite(&nd, 4, 1, f);
        uint64_t dims[2] = { (uint64_t)g_t[i].ne0, (uint64_t)g_t[i].ne1 };
        fwrite(dims, 8, (size_t)nd, f);
        uint32_t ty = 0;
        fwrite(&ty, 4, 1, f);
        off = (off + 31) / 32 * 32;
        fwrite(&off, 8, 1, f);
        off += (long long)g_t[i].bytes;
    }

    for (int i = 0; i < g_nt; i++) {
        long pos = ftell(f);
        while (pos % 32) { fputc(0, f); pos = ftell(f); }
        fwrite(g_t[i].data, 1, g_t[i].bytes, f);
    }
    fclose(f);
    return 0;
}

static void write_gpt2(const char *path, const char *pre) {
    FILE *f = fopen(path, "wb");
    assert(f);
    uint32_t header[] = {PRISM_GGUF_MAGIC, 3};
    uint64_t counts[] = {0, 9};
    fwrite(header, sizeof(*header), 2, f);
    fwrite(counts, sizeof(*counts), 2, f);
    wmeta_str(f, "tokenizer.ggml.model", "gpt2");
    wmeta_str(f, "tokenizer.ggml.pre", pre);
    wmeta_u32(f, "tokenizer.ggml.bos_token_id", 0);
    wmeta_u32(f, "tokenizer.ggml.eos_token_id", 1);
    wmeta_bool(f, "tokenizer.ggml.add_space_prefix", 0);
    wmeta_bool(f, "tokenizer.ggml.add_bos_token", 0);

    char *tokens[] = {"<start>", "<end>", "A", "B", "1", "2", "12", "!", "\xc4\xa0",
                      "\xc4\x8a", "\xc3\x83", "\xc2\xa9", "\xc3\x83\xc2\xa9", "AB",
                      "\xc4\xa0" "A", "\xc4\xa0" "AB", "\xc4\xa0" "1",
                      "\xc4\xa0" "12", "AB!", "\xc4\x8a\xc4\x8a"};
    wmeta_strarr(f, "tokenizer.ggml.tokens", tokens, sizeof(tokens) / sizeof(*tokens));
    char *merges[] = {"A B", "\xc4\xa0" " AB", "\xc4\xa0" " A", "1 2", "\xc4\xa0" " 12",
                      "\xc4\xa0" " 1", "\xc3\x83 \xc2\xa9", "AB !", "\xc4\x8a \xc4\x8a"};
    wmeta_strarr(f, "tokenizer.ggml.merges", merges, sizeof(merges) / sizeof(*merges));

    wstr(f, "tokenizer.ggml.token_type");
    uint32_t arr[] = {9, 5};
    uint64_t count = sizeof(tokens) / sizeof(*tokens);
    fwrite(arr, sizeof(*arr), 2, f);
    fwrite(&count, sizeof(count), 1, f);
    for (uint64_t i = 0; i < count; i++) {
        uint32_t type = i < 2 ? 3 : 1;
        fwrite(&type, sizeof(type), 1, f);
    }
    fclose(f);
}

static prism_runtime *boot_tokenizer(const char *path) {
    char *argv[] = {"test_tokgguf_bpe", "--boot.plugins", "tok.gguf",
                    "--tokenizer.active", "tok.gguf", "--tokenizer.gguf_path", (char *)path, NULL};
    return prism_boot(7, argv);
}

static void check_byte_level(const char *path) {
    for (int smollm = 0; smollm < 2; smollm++) {
        write_gpt2(path, smollm ? "smollm" : "gpt2");
        prism_runtime *rt = boot_tokenizer(path);
        assert(rt);
        prism_host *h = prism_runtime_host(rt);
        prism_service *ts = h->require(h, "tok.gguf");
        const prism_tok_iface *tok = ts->iface;
        int ids[16];
        const char *prompt = "AB! AB 12\n\n<end>\xc3\xa9";
        static const int gpt2[] = {13, 7, 15, 17, 19, 1, 12};
        static const int sml[] = {13, 7, 15, 8, 4, 5, 19, 1, 12};
        const int *expected = smollm ? sml : gpt2;
        int n = smollm ? (int)(sizeof(sml) / sizeof(*sml)) : (int)(sizeof(gpt2) / sizeof(*gpt2));
        assert(tok->bos(ts->state) == -1 && tok->eos(ts->state) == 1);
        assert(tok->encode(ts->state, prompt, ids, 2) == -1);
        assert(tok->encode(ts->state, prompt, ids, 16) == n);
        assert(memcmp(ids, expected, (size_t)n * sizeof(*ids)) == 0);
        assert(tok->encode(ts->state, prompt, ids, n - 1) == -1); /* Cached overflow too. */
        assert(tok->encode(ts->state, "\xc3", ids, 16) == 1 && ids[0] == 10);
        assert(tok->encode(ts->state, "M", ids, 16) == -1);
        char decoded[64];
        int bytes = 0;
        for (int i = 0; i < n; i++) {
            int len;
            const char *piece = tok->decode(ts->state, expected[i], &len);
            assert(len >= 0 && len < (int)sizeof(decoded) - bytes);
            memcpy(decoded + bytes, piece, (size_t)len);
            bytes += len;
        }
        assert((size_t)bytes == strlen(prompt) && memcmp(decoded, prompt, (size_t)bytes) == 0);
        prism_shutdown(rt);
    }
    write_gpt2(path, "unsupported");
    assert(!boot_tokenizer(path));
}

static void check_sentencepiece_scores(const char *path) {
    FILE *f = fopen(path, "wb");
    assert(f);
    uint32_t header[] = {PRISM_GGUF_MAGIC, 3};
    uint64_t counts[] = {0, 3};
    fwrite(header, sizeof(*header), 2, f);
    fwrite(counts, sizeof(*counts), 2, f);
    wmeta_str(f, "tokenizer.ggml.model", "llama");
    char *tokens[] = {"<unk>", "<s>", "</s>", "\xe2\x96\x81", "a", "b", "c", "ab", "bc",
                      "\xe2\x96\x81\x61", "<0xCE>", "<0xB1>"};
    uint64_t count = sizeof(tokens) / sizeof(*tokens);
    wmeta_strarr(f, "tokenizer.ggml.tokens", tokens, (int)count);
    wstr(f, "tokenizer.ggml.scores");
    uint32_t score_arr[] = {9, 6};
    float scores[] = {0, 0, 0, 0, 0, 0, 0, 1, 2, 0, 0, 0};
    fwrite(score_arr, sizeof(*score_arr), 2, f);
    fwrite(&count, sizeof(count), 1, f);
    fwrite(scores, sizeof(*scores), count, f);
    fclose(f);

    prism_runtime *rt = boot_tokenizer(path);
    assert(rt);
    prism_host *h = prism_runtime_host(rt);
    prism_service *ts = h->require(h, "tok.gguf");
    const prism_tok_iface *tok = ts->iface;
    int ids[8], expected[] = {9, 8, 3, 10, 11};
    assert(tok->encode(ts->state, "abc \xce\xb1", ids, 8) == 5);
    assert(memcmp(ids, expected, sizeof(expected)) == 0);
    prism_shutdown(rt);
}

static uint32_t rs = 99;
static float frand(void) {
    rs = rs * 1664525u + 1013904223u;
    return (float)(rs >> 9) / 4194304.0f - 1.0f;
}

int main(void) {
    build_vocab();

    int kv = NKV * (DIM / NH);
    float *emb = malloc((size_t)V * DIM * 4);
    float *wq = malloc((size_t)NL * DIM * DIM * 4);
    float *wk = malloc((size_t)NL * DIM * kv * 4);
    float *wv = malloc((size_t)NL * DIM * kv * 4);
    float *wo = malloc((size_t)NL * DIM * DIM * 4);
    float *w1 = malloc((size_t)NL * HID * DIM * 4);
    float *w2 = malloc((size_t)NL * DIM * HID * 4);
    float *w3 = malloc((size_t)NL * HID * DIM * 4);
    float *norms = malloc((size_t)(2 * NL + 1) * DIM * 4);
    assert(emb && wq && wk && wv && wo && w1 && w2 && w3 && norms);
    for (int i = 0; i < V * DIM; i++) emb[i] = frand() * 0.1f;
    for (int i = 0; i < NL * DIM * DIM; i++) wq[i] = frand() * 0.05f;
    for (int i = 0; i < NL * DIM * kv; i++) { wk[i] = frand() * 0.05f; wv[i] = frand() * 0.05f; }
    for (int i = 0; i < NL * DIM * DIM; i++) wo[i] = frand() * 0.05f;
    for (int i = 0; i < NL * HID * DIM; i++) { w1[i] = frand() * 0.05f; w3[i] = frand() * 0.05f; }
    for (int i = 0; i < NL * DIM * HID; i++) w2[i] = frand() * 0.05f;
    for (int i = 0; i < (2 * NL + 1) * DIM; i++) norms[i] = 1.0f;
    add_tensor("token_embd.weight", DIM, V, emb, (size_t)V * DIM * 4);
    add_tensor("blk.0.attn_q.weight", DIM, DIM, wq, (size_t)DIM * DIM * 4);
    add_tensor("blk.0.attn_k.weight", DIM, kv, wk, (size_t)DIM * kv * 4);
    add_tensor("blk.0.attn_v.weight", DIM, kv, wv, (size_t)DIM * kv * 4);
    add_tensor("blk.0.attn_output.weight", DIM, DIM, wo, (size_t)DIM * DIM * 4);
    add_tensor("blk.0.ffn_gate.weight", DIM, HID, w1, (size_t)DIM * HID * 4);
    add_tensor("blk.0.ffn_down.weight", HID, DIM, w2, (size_t)DIM * HID * 4);
    add_tensor("blk.0.ffn_up.weight", DIM, HID, w3, (size_t)DIM * HID * 4);
    add_tensor("blk.0.attn_norm.weight", DIM, 0, norms, (size_t)DIM * 4);
    add_tensor("blk.0.ffn_norm.weight", DIM, 0, norms + DIM, (size_t)DIM * 4);
    add_tensor("output_norm.weight", DIM, 0, norms + 2 * DIM, (size_t)DIM * 4);
    add_tensor("output.weight", DIM, V, emb, (size_t)V * DIM * 4);

    char path[] = "/tmp/prism-tok-gguf.XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    assert(write_gguf(path) == 0);

    {
        prism_gguf *g0 = NULL;
        assert(prism_gguf_open(NULL, path, &g0) == 0);
        int et0;
        long long cnt0;
        const void *pl0;
        assert(prism_gguf_array(g0, "tokenizer.ggml.tokens", &et0, &cnt0, &pl0) == 0);
        assert(et0 == 8 && cnt0 == V);
        for (int i = 0; i < 14; i++) {
            int l0;
            const char *s0 = prism_gguf_str_at(pl0, i, &l0);
            (void)s0;
        }
        int l0;
        const char *e12 = prism_gguf_str_at(pl0, 12, &l0);
        assert(l0 == 8 && memcmp(e12, "\xE2\x96\x81" "hello", 8) == 0);
        const char *e0 = prism_gguf_str_at(pl0, 0, &l0);
        assert(l0 == 5 && memcmp(e0, "<unk>", 5) == 0);
        assert(prism_gguf_array(g0, "tokenizer.ggml.merges", &et0, &cnt0, &pl0) == 0);
        assert(cnt0 == 5);
        const char *m0 = prism_gguf_str_at(pl0, 0, &l0);
        assert(l0 == 3 && memcmp(m0, "h e", 3) == 0);
        prism_gguf_close(g0);
    }

    char *args[] = {
        "test_tokgguf",
        "--boot.plugins", "kernel.ref,model.llama2c,tok.gguf,sampler.basic,loop.generate",
        "--model.path", (char *)path,
        "--tokenizer.active", "tok.gguf",
        "--sampler.temperature", "0",
        "--generate.max_new", "6",
        "--log.level", "warn",
        NULL,
    };
    int nargs = 0;
    while (args[nargs]) nargs++;
    prism_runtime *rt = prism_boot(nargs, args);
    assert(rt && "boot with tok.gguf failed");
    prism_host *h = prism_runtime_host(rt);
    prism_service *ts = h->require(h, "tok.gguf");
    const prism_tok_iface *tok = ts->iface;
    assert(tok->bos(ts->state) == 1 && tok->eos(ts->state) == 2);

    int ids[32];
    int n = tok->encode(ts->state, "hello", ids, 32);
    assert(n == 1 && ids[0] == 12);

    n = tok->encode(ts->state, "hello world", ids, 32);
    assert(n == 7);
    assert(ids[0] == 12);
    assert(ids[1] == 3);
    assert(ids[2] == 13 + 0x77);
    assert(ids[3] == 7);
    assert(ids[4] == 13 + 0x72);
    assert(ids[5] == 6);
    assert(ids[6] == 13 + 0x64);

    int l;
    const char *d = tok->decode(ts->state, 12, &l);
    assert(l == 6 && strncmp(d, " hello", 6) == 0);
    d = tok->decode(ts->state, 13 + 0x41, &l);
    assert(l == 1 && d[0] == 'A');
    d = tok->decode(ts->state, 11, &l);
    assert(l == 5 && strncmp(d, "hello", 5) == 0);

    prism_service *ls = h->require(h, "loop.generate");
    int r = ((const prism_loop_iface *)ls->iface)->generate(ls->state, "hello", 6);
    assert(r == 6);

    prism_shutdown(rt);
    check_byte_level(path);
    check_sentencepiece_scores(path);
    assert(remove(path) == 0);
    for (int i = 0; i < V; i++) free(g_tok[i]);
    for (int i = 0; i < 5; i++) free(g_merges[i]);
    free(emb); free(wq); free(wk); free(wv); free(wo);
    free(w1); free(w2); free(w3); free(norms);
    printf("test_tokgguf OK (legacy BPE, GPT-2/SmolLM byte-level BPE, Llama SentencePiece scores)\n");
    return 0;
}
