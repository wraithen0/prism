#define _GNU_SOURCE
#include "prism/prism.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef struct { const char *s; int len; int id; int used; } Slot;

typedef struct {
    prism_host *host;
    char *blob;
    const char **strs;
    int *lens;
    float *scores;
    Slot *slots;
    size_t cap;
    int vocab, bos, eos, max_token_len;
    int *sym;
    int sym_cap;
} Bpe;

static size_t fnv1a(const char *s, int len) {
    size_t h = 1469598103934665603ULL;
    for (int i = 0; i < len; i++) { h ^= (unsigned char)s[i]; h *= 1099511628211ULL; }
    return h;
}

static int bpe_lookup(Bpe *b, const char *s, int len) {
    size_t i = fnv1a(s, len) & (b->cap - 1);
    while (b->slots[i].used) {
        if (b->slots[i].len == len && memcmp(b->slots[i].s, s, (size_t)len) == 0) return b->slots[i].id;
        i = (i + 1) & (b->cap - 1);
    }
    return -1;
}

static void bpe_insert(Bpe *b, const char *s, int len, int id) {
    size_t i = fnv1a(s, len) & (b->cap - 1);
    while (b->slots[i].used) i = (i + 1) & (b->cap - 1);
    b->slots[i] = (Slot){ s, len, id, 1 };
}

static int be_encode(void *st, const char *text, int *out, int max) {
    Bpe *b = st;
    int n = (int)strlen(text);
    if (b->sym_cap < n + 2) {
        b->sym = realloc(b->sym, (size_t)(n + 2) * sizeof(int));
        b->sym_cap = n + 2;
    }
    int k = 0;

    if (n > 0) {
        int sp = bpe_lookup(b, " ", 1);
        if (sp >= 0 && k < max) out[k++] = sp;
    }

    char cp[5];
    for (int i = 0; i < n; ) {
        int cl = 1 + ((text[i] & 0xC0) == 0xC0) + ((text[i] & 0xE0) == 0xE0)
                   + ((text[i] & 0xF0) == 0xF0);
        if (i + cl > n) cl = 1;
        memcpy(cp, text + i, (size_t)cl);
        cp[cl] = 0;
        int id = bpe_lookup(b, cp, cl);
        if (id >= 0) {
            if (k < max) out[k++] = id;
        } else {
            for (int j = 0; j < cl && k < max; j++)
                out[k++] = (unsigned char)text[i + j] + 3 < b->vocab
                               ? (unsigned char)text[i + j] + 3 : 0;
        }
        i += cl;
    }

    while (k >= 2) {
        float best_score = -1e10f;
        int best_id = -1, best_idx = -1;
        char buf[512];
        for (int i = 0; i + 1 < k; i++) {
            int la = b->lens[out[i]], lb = b->lens[out[i + 1]];
            if (la + lb >= (int)sizeof buf) continue;
            memcpy(buf, b->strs[out[i]], (size_t)la);
            memcpy(buf + la, b->strs[out[i + 1]], (size_t)lb);
            int id = bpe_lookup(b, buf, la + lb);
            if (id >= 0 && b->scores[id] > best_score) {
                best_score = b->scores[id];
                best_id = id;
                best_idx = i;
            }
        }
        if (best_idx < 0) break;
        out[best_idx] = best_id;
        memmove(out + best_idx + 1, out + best_idx + 2, (size_t)(k - best_idx - 2) * sizeof(int));
        k--;
    }
    return k;
}

static const char *be_decode(void *st, int token, int *len) {
    Bpe *b = st;
    if (token < 0 || token >= b->vocab) return NULL;
    if (len) *len = b->lens[token];
    return b->strs[token];
}

static int be_bos(void *st) { return ((Bpe *)st)->bos; }
static int be_eos(void *st) { return ((Bpe *)st)->eos; }

static const prism_tok_iface IFACE = {
    .abi = PRISM_ABI, .encode = be_encode, .decode = be_decode, .bos = be_bos, .eos = be_eos,
};

static int bp_init(prism_plugin *self, prism_host *host) {
    (void)self;
    Bpe *b = calloc(1, sizeof *b);
    if (!b) return -1;
    b->host = host;
    self->state = b;
    return host->provide(host, "tok.bpe", &IFACE, b);
}

static int bp_start(prism_plugin *self) {
    Bpe *b = self->state;
    prism_host *h = b->host;
    int active = prism_is_active(h, "tokenizer.active", "tok.bpe", "tok.byte");
    const char *path = h->cfg(h, "tokenizer.path", "tokenizer.bin");
    b->vocab = (int)h->cfg_int(h, "tokenizer.vocab", 32000);
    b->bos = (int)strtol(h->cfg(h, "tokenizer.bos", "1"), NULL, 10);
    b->eos = (int)strtol(h->cfg(h, "tokenizer.eos", "2"), NULL, 10);

    FILE *f = fopen(path, "rb");
    if (!f) {
        if (!active) {
            h->log(h, PRISM_LOG_INFO, "tok.bpe: %s not found — declining (tokenizer.active=%s)",
                   path, h->cfg(h, "tokenizer.active", "tok.byte"));
            return 0;
        }
        h->log(h, PRISM_LOG_ERROR, "tok.bpe: cannot open %s (get one via llama2.c tokenizer.bin, "
                                   "see README)", path);
        return -1;
    }
    struct stat st;
    if (fstat(fileno(f), &st) != 0 || st.st_size < 8) {
        fclose(f);
        if (!active) return 0;
        h->log(h, PRISM_LOG_ERROR, "tok.bpe: %s: too small to be a tokenizer", path);
        return -1;
    }
    size_t fsize = (size_t)st.st_size;
    b->blob = malloc(fsize);
    if (!b->blob || fread(b->blob, 1, fsize, f) != fsize) {
        h->log(h, PRISM_LOG_ERROR, "tok.bpe: failed to read %s", path);
        fclose(f);
        return -1;
    }
    fclose(f);

    memcpy(&b->max_token_len, b->blob, 4);
    size_t off = 4;
    b->strs = malloc((size_t)b->vocab * sizeof *b->strs);
    b->lens = malloc((size_t)b->vocab * sizeof *b->lens);
    b->scores = malloc((size_t)b->vocab * sizeof *b->scores);
    if (!b->strs || !b->lens) return -1;
    for (int i = 0; i < b->vocab; i++) {
        if (off + 8 > fsize) {
            h->log(h, PRISM_LOG_ERROR, "tok.bpe: %s truncated at token %d", path, i);
            return -1;
        }
        float score;
        int len;
        memcpy(&score, b->blob + off, 4);
        memcpy(&len, b->blob + off + 4, 4);
        off += 8;
        if (len < 0 || off + (size_t)len > fsize) {
            h->log(h, PRISM_LOG_ERROR, "tok.bpe: %s corrupt at token %d", path, i);
            return -1;
        }
        b->scores[i] = score;
        b->strs[i] = b->blob + off;
        b->lens[i] = len;
        off += (size_t)len;
    }
    b->cap = 1024;
    while (b->cap < (size_t)b->vocab * 2) b->cap <<= 1;
    b->slots = calloc(b->cap, sizeof *b->slots);
    if (!b->slots) return -1;
    for (int i = 0; i < b->vocab; i++) bpe_insert(b, b->strs[i], b->lens[i], i);
    h->log(h, PRISM_LOG_INFO, "tok.bpe: %s: vocab=%d max_token_len=%d", path, b->vocab, b->max_token_len);
    return 0;
}

static void bp_stop(prism_plugin *self) {
    Bpe *b = self->state;
    if (!b) return;
    free(b->blob); free(b->strs); free(b->lens); free(b->slots); free(b->scores); free(b->sym);
    free(b);
}

const prism_plugin *prism_plugin__tok_bpe(void) {
    static prism_plugin p = {
        .abi = PRISM_ABI, .name = "tok.bpe", .version = "0.1.0",
        .layer = PRISM_LAYER_TOKENIZER, .priority = 101,
        .init = bp_init, .start = bp_start, .stop = bp_stop,
    };
    return &p;
}
