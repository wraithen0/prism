#define _GNU_SOURCE
#include "prism/prism.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SPSPACE "\xE2\x96\x81"
#define GPT2SPACE "\xC4\xA0"
#define GPT2NL "\xC4\x8A"

typedef struct { const char *s; int len; } piece_t;
typedef struct { const char *s; int len; int id; int used; } vslot_t;
typedef struct { char *key; int len; long long rank; int used; } rslot_t;

typedef struct ec_entry {
    char *text;
    int *tokens;
    int n_tokens;
    uint32_t last_used;
    struct ec_entry *lru_prev, *lru_next;
    struct ec_entry *ht_next;
} ec_entry_t;

typedef struct {
    prism_host *host;
    prism_gguf *g;
    piece_t *vocab;
    int vocab_n;
    char **dec;
    int *dec_len;
    size_t vcap;
    vslot_t *vt;
    size_t rcap;
    rslot_t *rt;
    int *sym;
    int sym_cap;
    int has_merges;
    int bos, eos;

    ec_entry_t **ec_ht;
    int ec_ht_size;
    ec_entry_t *ec_lru_head, *ec_lru_tail;
    int ec_n_entries;
    int ec_max_entries;
    uint32_t ec_clock;
    long long ec_hits, ec_misses;
} Tok;

static uint64_t hash_bytes(const char *s, int len) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < len; i++) { h ^= (unsigned char)s[i]; h *= 1099511628211ULL; }
    return h;
}

static int tok_lookup(const Tok *t, const char *s, int len) {
    size_t i = (size_t)hash_bytes(s, len) & (t->vcap - 1);
    while (t->vt[i].used) {
        if (t->vt[i].len == len && memcmp(t->vt[i].s, s, (size_t)len) == 0) return t->vt[i].id;
        i = (i + 1) & (t->vcap - 1);
    }
    return -1;
}

static void tok_insert(Tok *t, int id) {
    const char *s = t->vocab[id].s;
    int len = t->vocab[id].len;
    size_t i = (size_t)hash_bytes(s, len) & (t->vcap - 1);
    while (t->vt[i].used) i = (i + 1) & (t->vcap - 1);
    t->vt[i] = (vslot_t){ s, len, id, 1 };
}

static long long rank_lookup(const Tok *t, const char *key, int len) {
    if (!t->rt || t->rcap == 0) return -1;
    size_t i = (size_t)hash_bytes(key, len) & (t->rcap - 1);
    while (t->rt[i].used) {
        if (t->rt[i].len == len && memcmp(t->rt[i].key, key, (size_t)len) == 0) return t->rt[i].rank;
        i = (i + 1) & (t->rcap - 1);
    }
    return -1;
}

static void rank_insert(Tok *t, const char *key, int len, long long rank) {
    size_t i = (size_t)hash_bytes(key, len) & (t->rcap - 1);
    while (t->rt[i].used) i = (i + 1) & (t->rcap - 1);
    t->rt[i] = (rslot_t){ memcpy(malloc((size_t)len), key, (size_t)len), len, rank, 1 };
}

static unsigned str_hash(const char *s) {
    unsigned h = 2166136261u;
    for (const char *p = s; *p; p++) {
        h ^= (unsigned char)*p;
        h *= 16777619u;
    }
    return h;
}

static void ec_lru_remove(Tok *t, ec_entry_t *e) {
    if (e->lru_prev) e->lru_prev->lru_next = e->lru_next;
    else t->ec_lru_head = e->lru_next;
    if (e->lru_next) e->lru_next->lru_prev = e->lru_prev;
    else t->ec_lru_tail = e->lru_prev;
    e->lru_prev = e->lru_next = NULL;
}

static void ec_lru_push_front(Tok *t, ec_entry_t *e) {
    e->lru_next = t->ec_lru_head;
    e->lru_prev = NULL;
    if (t->ec_lru_head) t->ec_lru_head->lru_prev = e;
    t->ec_lru_head = e;
    if (!t->ec_lru_tail) t->ec_lru_tail = e;
}

static void ec_lru_touch(Tok *t, ec_entry_t *e) {
    ec_lru_remove(t, e);
    ec_lru_push_front(t, e);
}

static ec_entry_t *ec_lookup(Tok *t, const char *text) {
    if (!t->ec_ht) return NULL;
    unsigned h = str_hash(text);
    int bucket = (int)(h & (unsigned)(t->ec_ht_size - 1));
    for (ec_entry_t *e = t->ec_ht[bucket]; e; e = e->ht_next) {
        if (strcmp(e->text, text) == 0) {
            t->ec_hits++;
            e->last_used = ++t->ec_clock;
            ec_lru_touch(t, e);
            return e;
        }
    }
    t->ec_misses++;
    return NULL;
}

static void ec_store(Tok *t, const char *text, const int *tokens, int n_tokens) {
    if (!t->ec_ht || n_tokens <= 0) return;

    ec_entry_t *existing = ec_lookup(t, text);
    if (existing) return;

    while (t->ec_n_entries >= t->ec_max_entries && t->ec_lru_tail) {
        ec_entry_t *victim = t->ec_lru_tail;

        unsigned vh = str_hash(victim->text);
        int vb = (int)(vh & (unsigned)(t->ec_ht_size - 1));
        ec_entry_t **pp = &t->ec_ht[vb];
        while (*pp) {
            if (*pp == victim) { *pp = victim->ht_next; break; }
            pp = &(*pp)->ht_next;
        }
        ec_lru_remove(t, victim);
        free(victim->text);
        free(victim->tokens);
        free(victim);
        t->ec_n_entries--;
    }

    ec_entry_t *e = malloc(sizeof(*e));
    if (!e) return;
    e->text = strdup(text);
    e->tokens = malloc((size_t)n_tokens * sizeof(int));
    if (!e->text || !e->tokens) {
        free(e->text);
        free(e->tokens);
        free(e);
        return;
    }
    memcpy(e->tokens, tokens, (size_t)n_tokens * sizeof(int));
    e->n_tokens = n_tokens;
    e->last_used = ++t->ec_clock;

    unsigned h = str_hash(text);
    int bucket = (int)(h & (unsigned)(t->ec_ht_size - 1));
    e->ht_next = t->ec_ht[bucket];
    t->ec_ht[bucket] = e;

    ec_lru_push_front(t, e);
    t->ec_n_entries++;
}

static void ec_init(Tok *t) {
    t->ec_ht_size = 256;
    t->ec_ht = calloc((size_t)t->ec_ht_size, sizeof(ec_entry_t *));
    t->ec_max_entries = 128;
    t->ec_n_entries = 0;
    t->ec_clock = 0;
    t->ec_hits = 0;
    t->ec_misses = 0;
}

static void ec_free(Tok *t) {
    if (!t->ec_ht) return;
    for (int i = 0; i < t->ec_ht_size; i++) {
        ec_entry_t *e = t->ec_ht[i];
        while (e) {
            ec_entry_t *next = e->ht_next;
            free(e->text);
            free(e->tokens);
            free(e);
            e = next;
        }
    }
    free(t->ec_ht);
    t->ec_ht = NULL;
}

static int utf8_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

static int byte_token(char *buf, int byte) {
    return snprintf(buf, 8, "<0x%02X>", byte);
}

static int tk_encode(void *st, const char *text, int *out, int max) {
    Tok *t = st;

    ec_entry_t *cached = ec_lookup(t, text);
    if (cached) {
        int n = cached->n_tokens < max ? cached->n_tokens : max;
        memcpy(out, cached->tokens, (size_t)n * sizeof(int));
        return n;
    }

    int n = (int)strlen(text);
    if (t->sym_cap < n + 2) {
        t->sym = realloc(t->sym, (size_t)(n + 2) * sizeof(int));
        t->sym_cap = n + 2;
    }
    int emitted = 0;
    for (int pos = 0; pos <= n && emitted < max; ) {

        int start = pos;
        if (pos < n && text[pos] == ' ') pos++;
        while (pos < n && text[pos] != ' ') pos += utf8_len((unsigned char)text[pos]);
        int wstart = start, wend = pos;
        if (text[wstart] == ' ') wstart++;

        int nsym = 0;
        char bt[8];
        int sp = tok_lookup(t, SPSPACE, 3);
        if (sp < 0) sp = tok_lookup(t, GPT2SPACE, 2);
        if (sp < 0 && wstart > start && text[start] == ' ') sp = 0;
        if (wstart > start && text[start] == ' ') {
            t->sym[nsym++] = sp;
        } else if (start == 0 && sp >= 0) {
            t->sym[nsym++] = sp;
        }

        if (t->has_merges) {

            for (int p = wstart; p < wend; ) {
                int cl = utf8_len((unsigned char)text[p]);
                int id = tok_lookup(t, text + p, cl);
                if (id < 0) {
                    for (int b = 0; b < cl; b++) {
                        byte_token(bt, (unsigned char)text[p + b]);
                        id = tok_lookup(t, bt, (int)strlen(bt));
                        t->sym[nsym++] = id < 0 ? 0 : id;
                    }
                } else {
                    t->sym[nsym++] = id;
                }
                p += cl;
            }
            while (nsym > 1) {
                long long best = -1;
                int bi = -1;
                for (int i = 0; i + 1 < nsym; i++) {
                    char key[512];
                    int la = t->vocab[t->sym[i]].len, lb = t->vocab[t->sym[i + 1]].len;
                    if (la + lb + 1 > (int)sizeof key) continue;
                    memcpy(key, t->vocab[t->sym[i]].s, (size_t)la);
                    key[la] = 1;
                    memcpy(key + la + 1, t->vocab[t->sym[i + 1]].s, (size_t)lb);
                    long long r = rank_lookup(t, key, la + lb + 1);
                    if (r >= 0 && (bi < 0 || r < best)) { best = r; bi = i; }
                }
                if (bi < 0) break;
                int la = t->vocab[t->sym[bi]].len, lb = t->vocab[t->sym[bi + 1]].len;
                char cat[512];
                if (la + lb > (int)sizeof cat) break;
                memcpy(cat, t->vocab[t->sym[bi]].s, (size_t)la);
                memcpy(cat + la, t->vocab[t->sym[bi + 1]].s, (size_t)lb);
                int merged = tok_lookup(t, cat, la + lb);
                if (merged < 0) break;
                t->sym[bi] = merged;
                memmove(t->sym + bi + 1, t->sym + bi + 2, (size_t)(nsym - bi - 2) * sizeof(int));
                nsym--;
            }
            for (int i = 0; i < nsym && emitted < max; i++) out[emitted++] = t->sym[i];
        } else {

            static const int GREEDY_MAXLEN = 64;
            for (int p = wstart; p < wend && emitted < max; ) {
                int maxl = wend - p < GREEDY_MAXLEN ? wend - p : GREEDY_MAXLEN;
                int found = -1, flen = 0;
                for (int L = maxl; L >= 1; L--) {
                    int id = tok_lookup(t, text + p, L);
                    if (id >= 0) { found = id; flen = L; break; }
                }
                if (found >= 0) { t->sym[nsym++] = found; p += flen; }
                else {
                    byte_token(bt, (unsigned char)text[p]);
                    int id = tok_lookup(t, bt, (int)strlen(bt));
                    t->sym[nsym++] = id < 0 ? 0 : id;
                    p++;
                }
            }
            for (int i = 0; i < nsym && emitted < max; i++) out[emitted++] = t->sym[i];
        }
        if (pos == start) break;
    }

    if (emitted > 0) {
        ec_store(t, text, out, emitted);
    }

    return emitted;
}

static const char *tk_decode(void *st, int token, int *len) {
    Tok *t = st;
    if (token < 0 || token >= t->vocab_n) return NULL;
    if (len) *len = t->dec_len[token];
    return t->dec[token];
}

static int tk_bos(void *st) { return ((Tok *)st)->bos; }
static int tk_eos(void *st) { return ((Tok *)st)->eos; }

static const prism_tok_iface IFACE = {
    .abi = PRISM_ABI, .encode = tk_encode, .decode = tk_decode, .bos = tk_bos, .eos = tk_eos,
};

static int build_decode(Tok *t) {
    t->dec = calloc((size_t)t->vocab_n, sizeof(char *));
    t->dec_len = calloc((size_t)t->vocab_n, sizeof(int));
    if (!t->dec || !t->dec_len) return -1;
    for (int i = 0; i < t->vocab_n; i++) {
        const char *s = t->vocab[i].s;
        int n = t->vocab[i].len;
        char *d = malloc((size_t)n + 1);
        if (!d) return -1;
        int o = 0;
        if (n == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x') {
            int hi = s[3] <= '9' ? s[3] - '0' : (s[3] | 32) - 'a' + 10;
            int lo = s[4] <= '9' ? s[4] - '0' : (s[4] | 32) - 'a' + 10;
            if (hi >= 0 && hi < 16 && lo >= 0 && lo < 16 && s[5] == '>') {
                d[o++] = (char)(hi * 16 + lo);
            } else memcpy(d + o, s, (size_t)n), o += n;
        } else {
            for (int p = 0; p < n; ) {
                if (n - p >= 3 && memcmp(s + p, SPSPACE, 3) == 0) { d[o++] = ' '; p += 3; }
                else if (n - p >= 2 && memcmp(s + p, GPT2SPACE, 2) == 0) { d[o++] = ' '; p += 2; }
                else if (n - p >= 2 && memcmp(s + p, GPT2NL, 2) == 0) { d[o++] = '\n'; p += 2; }
                else d[o++] = s[p++];
            }
        }
        d[o] = 0;
        t->dec[i] = d;
        t->dec_len[i] = o;
    }
    return 0;
}

static int tk_init(prism_plugin *self, prism_host *host) {
    (void)self;
    Tok *t = calloc(1, sizeof *t);
    if (!t) return -1;
    t->host = host;
    self->state = t;
    return host->provide(host, "tok.gguf", &IFACE, t);
}

static int tk_start(prism_plugin *self) {
    Tok *t = self->state;
    prism_host *h = t->host;
    int active = prism_is_active(h, "tokenizer.active", "tok.gguf", "tok.byte");
    const char *path = h->cfg(h, "tokenizer.gguf_path", NULL);
    if (!path) path = h->cfg(h, "model.path", NULL);
    if (!path) {
        if (!active) return 0;
        h->log(h, PRISM_LOG_ERROR, "tok.gguf: no GGUF file (set tokenizer.gguf_path or model.path)");
        return -1;
    }

    int magic_ok = 1;
    FILE *mf = fopen(path, "rb");
    if (mf) {
        uint32_t magic = 0;
        if (fread(&magic, 4, 1, mf) == 1) magic_ok = (magic == PRISM_GGUF_MAGIC);
        fclose(mf);
    }
    if (!magic_ok) {
        if (!active) {
            h->log(h, PRISM_LOG_INFO, "tok.gguf: %s is not GGUF — declining (tokenizer.active=%s)",
                   path, h->cfg(h, "tokenizer.active", "tok.byte"));
            return 0;
        }
        h->log(h, PRISM_LOG_ERROR, "tok.gguf: %s: not a GGUF file", path);
        return -1;
    }
    if (prism_gguf_open(h, path, &t->g) != 0) return -1;

    int et;
    long long count;
    const void *payload;
    if (prism_gguf_array(t->g, "tokenizer.ggml.tokens", &et, &count, &payload) != 0 || et != 8) {
        if (!active) {
            h->log(h, PRISM_LOG_INFO, "tok.gguf: %s has no tokenizer.ggml.tokens — declining", path);
            return 0;
        }
        h->log(h, PRISM_LOG_ERROR, "tok.gguf: %s: no tokenizer.ggml.tokens string array", path);
        return -1;
    }
    t->vocab_n = (int)count;
    t->vocab = calloc((size_t)count, sizeof(piece_t));
    if (!t->vocab) return -1;
    for (int i = 0; i < t->vocab_n; i++) {
        int l;
        t->vocab[i].s = prism_gguf_str_at_v(payload, i, &l, prism_gguf_v1(t->g));
        t->vocab[i].len = l;
    }

    t->vcap = 1024;
    while (t->vcap < (size_t)t->vocab_n * 4) t->vcap <<= 1;
    t->vt = calloc(t->vcap, sizeof(vslot_t));
    if (!t->vt) return -1;
    for (int i = 0; i < t->vocab_n; i++) tok_insert(t, i);

    if (build_decode(t) != 0) return -1;

    if (prism_gguf_array(t->g, "tokenizer.ggml.merges", &et, &count, &payload) == 0 && et == 8) {
        t->has_merges = 1;
        t->rcap = 1024;
        while (t->rcap < (size_t)count * 4) t->rcap <<= 1;
        t->rt = calloc(t->rcap, sizeof(rslot_t));
        if (!t->rt) return -1;
        for (long long i = 0; i < count; i++) {
            int l;
            const char *m = prism_gguf_str_at_v(payload, i, &l, prism_gguf_v1(t->g));
            const char *sp = memchr(m, ' ', (size_t)l);
            if (!sp) continue;
            int la = (int)(sp - m), lb = l - la - 1;
            if (la <= 0 || lb <= 0 || la + lb + 1 > 512) continue;
            char key[512];
            memcpy(key, m, (size_t)la);
            key[la] = 1;
            memcpy(key + la + 1, sp + 1, (size_t)lb);
            rank_insert(t, key, la + lb + 1, i);
        }
    }

    t->bos = (int)prism_gguf_i64(t->g, "llama.bos_token_id", 1);
    t->eos = (int)prism_gguf_i64(t->g, "llama.eos_token_id", 2);
    if (t->bos >= t->vocab_n) t->bos = -1;
    if (t->eos >= t->vocab_n) t->eos = -1;

    ec_init(t);

    h->log(h, PRISM_LOG_INFO, "tok.gguf: %s: vocab=%d", path, t->vocab_n);
    return 0;
}

static void tk_stop(prism_plugin *self) {
    Tok *t = self->state;
    if (!t) return;
    if (t->g) prism_gguf_close(t->g);
    if (t->dec)
        for (int i = 0; i < t->vocab_n; i++) free(t->dec[i]);
    if (t->rt)
        for (size_t i = 0; i < t->rcap; i++) free(t->rt[i].key);
    ec_free(t);
    free(t->vocab); free(t->dec); free(t->dec_len); free(t->vt); free(t->rt); free(t->sym);
    free(t);
}

const prism_plugin *prism_plugin__tok_gguf(void) {
    static prism_plugin p = {
        .abi = PRISM_ABI, .name = "tok.gguf", .version = "0.1.0",
        .layer = PRISM_LAYER_TOKENIZER, .priority = 102,
        .init = tk_init, .start = tk_start, .stop = tk_stop,
    };
    return &p;
}
