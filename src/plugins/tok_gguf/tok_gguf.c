#define _GNU_SOURCE
#include "prism/prism.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SPSPACE "\xE2\x96\x81"
enum { TOK_LEGACY, TOK_SPM, TOK_GPT2, TOK_SMOLLM };
enum { U_OTHER, U_LETTER, U_NUMBER, U_SPACE };
int gguf_unicode_class(uint32_t cp);

typedef struct { const char *s; int len, special_next; } piece_t;
typedef struct { const char *s; int len, id; } vslot_t;
typedef struct { int a, b, token, rank; } rslot_t;
typedef struct { const char *s; int len, id; } symbol_t;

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
    symbol_t *sym;
    size_t sym_cap;
    const void *scores;
    int engine, add_space, add_bos;
    int bos, eos, unk;
    int byte_ids[256], special[256];
    uint8_t unicode_byte[324];

    ec_entry_t **ec_ht;
    int ec_ht_size;
    ec_entry_t *ec_lru_head, *ec_lru_tail;
    int ec_n_entries;
    int ec_max_entries;
    uint32_t ec_clock;
    long long ec_hits, ec_misses;
} Tok;

static uint64_t hash_more(uint64_t h, const char *s, int len) {
    for (int i = 0; i < len; i++) { h ^= (unsigned char)s[i]; h *= 1099511628211ULL; }
    return h;
}

static int tok_lookup_pair(const Tok *t, const char *s, int len, const char *b, int blen) {
    uint64_t h = hash_more(hash_more(1469598103934665603ULL, s, len), b, blen);
    size_t i = (size_t)h & (t->vcap - 1);
    while (t->vt[i].s) {
        const vslot_t *slot = &t->vt[i];
        if (slot->len == len + blen && memcmp(slot->s, s, (size_t)len) == 0 &&
            (!blen || memcmp(slot->s + len, b, (size_t)blen) == 0)) return slot->id;
        i = (i + 1) & (t->vcap - 1);
    }
    return -1;
}

static int tok_lookup(const Tok *t, const char *s, int len) {
    return tok_lookup_pair(t, s, len, NULL, 0);
}

static void tok_insert(Tok *t, int id) {
    const char *s = t->vocab[id].s;
    int len = t->vocab[id].len;
    size_t i = (size_t)hash_more(1469598103934665603ULL, s, len) & (t->vcap - 1);
    while (t->vt[i].s) {
        if (t->vt[i].len == len && memcmp(t->vt[i].s, s, (size_t)len) == 0) return;
        i = (i + 1) & (t->vcap - 1);
    }
    t->vt[i] = (vslot_t){ s, len, id };
}

static rslot_t *rank_slot(const Tok *t, int a, int b) {
    size_t i = (size_t)(((uint64_t)(unsigned)a * 0x9e3779b1u) ^ ((uint64_t)(unsigned)b * 0x85ebca77u));
    i &= t->rcap - 1;
    while (t->rt[i].token && (t->rt[i].a != a || t->rt[i].b != b))
        i = (i + 1) & (t->rcap - 1);
    return &t->rt[i];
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

/* Invalid input octets remain individual bytes for byte-level tokenization. */
static int utf8_read(const char *s, const char *end, uint32_t *cp) {
    unsigned c = (unsigned char)*s;
    if (c < 128) { *cp = c; return 1; }
    int n = c >= 0xc2 && c <= 0xdf ? 2 : c >= 0xe0 && c <= 0xef ? 3 : c >= 0xf0 && c <= 0xf4 ? 4 : 1;
    if (n > 1 && end - s >= n) {
        uint32_t v = c & (0x7fu >> n);
        int i = 1;
        for (; i < n && ((unsigned char)s[i] & 0xc0) == 0x80; i++)
            v = (v << 6) | ((unsigned char)s[i] & 0x3f);
        if (i == n && v >= (n == 2 ? 0x80u : n == 3 ? 0x800u : 0x10000u) &&
            v <= 0x10ffff && !(v >= 0xd800 && v <= 0xdfff)) {
            *cp = v;
            return n;
        }
    }
    *cp = 0xfffd;
    return 1;
}

static int char_class(const char *p, const char *end, int *len) {
    uint32_t cp;
    *len = utf8_read(p, end, &cp);
    return gguf_unicode_class(cp);
}

/* GPT-2 ByteLevel pre-tokenization; the SmolLM pre-type first isolates numbers. */
static const char *gpt2_piece(const char *p, const char *end, int smollm) {
    static const char *const contractions[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
    if (*p == '\'') {
        for (size_t i = 0; i < sizeof(contractions) / sizeof(*contractions); i++) {
            size_t n = strlen(contractions[i]);
            if ((size_t)(end - p) >= n && memcmp(p, contractions[i], n) == 0) return p + n;
        }
    }
    int len, cls = char_class(p, end, &len);
    if (smollm && cls == U_NUMBER) return p + len;
    if (*p == ' ' && end - p > 1) {
        int next = char_class(p + 1, end, &len);
        if (next != U_SPACE && !(smollm && next == U_NUMBER)) {
            p++;
            cls = next;
        } else len = 1;
    }
    const char *last, *q = p;
    int next = cls;
    do {
        last = q;
        q += len;
        if (q == end) return q;
        next = char_class(q, end, &len);
    } while (next == cls);
    if (cls == U_SPACE && last > p && !(smollm && next == U_NUMBER)) return last;
    return q;
}

static symbol_t vocab_symbol(const Tok *t, int id) {
    return (symbol_t){ t->vocab[id].s, t->vocab[id].len, id };
}

static int merge_symbols(Tok *t, int n) {
    if (!t->rt && !t->scores) return n;
    while (n > 1) {
        int best_i = -1, best_id = -1, best_rank = INT_MAX;
        double best_score = -INFINITY;
        for (int i = 0; i + 1 < n; i++) {
            symbol_t a = t->sym[i], b = t->sym[i + 1];
            if (t->scores) {
                int id = tok_lookup_pair(t, a.s, a.len, b.s, b.len);
                if (id < 0) continue;
                double score = prism_gguf_num_at(t->scores, 6, id);
                if (score > best_score) { best_score = score; best_id = id; best_i = i; }
            } else if (a.id >= 0 && b.id >= 0) {
                const rslot_t *pair = rank_slot(t, a.id, b.id);
                if (pair->token && pair->rank < best_rank) {
                    best_rank = pair->rank; best_id = pair->token - 1; best_i = i;
                }
            }
        }
        if (best_i < 0) break;
        t->sym[best_i] = vocab_symbol(t, best_id);
        n--;
        memmove(t->sym + best_i + 1, t->sym + best_i + 2, (size_t)(n - best_i - 1) * sizeof(*t->sym));
    }
    return n;
}

static int encode_piece(Tok *t, const char *p, const char *end, int prefix, int *out, int max) {
    int n = 0, used = 0;
    if (t->engine >= TOK_GPT2) {
        for (; p < end; p++) {
            unsigned byte = (unsigned char)*p;
            if (t->byte_ids[byte] < 0) {
                /* A learned alphabet can omit bytes. Do not silently discard the input. */
                t->host->log(t->host, PRISM_LOG_ERROR, "tok.gguf: byte 0x%02X is not in the BPE vocabulary", byte);
                return -1;
            }
            t->sym[n++] = vocab_symbol(t, t->byte_ids[byte]);
        }
    } else {
        if (prefix) {
            int id = tok_lookup(t, SPSPACE, 3);
            if (id >= 0) t->sym[n++] = vocab_symbol(t, id);
        }
        while (p < end) {
            if (*p == ' ') {
                int id = tok_lookup(t, SPSPACE, 3);
                if (id >= 0) t->sym[n++] = vocab_symbol(t, id);
                else t->sym[n++] = (symbol_t){p, 1, -1};
                p++;
                continue;
            }
            uint32_t cp;
            int len = utf8_read(p, end, &cp);
            int id = -1;
            if (t->engine == TOK_LEGACY && !t->rt) {
                for (int try_len = end - p < 64 ? (int)(end - p) : 64; try_len > 0; try_len--) {
                    id = tok_lookup(t, p, try_len);
                    if (id >= 0) { len = try_len; break; }
                }
            } else id = tok_lookup(t, p, len);
            t->sym[n++] = (symbol_t){p, len, id};
            p += len;
        }
    }
    n = merge_symbols(t, n);
    for (int i = 0; i < n; i++) {
        symbol_t s = t->sym[i];
        if (s.id >= 0) {
            if (used == max) return -1;
            out[used++] = s.id;
        } else {
            for (int j = 0; j < s.len; j++) {
                int id = t->byte_ids[(unsigned char)s.s[j]];
                if (used == max || (id < 0 && t->unk < 0)) return -1;
                out[used++] = id < 0 ? t->unk : id;
            }
        }
    }
    return used;
}

static int special_at(const Tok *t, const char *p, const char *end) {
    int best = -1, len = 0;
    for (int i = t->special[(unsigned char)*p]; i >= 0; i = t->vocab[i].special_next) {
        piece_t s = t->vocab[i];
        if (s.len > len && end - p >= s.len && memcmp(s.s, p, (size_t)s.len) == 0) {
            best = i;
            len = s.len;
        }
    }
    return best;
}

static int encode_text(Tok *t, const char *text, const char *end, int *out, int max) {
    int emitted = 0;
    for (const char *p = text; p < end;) {
        int special = special_at(t, p, end);
        if (special >= 0) {
            if (emitted == max) return -1;
            out[emitted++] = special;
            p += t->vocab[special].len;
            continue;
        }
        const char *q = p + 1;
        while (q < end && special_at(t, q, end) < 0) q++;
        for (const char *s = p; s < q;) {
            const char *next = q;
            if (t->engine >= TOK_GPT2) next = gpt2_piece(s, q, t->engine == TOK_SMOLLM);
            else if (t->engine == TOK_LEGACY) {
                next = s + 1;
                while (next < q && *next != ' ') next++;
            }
            int prefix = t->engine < TOK_GPT2 && s == text && *s != ' ' && t->add_space;
            size_t need = (size_t)(next - s) + prefix;
            if (need > t->sym_cap) {
                symbol_t *sym = realloc(t->sym, need * sizeof(*sym));
                if (!sym) return -1;
                t->sym = sym;
                t->sym_cap = need;
            }
            int n = encode_piece(t, s, next, prefix, out + emitted, max - emitted);
            if (n < 0) return -1;
            emitted += n;
            s = next;
        }
        p = q;
    }

    return emitted;
}

static int tk_encode(void *st, const char *text, int *out, int max) {
    Tok *t = st;
    ec_entry_t *cached = ec_lookup(t, text);
    if (cached) {
        if (cached->n_tokens > max) return -1;
        memcpy(out, cached->tokens, (size_t)cached->n_tokens * sizeof(int));
        return cached->n_tokens;
    }
    size_t len = strlen(text);
    if (len >= INT_MAX - 1 || max < 0) return -1;
    int emitted;
    if (t->engine == TOK_GPT2 && t->add_space && len && *text != ' ' &&
        special_at(t, text, text + len) < 0) {
        char *padded = malloc(len + 1);
        if (!padded) return -1;
        padded[0] = ' ';
        memcpy(padded + 1, text, len);
        emitted = encode_text(t, padded, padded + len + 1, out, max);
        free(padded);
    } else emitted = encode_text(t, text, text + len, out, max);
    if (emitted >= 0) ec_store(t, text, out, emitted);
    return emitted;
}

static const char *tk_decode(void *st, int token, int *len) {
    Tok *t = st;
    if (token < 0 || token >= t->vocab_n) return NULL;
    if (len) *len = t->dec_len[token];
    return t->dec[token];
}

static int tk_bos(void *st) {
    Tok *t = st;
    return t->add_bos || t->host->cfg_int(t->host, "generate.bos", -1) == 1 ? t->bos : -1;
}
static int tk_eos(void *st) { return ((Tok *)st)->eos; }

static const prism_tok_iface IFACE = {
    .abi = PRISM_ABI, .encode = tk_encode, .decode = tk_decode, .bos = tk_bos, .eos = tk_eos,
};

static int gpt2_direct(unsigned b) {
    return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
}

static void build_byte_ids(Tok *t) {
    unsigned extra = 256;
    for (unsigned b = 0; b < 256; b++) {
        char marker[8];
        int len;
        if (t->engine >= TOK_GPT2) {
            unsigned cp = gpt2_direct(b) ? b : extra++;
            t->unicode_byte[cp] = (uint8_t)b;
            if (cp < 128) { marker[0] = (char)cp; len = 1; }
            else { marker[0] = (char)(0xc0 | (cp >> 6)); marker[1] = (char)(0x80 | (cp & 63)); len = 2; }
        } else len = snprintf(marker, sizeof marker, "<0x%02X>", b);
        t->byte_ids[b] = tok_lookup(t, marker, len);
    }
}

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
        if (t->engine >= TOK_GPT2) {
            for (int p = 0; p < n;) {
                uint32_t cp;
                int l = utf8_read(s + p, s + n, &cp);
                if ((cp < 256 && gpt2_direct(cp)) || (cp >= 256 && cp < sizeof(t->unicode_byte)))
                    d[o++] = (char)t->unicode_byte[cp];
                else { memcpy(d + o, s + p, (size_t)l); o += l; }
                p += l;
            }
        } else if (n == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x') {
            int hi = s[3] <= '9' ? s[3] - '0' : (s[3] | 32) - 'a' + 10;
            int lo = s[4] <= '9' ? s[4] - '0' : (s[4] | 32) - 'a' + 10;
            if (hi >= 0 && hi < 16 && lo >= 0 && lo < 16 && s[5] == '>') {
                d[o++] = (char)(hi * 16 + lo);
            } else memcpy(d + o, s, (size_t)n), o += n;
        } else {
            for (int p = 0; p < n; ) {
                if (n - p >= 3 && memcmp(s + p, SPSPACE, 3) == 0) { d[o++] = ' '; p += 3; }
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
    Tok *t = calloc(1, sizeof *t);
    if (!t) return -1;
    t->host = host;
    if (host->provide(host, "tok.gguf", &IFACE, t) != 0) {
        free(t);
        return -1;
    }
    self->state = t;
    return 0;
}

static const char *next_string(const void **cursor, int *len, int v1) {
    const char *s = prism_gguf_str_at_v(*cursor, 0, len, v1);
    *cursor = s + *len;
    return s;
}

static int token_id(Tok *t, const char *key, const char *legacy_key, int fallback, int *out) {
    long long id = fallback;
    int rc = prism_gguf_get_i64(t->g, key, &id);
    if (rc == 1 && legacy_key) rc = prism_gguf_get_i64(t->g, legacy_key, &id);
    if (rc < 0 || (rc == 0 && (id < -1 || id >= t->vocab_n))) {
        t->host->log(t->host, PRISM_LOG_ERROR, "tok.gguf: invalid token ID '%s'", key);
        return -1;
    }
    *out = id < t->vocab_n ? (int)id : -1;
    return 0;
}

static int load_merges(Tok *t, const void *payload, long long count, int v1) {
    if (count < 0 || count >= INT_MAX) return -1;
    t->rcap = 16;
    while (t->rcap < (size_t)count * 2) t->rcap <<= 1;
    t->rt = calloc(t->rcap, sizeof(*t->rt));
    if (!t->rt) return -1;
    for (int i = 0; i < count; i++) {
        int len;
        const char *s = next_string(&payload, &len, v1);
        const char *sep = memchr(s, ' ', (size_t)len);
        if (!sep || sep == s || sep + 1 == s + len) goto bad;
        int a_len = (int)(sep - s), b_len = len - a_len - 1;
        int a = tok_lookup(t, s, a_len), b = tok_lookup(t, sep + 1, b_len);
        int token = tok_lookup_pair(t, s, a_len, sep + 1, b_len);
        if (a < 0 || b < 0 || token < 0) goto bad;
        rslot_t *slot = rank_slot(t, a, b);
        if (!slot->token) *slot = (rslot_t){ a, b, token + 1, i };
        continue;
    bad:
        t->host->log(t->host, PRISM_LOG_ERROR, "tok.gguf: invalid BPE merge at index %d", i);
        return -1;
    }
    return 0;
}

static int tk_load(Tok *t, const char *path) {
    prism_host *h = t->host;
    if (prism_gguf_open(h, path, &t->g) != 0) return -1;
    const char *model = "", *pre = "";
    if (prism_gguf_get_str(t->g, "tokenizer.ggml.model", &model) < 0 ||
        prism_gguf_get_str(t->g, "tokenizer.ggml.pre", &pre) < 0) {
        h->log(h, PRISM_LOG_ERROR, "tok.gguf: invalid tokenizer model or pre-tokenizer metadata");
        return -1;
    }
    if (!strcmp(model, "llama") && (!*pre || !strcmp(pre, "default"))) t->engine = TOK_SPM;
    else if (!strcmp(model, "gpt2") && !strcmp(pre, "smollm")) t->engine = TOK_SMOLLM;
    else if (!strcmp(model, "gpt2") && (!strcmp(pre, "gpt2") || !*pre)) t->engine = TOK_GPT2;
    else if (*model || *pre) {
        h->log(h, PRISM_LOG_ERROR, "tok.gguf: unsupported tokenizer model '%s' with pre-tokenizer '%s'", model, pre);
        return -1;
    }
    int type, v1 = prism_gguf_v1(t->g);
    long long count;
    const void *payload;
    if (prism_gguf_array(t->g, "tokenizer.ggml.tokens", &type, &count, &payload) != 0 ||
        type != 8 || count <= 0 || count >= INT_MAX) {
        h->log(h, PRISM_LOG_ERROR, "tok.gguf: %s: invalid tokenizer.ggml.tokens string array", path);
        return -1;
    }
    t->vocab_n = (int)count;
    t->vocab = calloc((size_t)count, sizeof(*t->vocab));
    t->vcap = 16;
    while (t->vcap < (size_t)count * 2) t->vcap <<= 1;
    t->vt = calloc(t->vcap, sizeof(*t->vt));
    if (!t->vocab || !t->vt) return -1;

    const void *types = NULL;
    long long ntypes;
    if (prism_gguf_array(t->g, "tokenizer.ggml.token_type", &type, &ntypes, &types) == 0 &&
        ((type != 4 && type != 5) || ntypes != count)) {
        h->log(h, PRISM_LOG_ERROR, "tok.gguf: invalid tokenizer.ggml.token_type array");
        return -1;
    }
    for (int b = 0; b < 256; b++) t->special[b] = -1;
    for (int i = 0; i < t->vocab_n; i++) {
        piece_t *s = &t->vocab[i];
        s->s = next_string(&payload, &s->len, v1);
        double token_type = types ? prism_gguf_num_at(types, type, i) : 0;
        if (s->len && (token_type == 3 || token_type == 4)) {
            int b = (unsigned char)s->s[0];
            s->special_next = t->special[b];
            t->special[b] = i;
        }
        tok_insert(t, i);
    }

    if (t->engine == TOK_SPM) {
        if (prism_gguf_array(t->g, "tokenizer.ggml.scores", &type, &count, &t->scores) != 0 ||
            type != 6 || count != t->vocab_n) {
            h->log(h, PRISM_LOG_ERROR, "tok.gguf: Llama SentencePiece BPE requires a score per token");
            return -1;
        }
    } else {
        int merges = prism_gguf_array(t->g, "tokenizer.ggml.merges", &type, &count, &payload);
        if ((merges != 0 && t->engine >= TOK_GPT2) || (merges == 0 && type != 8)) {
            h->log(h, PRISM_LOG_ERROR, "tok.gguf: BPE requires a tokenizer.ggml.merges string array");
            return -1;
        }
        if (merges == 0 && load_merges(t, payload, count, v1) != 0) return -1;
    }

    int legacy_bos = t->engine >= TOK_GPT2 ? -1 : 1, legacy_eos = t->engine >= TOK_GPT2 ? -1 : 2;
    if (token_id(t, "tokenizer.ggml.bos_token_id", "llama.bos_token_id", legacy_bos, &t->bos) ||
        token_id(t, "tokenizer.ggml.eos_token_id", "llama.eos_token_id", legacy_eos, &t->eos) ||
        token_id(t, "tokenizer.ggml.unknown_token_id", NULL, t->engine >= TOK_GPT2 ? -1 : 0, &t->unk))
        return -1;
    int add_bos = t->engine < TOK_GPT2, add_space = t->engine < TOK_GPT2, add_eos = 0;
    if (prism_gguf_get_bool(t->g, "tokenizer.ggml.add_bos_token", &add_bos) < 0 ||
        prism_gguf_get_bool(t->g, "tokenizer.ggml.add_space_prefix", &add_space) < 0 ||
        prism_gguf_get_bool(t->g, "tokenizer.ggml.add_eos_token", &add_eos) < 0 ||
        (add_bos && t->engine != TOK_LEGACY && t->bos < 0) || add_eos ||
        (add_space && t->engine == TOK_SMOLLM)) {
        h->log(h, PRISM_LOG_ERROR, "tok.gguf: invalid or unsupported special-token/space configuration");
        return -1;
    }
    t->add_bos = add_bos;
    t->add_space = add_space;
    build_byte_ids(t);
    if (build_decode(t)) return -1;
    ec_init(t);
    h->log(h, PRISM_LOG_INFO, "tok.gguf: %s: vocab=%d tokenizer=%s%s%s", path, t->vocab_n,
           *model ? model : "legacy", *pre ? "/" : "", pre);
    return 0;
}

static void tk_stop(prism_plugin *self) {
    Tok *t = self->state;
    if (t->g) prism_gguf_close(t->g);
    if (t->dec)
        for (int i = 0; i < t->vocab_n; i++) free(t->dec[i]);
    ec_free(t);
    free(t->vocab); free(t->dec); free(t->dec_len); free(t->vt); free(t->rt); free(t->sym);
    free(t);
    self->state = NULL;
}

static int tk_start(prism_plugin *self) {
    Tok *t = self->state;
    prism_host *h = t->host;
    if (!prism_is_active(h, "tokenizer.active", "tok.gguf", "tok.byte")) return 0;
    const char *path = h->cfg(h, "tokenizer.gguf_path", h->cfg(h, "model.path", NULL));
    if (path) return tk_load(t, path);
    h->log(h, PRISM_LOG_ERROR, "tok.gguf: no GGUF file (set tokenizer.gguf_path or model.path)");
    return -1;
}

const prism_plugin *prism_plugin__tok_gguf(void) {
    static prism_plugin p = {
        .abi = PRISM_ABI, .name = "tok.gguf", .version = "0.1.0",
        .layer = PRISM_LAYER_TOKENIZER, .priority = 102,
        .init = tk_init, .start = tk_start, .stop = tk_stop,
    };
    return &p;
}
