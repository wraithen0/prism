#define _GNU_SOURCE
#include "prism/prism.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>

typedef struct {
    char *key;
    union { long long i; double f; } value;
    char *s;
    int type, arr_type;
    long long arr_count, arr_off, arr_end;
} gmeta_t;
typedef struct {
    char *name;
    int n_dims;
    long long ne[4];
    int type;
    long long offset;
} gtensor_t;

typedef struct ht_entry {
    char *key;
    int meta_idx;
    struct ht_entry *next;
} ht_entry_t;

struct prism_gguf {
    void *map;
    size_t map_size;
    gmeta_t *meta;
    int n_meta;
    gtensor_t *ten;
    int n_ten;
    size_t data_start, alignment;
    int v1;

    ht_entry_t **meta_ht;
    int meta_ht_size;
    int *ten_ht;
    int ten_ht_size;
};

static unsigned str_hash(const char *s) {
    unsigned h = 2166136261u;
    for (const char *p = s; *p; p++) {
        h ^= (unsigned char)*p;
        h *= 16777619u;
    }
    return h;
}

static void build_meta_ht(prism_gguf *g) {

    int size = 16;
    while (size < g->n_meta * 2) size *= 2;
    g->meta_ht_size = size;
    g->meta_ht = calloc((size_t)size, sizeof(ht_entry_t *));
    if (!g->meta_ht) return;

    for (int i = 0; i < g->n_meta; i++) {
        if (!g->meta[i].key) continue;
        unsigned h = str_hash(g->meta[i].key) & (unsigned)(size - 1);
        ht_entry_t *e = malloc(sizeof(*e));
        if (!e) continue;
        e->key = g->meta[i].key;
        e->meta_idx = i;
        e->next = g->meta_ht[h];
        g->meta_ht[h] = e;
    }
}

static void build_ten_ht(prism_gguf *g) {
    int size = 16;
    while (size < g->n_ten * 2) size *= 2;
    g->ten_ht_size = size;

    g->ten_ht = malloc((size_t)size * sizeof(int) * 2);
    if (!g->ten_ht) return;

    int *hashes = g->ten_ht;
    int *indices = g->ten_ht + size;

    for (int i = 0; i < size; i++) {
        hashes[i] = 0;
        indices[i] = -1;
    }

    for (int i = 0; i < g->n_ten; i++) {
        if (!g->ten[i].name) continue;
        unsigned h = str_hash(g->ten[i].name);
        int idx = (int)(h & (unsigned)(size - 1));
        while (indices[idx] != -1) {
            idx = (idx + 1) & (size - 1);
        }
        hashes[idx] = (int)h;
        indices[idx] = i;
    }
}

static int ten_ht_lookup(prism_gguf *g, const char *name) {
    if (!g->ten_ht || !name) return -1;
    unsigned h = str_hash(name);
    int idx = (int)(h & (unsigned)(g->ten_ht_size - 1));
    int start = idx;
    int *hashes = g->ten_ht;
    int *indices = g->ten_ht + g->ten_ht_size;
    do {
        if (indices[idx] == -1) return -1;
        if (hashes[idx] == (int)h) {
            int ten_idx = indices[idx];
            if (ten_idx < g->n_ten && g->ten[ten_idx].name &&
                strcmp(g->ten[ten_idx].name, name) == 0) {
                return ten_idx;
            }
        }
        idx = (idx + 1) & (g->ten_ht_size - 1);
    } while (idx != start);
    return -1;
}

static void free_ht(prism_gguf *g) {
    if (g->meta_ht) {
        for (int i = 0; i < g->meta_ht_size; i++) {
            ht_entry_t *e = g->meta_ht[i];
            while (e) {
                ht_entry_t *next = e->next;
                free(e);
                e = next;
            }
        }
        free(g->meta_ht);
        g->meta_ht = NULL;
    }
    free(g->ten_ht);
    g->ten_ht = NULL;
}

typedef struct { FILE *f; int err, v1; long long fsize; } rd_t;

static int rd_bytes(rd_t *r, void *dst, size_t n) {
    if (r->err || fread(dst, 1, n, r->f) != n) { r->err = 1; return -1; }
    return 0;
}

static int rd_u64(rd_t *r, uint64_t *v) { return rd_bytes(r, v, 8); }
static int rd_u32(rd_t *r, uint32_t *v) { return rd_bytes(r, v, 4); }

static int rd_str(rd_t *r, char **out) {
    uint64_t len;
    if (r->v1) {
        uint32_t len32;
        if (rd_u32(r, &len32)) { r->err = 1; return -1; }
        len = len32;
    } else if (rd_u64(r, &len)) { r->err = 1; return -1; }
    if (len > (1u << 20)) { r->err = 1; return -1; }
    if (!out) {
        long pos = ftell(r->f);
        if (pos < 0 || pos > r->fsize || len > (uint64_t)(r->fsize - pos) ||
            fseek(r->f, (long)len, SEEK_CUR)) {
            r->err = 1;
            return -1;
        }
        return 0;
    }
    char *s = malloc((size_t)len + 1);
    if (!s || (len && (rd_bytes(r, s, (size_t)len) || memchr(s, 0, (size_t)len)))) {
        free(s);
        r->err = 1;
        return -1;
    }
    s[len] = 0;
    *out = s;
    return 0;
}

static int gguf_scalar_size(int t) {
    switch (t) {
    case 0: case 1: case 7: return 1;
    case 2: case 3: return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
    default: return -1;
    }
}

static int rd_value(rd_t *r, int type, gmeta_t *slot, int depth) {
    if (depth > 16) { r->err = 1; return -1; }
    if (type == 8) return rd_str(r, slot ? &slot->s : NULL);
    if (type == 9) {
        uint32_t et;
        uint64_t n;
        if (rd_u32(r, &et)) return -1;
        if (r->v1) {
            uint32_t n32;
            if (rd_u32(r, &n32)) return -1;
            n = n32;
        } else if (rd_u64(r, &n)) return -1;
        if (slot) {
            long off = ftell(r->f);
            if (off < 0) { r->err = 1; return -1; }
            slot->arr_type = (int)et;
            slot->arr_count = (long long)n;
            slot->arr_off = off;
        }
        int ssz = gguf_scalar_size((int)et);
        if (ssz > 0) {

            long cur = ftell(r->f);
            if (cur < 0 || cur > r->fsize ||
                n > (unsigned long long)((r->fsize - cur) / ssz)) { r->err = 1; return -1; }
            if (fseek(r->f, (long)(ssz * (long long)n), SEEK_CUR) != 0) { r->err = 1; return -1; }
        } else {
            for (uint64_t i = 0; i < n; i++)
                if (rd_value(r, (int)et, NULL, depth + 1)) return -1;
        }
        if (slot) {

            long end = ftell(r->f);
            if (end < 0 || (unsigned long long)end > (unsigned long long)r->fsize) { r->err = 1; return -1; }
            slot->arr_end = end;
        }
        return 0;
    }
    int sz = gguf_scalar_size(type);
    if (sz < 0) { r->err = 1; return -1; }
    uint8_t buf[8];
    if (rd_bytes(r, buf, (size_t)sz)) return -1;
    if (slot) {
        switch (type) {
        case 0: slot->value.i = *(uint8_t *)buf; break;
        case 1: slot->value.i = *(int8_t *)buf; break;
        case 2: { uint16_t v; memcpy(&v, buf, 2); slot->value.i = v; } break;
        case 3: { int16_t v; memcpy(&v, buf, 2); slot->value.i = v; } break;
        case 4: { uint32_t v; memcpy(&v, buf, 4); slot->value.i = v; } break;
        case 5: { int32_t v; memcpy(&v, buf, 4); slot->value.i = v; } break;
        case 6: { float v; memcpy(&v, buf, 4); slot->value.f = v; } break;
        case 7: slot->value.i = buf[0]; break;
        case 10: {
            uint64_t v;
            memcpy(&v, buf, 8);
            slot->value.i = v <= INT64_MAX ? (long long)v : -1;
        } break;
        case 11: { int64_t v; memcpy(&v, buf, 8); slot->value.i = v; } break;
        case 12: memcpy(&slot->value.f, buf, 8); break;
        }
    }
    return 0;
}

#define PRISM_GGUF_MAX_DIM ((long long)1 << 31)

static int ten_block(int type, int *block, int *bytes) {
    *block = 1;
    switch (type) {
    case PRISM_GGUF_T_F32: *bytes = 4; return 0;
    case PRISM_GGUF_T_F16:
    case PRISM_GGUF_T_BF16: *bytes = 2; return 0;
    case PRISM_GGUF_T_Q4_0: *block = 32; *bytes = 18; return 0;
    case PRISM_GGUF_T_Q4_1: *block = 32; *bytes = 20; return 0;
    case PRISM_GGUF_T_Q5_0: *block = 32; *bytes = 22; return 0;
    case PRISM_GGUF_T_Q5_1: *block = 32; *bytes = 24; return 0;
    case PRISM_GGUF_T_Q8_0: *block = 32; *bytes = 34; return 0;
    case PRISM_GGUF_T_Q4_K: *block = 256; *bytes = 144; return 0;
    case PRISM_GGUF_T_Q5_K: *block = 256; *bytes = 176; return 0;
    case PRISM_GGUF_T_Q6_K: *block = 256; *bytes = 210; return 0;
    default: return -1;
    }
}

long long prism_gguf_tensor_bytes(int type, long long nelem) {
    int block, bytes;
    long long total;
    if (ten_block(type, &block, &bytes) || nelem < 0 || nelem % block ||
        __builtin_mul_overflow(nelem / block, bytes, &total)) return -1;
    return total;
}

static long long ten_nelem(const gtensor_t *t) {
    long long nelem = 1;
    for (int d = 0; d < t->n_dims; d++) {
        if (t->ne[d] < 1 || t->ne[d] > PRISM_GGUF_MAX_DIM) return -1;
        if (__builtin_mul_overflow(nelem, t->ne[d], &nelem)) return -1;
    }
    return nelem;
}

static int ten_offset_cmp(const void *a, const void *b) {
    const gtensor_t *ta = a, *tb = b;
    return (ta->offset > tb->offset) - (ta->offset < tb->offset);
}

static int ten_view(const prism_gguf *g, const gtensor_t *t, size_t *off_out, size_t *bytes_out) {
    int block, block_bytes;
    if (ten_block(t->type, &block, &block_bytes)) return -2;
    long long nelem = ten_nelem(t), bytes;
    if (nelem < 0 || t->ne[0] % block ||
        __builtin_mul_overflow(nelem / block, block_bytes, &bytes) ||
        !g->alignment || t->offset < 0 || (uint64_t)t->offset % g->alignment ||
        g->data_start > g->map_size || (uint64_t)t->offset > g->map_size - g->data_start)
        return -1;
    size_t off = g->data_start + (size_t)t->offset;
    if ((uint64_t)bytes > g->map_size - off) return -1;
    if ((t != g->ten && t[-1].offset == t->offset) ||
        (t + 1 != g->ten + g->n_ten && bytes > t[1].offset - t->offset))
        return -1;
    *off_out = off;
    if (bytes_out) *bytes_out = (size_t)bytes;
    return 0;
}

int prism_gguf_open(prism_host *h, const char *path, prism_gguf **out) {
    *out = NULL;
    FILE *f = fopen(path, "rb");
    if (!f) { if (h) h->log(h, PRISM_LOG_ERROR, "gguf: cannot open %s", path); return -1; }

    struct stat stat0;
    long long fsize = (fstat(fileno(f), &stat0) == 0 && stat0.st_size > 0) ? stat0.st_size : 0;
    rd_t r = { .f = f, .fsize = fsize };
    uint32_t magic, version;
    uint64_t n_tensors, n_kv;
    if (rd_u32(&r, &magic) || rd_u32(&r, &version) || magic != PRISM_GGUF_MAGIC) {
        if (h) h->log(h, PRISM_LOG_ERROR, "gguf: %s: bad magic/version", path);
        fclose(f);
        return -1;
    }
    if (version < 1 || version > 3) {
        if (h) h->log(h, PRISM_LOG_ERROR, "gguf: %s: unsupported version %u", path, version);
        fclose(f);
        return -1;
    }
    r.v1 = version == 1;
    if (r.v1) {
        uint32_t t32, k32;
        if (rd_u32(&r, &t32) || rd_u32(&r, &k32)) {
            if (h) h->log(h, PRISM_LOG_ERROR, "gguf: %s: truncated v1 header", path);
            fclose(f);
            return -1;
        }
        n_tensors = t32;
        n_kv = k32;
    } else if (rd_u64(&r, &n_tensors) || rd_u64(&r, &n_kv)) {
        if (h) h->log(h, PRISM_LOG_ERROR, "gguf: %s: truncated header", path);
        fclose(f);
        return -1;
    }
    {
        uint64_t min_ten = r.v1 ? 24 : 32, min_kv = r.v1 ? 9 : 13;
        if (n_tensors > 10000000 || n_kv > 10000000 ||
            n_tensors > (uint64_t)fsize / min_ten || n_kv > (uint64_t)fsize / min_kv) {
            if (h) h->log(h, PRISM_LOG_ERROR, "gguf: %s: absurd counts (%llu tensors, %llu kv in %lld bytes)",
                          path, (unsigned long long)n_tensors, (unsigned long long)n_kv, fsize);
            fclose(f);
            return -1;
        }
    }

    prism_gguf *g = calloc(1, sizeof *g);
    if (!g) { fclose(f); return -1; }
    g->meta = calloc((size_t)n_kv + 1, sizeof(gmeta_t));
    g->ten = calloc((size_t)n_tensors + 1, sizeof(gtensor_t));
    if (!g->meta || !g->ten) { free(g->meta); free(g->ten); free(g); fclose(f); return -1; }

    for (uint64_t i = 0; i < n_kv && !r.err; i++) {
        char *key = NULL;
        if (rd_str(&r, &key)) break;
        uint32_t vt;
        if (rd_u32(&r, &vt)) { free(key); break; }

        gmeta_t *slot = NULL;
        if (g->n_meta < (int)n_kv &&
            (gguf_scalar_size((int)vt) > 0 || vt == 8 || vt == 9)) {
            slot = &g->meta[g->n_meta];
            slot->key = key;
            slot->arr_type = -1;
            slot->type = (int)vt;
        }
        rd_value(&r, (int)vt, slot, 0);
        if (r.err) { free(key); break; }
        if (slot) {
            slot->key = key;
            g->n_meta++;
        } else {
            free(key);
        }
    }

    for (uint64_t i = 0; i < n_tensors && !r.err; i++) {
        gtensor_t *t = &g->ten[g->n_ten];
        if (rd_str(&r, &t->name)) break;
        uint32_t nd;
        if (rd_u32(&r, &nd) || nd == 0 || nd > 4) { free(t->name); r.err = 1; break; }
        t->n_dims = (int)nd;
        for (uint32_t d = 0; d < nd; d++) {
            uint64_t dv;
            if (r.v1) {
                uint32_t d32;
                if (rd_u32(&r, &d32)) { r.err = 1; break; }
                dv = d32;
            } else if (rd_u64(&r, &dv)) { r.err = 1; break; }
            t->ne[d] = (long long)dv;
        }
        if (r.err) { free(t->name); break; }
        uint32_t ty;
        uint64_t off;
        if (rd_u32(&r, &ty) || rd_u64(&r, &off)) { free(t->name); break; }
        t->type = (int)ty;
        t->offset = off <= INT64_MAX ? (long long)off : -1;
        g->n_ten++;
    }
    if (r.err) {
        if (h) h->log(h, PRISM_LOG_ERROR, "gguf: %s: malformed (read error) after %d tensors", path, g->n_ten);
        else fprintf(stderr, "prism: gguf: %s: malformed (read error) after %d tensors\n", path, g->n_ten);
        fclose(f);
        prism_gguf_close(g);
        return -1;
    }

    long long align = 32;
    if (prism_gguf_get_i64(g, "general.alignment", &align) >= 0 &&
        align >= 8 && align <= (1LL << 31) && (align & (align - 1)) == 0)
        g->alignment = (size_t)align;
    long pos = ftell(f);
    if (pos < 0 || fsize <= 0 || (uint64_t)fsize > SIZE_MAX) {
        fclose(f);
        prism_gguf_close(g);
        return -1;
    }
    size_t padding = g->alignment ? (-(size_t)pos & (g->alignment - 1)) : 0;
    g->data_start = (size_t)pos + padding;
    g->map_size = (size_t)fsize;
    g->map = mmap(NULL, g->map_size, PROT_READ, MAP_PRIVATE, fileno(f), 0);
    fclose(f);
    if (g->map == MAP_FAILED) {
        g->map = NULL;
        if (h) h->log(h, PRISM_LOG_ERROR, "gguf: %s: mmap failed", path);
        prism_gguf_close(g);
        return -1;
    }
    g->v1 = r.v1;
    qsort(g->ten, (size_t)g->n_ten, sizeof(*g->ten), ten_offset_cmp);

    build_meta_ht(g);
    build_ten_ht(g);

    *out = g;
    return 0;
}

int prism_gguf_v1(const prism_gguf *g) { return g ? g->v1 : 0; }

static gmeta_t *meta_find(prism_gguf *g, const char *key) {
    if (!g || !key) return NULL;
    if (g->meta_ht) {
        unsigned h = str_hash(key) & (unsigned)(g->meta_ht_size - 1);
        for (ht_entry_t *e = g->meta_ht[h]; e; e = e->next)
            if (strcmp(e->key, key) == 0) return &g->meta[e->meta_idx];
        return NULL;
    }
    for (int i = 0; i < g->n_meta; i++)
        if (g->meta[i].key && strcmp(g->meta[i].key, key) == 0) return &g->meta[i];
    return NULL;
}

int prism_gguf_array(prism_gguf *g, const char *key, int *elem_type,
                     long long *count, const void **payload) {
    gmeta_t *m = meta_find(g, key);
    if (!m || m->arr_type < 0) return -1;

    if (m->arr_off < 0 || m->arr_end < m->arr_off) return -1;
    if ((unsigned long long)m->arr_end > (unsigned long long)g->map_size) return -1;

    int ssz = gguf_scalar_size(m->arr_type);
    if (ssz > 0 && (unsigned long long)m->arr_count >
        ((unsigned long long)g->map_size - (unsigned long long)m->arr_off) / (unsigned long long)ssz)
        return -1;
    if (elem_type) *elem_type = m->arr_type;
    if (count) *count = m->arr_count;
    if (payload) *payload = (const char *)g->map + m->arr_off;
    return 0;
}

const char *prism_gguf_str_at_v(const void *payload, long long idx, int *len, int v1_u32) {
    const char *p = payload;
    for (long long i = 0; i < idx; i++) {
        uint64_t n;
        if (v1_u32) { uint32_t n32; memcpy(&n32, p, 4); n = n32; }
        else memcpy(&n, p, 8);
        p += (v1_u32 ? 4 : 8) + n;
    }
    uint64_t n;
    if (v1_u32) { uint32_t n32; memcpy(&n32, p, 4); n = n32; }
    else memcpy(&n, p, 8);
    if (len) *len = (int)n;
    return p + (v1_u32 ? 4 : 8);
}

const char *prism_gguf_str_at(const void *payload, long long idx, int *len) {
    return prism_gguf_str_at_v(payload, idx, len, 0);
}

double prism_gguf_num_at(const void *payload, int elem_type, long long idx) {
    int sz = gguf_scalar_size(elem_type);
    if (sz <= 0 || idx < 0) return 0;
    const uint8_t *p = (const uint8_t *)payload + (size_t)idx * (size_t)sz;
    switch (elem_type) {
    case 4: { uint32_t v; memcpy(&v, p, 4); return v; }
    case 5: { int32_t v; memcpy(&v, p, 4); return v; }
    case 6: { float v; memcpy(&v, p, 4); return v; }
    default: return 0;
    }
}

int prism_gguf_get_i64(prism_gguf *g, const char *key, long long *out) {
    gmeta_t *m = meta_find(g, key);
    if (!m) return 1;
    switch (m->type) {
    case 10: if (m->value.i < 0) return -1; break;
    case 0: case 1: case 2: case 3: case 4: case 5: case 11: break;
    default: return -1;
    }
    *out = m->value.i;
    return 0;
}

int prism_gguf_get_bool(prism_gguf *g, const char *key, int *out) {
    gmeta_t *m = meta_find(g, key);
    if (!m) return 1;
    if (m->type != 7 || m->value.i > 1) return -1;
    *out = (int)m->value.i;
    return 0;
}

int prism_gguf_get_f64(prism_gguf *g, const char *key, double *out) {
    gmeta_t *m = meta_find(g, key);
    if (!m) return 1;
    if (m->type != 6 && m->type != 12) return -1;
    *out = m->value.f;
    return 0;
}

long long prism_gguf_i64(prism_gguf *g, const char *key, long long def) {
    long long value;
    return prism_gguf_get_i64(g, key, &value) == 0 ? value : def;
}

int prism_gguf_get_str(prism_gguf *g, const char *key, const char **out) {
    gmeta_t *m = meta_find(g, key);
    if (!m) return 1;
    if (m->type != 8) return -1;
    *out = m->s;
    return 0;
}

const char *prism_gguf_str(prism_gguf *g, const char *key, const char *def) {
    gmeta_t *m = meta_find(g, key);
    return (m && m->s) ? m->s : def;
}

static const gtensor_t *ten_find(prism_gguf *g, const char *name) {
    if (g->ten_ht) {
        int idx = ten_ht_lookup(g, name);
        return idx >= 0 ? &g->ten[idx] : NULL;
    }
    for (int i = 0; i < g->n_ten; i++)
        if (strcmp(g->ten[i].name, name) == 0) return &g->ten[i];
    return NULL;
}

int prism_gguf_tensor_count(const prism_gguf *g) { return g->n_ten; }

int prism_gguf_tensor_get(prism_gguf *g, const char *name, prism_gguf_tensor_info *out) {
    const gtensor_t *t = ten_find(g, name);
    if (!t) return 1;
    *out = (prism_gguf_tensor_info){ .type = t->type, .rank = t->n_dims };
    memcpy(out->ne, t->ne, sizeof(out->ne));
    size_t off;
    int rc = ten_view(g, t, &off, &out->bytes);
    if (rc == 0) out->data = (const char *)g->map + off;
    return rc;
}

int prism_gguf_tensor(prism_gguf *g, const char *name, const void **data,
                      int *type, long long *ne0, long long *ne1) {
    if (!g || !name || !data || !type || !ne0 || !ne1) return -1;
    prism_gguf_tensor_info t;
    int rc = prism_gguf_tensor_get(g, name, &t);
    if (rc != 0) return rc > 0 ? -1 : rc;
    *data = t.data;
    *type = t.type;
    *ne0 = t.ne[0];
    *ne1 = t.rank > 1 ? t.ne[1] : 1;
    return 0;
}

void prism_gguf_close(prism_gguf *g) {
    if (!g) return;
    if (g->map) munmap(g->map, g->map_size);
    for (int i = 0; i < g->n_meta; i++) { free(g->meta[i].key); free(g->meta[i].s); }
    for (int i = 0; i < g->n_ten; i++) free(g->ten[i].name);
    free_ht(g);
    free(g->meta);
    free(g->ten);
    free(g);
}
