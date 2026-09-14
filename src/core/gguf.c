#define _GNU_SOURCE
#include "prism/prism.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct { char *key; long long i; char *s;
                 int arr_type; long long arr_count, arr_off, arr_end; } gmeta_t;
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
    prism_host *host;
    void *map;
    size_t map_size;
    gmeta_t *meta;
    int n_meta;
    gtensor_t *ten;
    int n_ten;
    size_t data_start;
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

typedef struct { FILE *f; prism_host *h; const char *path; int err; int v1;
                 long long fsize; } rd_t;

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
    char *s = malloc((size_t)len + 1);
    if (!s || (len && rd_bytes(r, s, (size_t)len))) { free(s); r->err = 1; return -1; }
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
    if (type == 8) {
        char *s = NULL;
        if (rd_str(r, &s)) return -1;
        if (slot) { slot->s = s; }
        else free(s);
        return 0;
    }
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
            if (cur < 0 || (unsigned long long)cur >= (unsigned long long)r->fsize ||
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
        case 0: slot->i = *(uint8_t *)buf; break;
        case 1: slot->i = *(int8_t *)buf; break;
        case 2: { uint16_t v; memcpy(&v, buf, 2); slot->i = v; } break;
        case 3: { int16_t v; memcpy(&v, buf, 2); slot->i = v; } break;
        case 4: { uint32_t v; memcpy(&v, buf, 4); slot->i = v; } break;
        case 5: { int32_t v; memcpy(&v, buf, 4); slot->i = v; } break;
        case 6: { float v; memcpy(&v, buf, 4); slot->i = (long long)v; } break;
        case 7: slot->i = buf[0]; break;
        case 10: { uint64_t v; memcpy(&v, buf, 8); slot->i = (long long)v; } break;
        case 11: { int64_t v; memcpy(&v, buf, 8); slot->i = v; } break;
        case 12: { double v; memcpy(&v, buf, 8); slot->i = (long long)v; } break;
        }
    }
    return 0;
}

#define PRISM_GGUF_MAX_DIM ((long long)1 << 31)

long long prism_gguf_tensor_bytes(int type, long long nelem) {
    if (nelem < 0) return -1;
    switch (type) {
    case PRISM_GGUF_T_F32: return nelem * 4;
    case PRISM_GGUF_T_F16: return nelem * 2;
    case PRISM_GGUF_T_BF16: return nelem * 2;
    case PRISM_GGUF_T_Q6_K: if (nelem % 256) return -1; return nelem / 256 * 210;
    case PRISM_GGUF_T_Q8_0:
    case PRISM_GGUF_T_Q4_0:
        if (nelem % 32) return -1;
        return nelem / 32 * (type == PRISM_GGUF_T_Q8_0 ? 34 : 18);
    default: return -1;
    }
}

static long long ten_nelem(const gtensor_t *t) {
    long long nelem = 1;
    for (int d = 0; d < t->n_dims; d++) {
        if (t->ne[d] < 1 || t->ne[d] > PRISM_GGUF_MAX_DIM) return -1;
        if (__builtin_mul_overflow(nelem, t->ne[d], &nelem)) return -1;
    }
    return nelem;
}

static long long ten_abs_off(const prism_gguf *g, const gtensor_t *t) {
    if (t->offset < 0) return -1;
    unsigned long long off = (unsigned long long)g->data_start + (unsigned long long)t->offset;
    if (off > (unsigned long long)g->map_size) return -1;
    return (long long)off;
}

static int ten_bytes(int type, long long nelem, long long *out) {
    long long b;
    switch (type) {
    case PRISM_GGUF_T_F32: if (__builtin_mul_overflow(nelem, (long long)4, &b)) return -1; break;
    case PRISM_GGUF_T_F16:
    case PRISM_GGUF_T_BF16: if (__builtin_mul_overflow(nelem, (long long)2, &b)) return -1; break;
    case PRISM_GGUF_T_Q6_K:
        if (nelem % 256) return -1;
        if (__builtin_mul_overflow(nelem / 256, (long long)210, &b)) return -1;
        break;
    case PRISM_GGUF_T_Q8_0:
    case PRISM_GGUF_T_Q4_0:
        if (nelem % 32) return -1;
        if (__builtin_mul_overflow(nelem / 32,
                (long long)(type == PRISM_GGUF_T_Q8_0 ? 34 : 18), &b)) return -1;
        break;
    default: return -1;
    }
    *out = b;
    return 0;
}

static int ten_view(const prism_gguf *g, const gtensor_t *t, size_t *off_out, long long *bytes_out) {
    long long nelem = ten_nelem(t);
    if (nelem < 0) return -1;
    long long bytes;
    if (ten_bytes(t->type, nelem, &bytes) || bytes <= 0) return -2;
    long long off = ten_abs_off(g, t);
    if (off < 0) return -1;

    if ((unsigned long long)bytes > (unsigned long long)g->map_size - (unsigned long long)off)
        return -1;
    if (off_out) *off_out = (size_t)off;
    if (bytes_out) *bytes_out = bytes;
    return 0;
}

int prism_gguf_open(prism_host *h, const char *path, prism_gguf **out) {
    *out = NULL;
    FILE *f = fopen(path, "rb");
    if (!f) { if (h) h->log(h, PRISM_LOG_ERROR, "gguf: cannot open %s", path); return -1; }

    struct stat stat0;
    long long fsize = (fstat(fileno(f), &stat0) == 0 && stat0.st_size > 0) ? stat0.st_size : 0;
    rd_t r = { f, h, path, 0, 0, fsize };
    uint32_t magic, version;
    uint64_t n_tensors, n_kv;
    if (rd_u32(&r, &magic) || rd_u32(&r, &version)) {
        if (h) h->log(h, PRISM_LOG_ERROR, "gguf: %s: bad magic/version", path);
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
    if (version > 3) {
        if (h) h->log(h, PRISM_LOG_ERROR, "gguf: %s: unsupported version %u", path, version);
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
    g->host = h;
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
        if (rd_u32(&r, &nd) || nd == 0 || nd > 4) { r.err = 1; break; }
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
        if (r.err) break;
        uint32_t ty;
        uint64_t off;
        if (rd_u32(&r, &ty) || rd_u64(&r, &off)) { r.err = 1; break; }
        t->type = (int)ty;
        t->offset = (long long)off;
        g->n_ten++;
    }
    if (r.err) {
        if (h) h->log(h, PRISM_LOG_ERROR, "gguf: %s: malformed (read error) after %d tensors", path, g->n_ten);
        else fprintf(stderr, "prism: gguf: %s: malformed (read error) after %d tensors\n", path, g->n_ten);
        fclose(f);
        prism_gguf_close(g);
        return -1;
    }

    long long align = prism_gguf_i64(g, "general.alignment", 32);

    if (align < 8 || align > (1LL << 31)) align = 32;
    long pos = ftell(f);
    fclose(f);
    if (pos < 0) { prism_gguf_close(g); return -1; }
    g->data_start = (size_t)((pos + align - 1) / align * align);

    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) {
        if (h) h->log(h, PRISM_LOG_ERROR, "gguf: cannot open %s for mmap", path);
        if (fd >= 0) close(fd);
        prism_gguf_close(g);
        return -1;
    }
    g->map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (g->map == MAP_FAILED) {
        g->map = NULL;
        if (h) h->log(h, PRISM_LOG_ERROR, "gguf: mmap failed");
        prism_gguf_close(g);
        return -1;
    }
    g->map_size = (size_t)st.st_size;
    g->v1 = r.v1;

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

long long prism_gguf_i64(prism_gguf *g, const char *key, long long def) {
    gmeta_t *m = meta_find(g, key);
    return (m && m->arr_type < 0) ? m->i : def;
}

const char *prism_gguf_str(prism_gguf *g, const char *key, const char *def) {
    gmeta_t *m = meta_find(g, key);
    return (m && m->s) ? m->s : def;
}

int prism_gguf_tensor(prism_gguf *g, const char *name, const void **data,
                      int *type, long long *ne0, long long *ne1) {
    if (!g || !name || !data || !type || !ne0 || !ne1) return -1;

    if (g->ten_ht) {
        int idx = ten_ht_lookup(g, name);
        if (idx < 0) return -1;
        gtensor_t *t = &g->ten[idx];
        size_t off;
        int rc = ten_view(g, t, &off, NULL);
        if (rc) return rc;
        *data = (const char *)g->map + off;
        *type = t->type;
        *ne0 = t->ne[0];
        *ne1 = t->n_dims > 1 ? t->ne[1] : 1;
        return 0;
    }

    for (int i = 0; i < g->n_ten; i++) {
        gtensor_t *t = &g->ten[i];
        if (!t->name || strcmp(t->name, name) != 0) continue;
        size_t off;
        int rc = ten_view(g, t, &off, NULL);
        if (rc) return rc;
        *data = (const char *)g->map + off;
        *type = t->type;
        *ne0 = t->ne[0];
        *ne1 = t->n_dims > 1 ? t->ne[1] : 1;
        return 0;
    }
    return -1;
}

static int dt_from_gguf(int t) {
    switch (t) {
    case PRISM_GGUF_T_F32: return 0;
    case PRISM_GGUF_T_Q8_0: return 1;
    case PRISM_GGUF_T_Q4_0: return 2;
    case PRISM_GGUF_T_F16: return 3;
    default: return -1;
    }
}

int prism_gguf_weights_precompute(prism_gguf *g, prism_gguf_weights *w, int n_layers) {
    w->n_layers = n_layers;
    w->pointers = calloc((size_t)n_layers * 7, sizeof(float*));
    w->dtypes = calloc((size_t)n_layers * 7, sizeof(uint8_t));
    if (!w->pointers || !w->dtypes) return -1;

    for (int i = 0; i < g->n_ten; i++) {
        gtensor_t *t = &g->ten[i];
        int layer = -1;
        if (sscanf(t->name, "blk.%d.", &layer) != 1 || layer < 0 || layer >= n_layers) continue;
        const char *type = strchr(t->name, '.');
        if (!type) continue;
        type++;
        type = strchr(type, '.');
        if (!type) continue;
        type++;

        int wtype = -1;
        if (strcmp(type, "attn_q.weight") == 0) wtype = 0;
        else if (strcmp(type, "attn_k.weight") == 0) wtype = 1;
        else if (strcmp(type, "attn_v.weight") == 0) wtype = 2;
        else if (strcmp(type, "attn_output.weight") == 0) wtype = 3;
        else if (strcmp(type, "ffn_gate.weight") == 0) wtype = 4;
        else if (strcmp(type, "ffn_down.weight") == 0) wtype = 5;
        else if (strcmp(type, "ffn_up.weight") == 0) wtype = 6;

        if (wtype >= 0) {

            size_t off;
            if (ten_view(g, t, &off, NULL) == 0) {
                w->pointers[layer * 7 + wtype] = (const float *)((const char *)g->map + off);
                w->dtypes[layer * 7 + wtype] = (uint8_t)dt_from_gguf(t->type);
            }
        }
    }
    return 0;
}

void prism_gguf_weights_free(prism_gguf_weights *w) {
    free(w->pointers);
    free(w->dtypes);
    w->pointers = NULL;
    w->dtypes = NULL;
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
