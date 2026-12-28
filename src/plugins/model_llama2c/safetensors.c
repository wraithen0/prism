#define _GNU_SOURCE
#include "dense.h"
#include "prism_json.h"

#include <fcntl.h>
#include <float.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct { size_t start, end; } Span;
typedef struct {
    const JsonValue *header;
    const uint8_t *data;
    size_t size, used;
    Span *spans;
    const char *error;
    char name[128];
} Reader;

static const JsonValue *field(const JsonValue *obj, const char *key) {
    for (size_t i = 0; i < obj->object.count; i++)
        if (!strcmp(obj->object.keys[i], key)) return &obj->object.values[i];
    return NULL;
}

static int unique_object(const JsonValue *obj) {
    if (obj->type != JSON_OBJECT) return 0;
    for (size_t i = 0; i < obj->object.count; i++)
        for (size_t j = 0; j < i; j++)
            if (!strcmp(obj->object.keys[i], obj->object.keys[j])) return 0;
    return 1;
}

static int dimension(const JsonValue *cfg, const char *name, int fallback) {
    if (!field(cfg, name)) return fallback;
    double x = json_get_number(cfg, name, 0);
    return x >= 1 && x <= INT_MAX && (int)x == x ? (int)x : 0;
}

static int enabled(const JsonValue *cfg, const char *key) {
    const JsonValue *v = field(cfg, key);
    return v && v->type != JSON_NULL && (v->type != JSON_BOOL || v->boolean);
}

static int config(Model *m, const JsonValue *cfg) {
    if (!unique_object(cfg) || strcmp(json_get_string(cfg, "model_type", ""), "llama") ||
        (field(cfg, "hidden_act") && strcmp(json_get_string(cfg, "hidden_act", ""), "silu")) ||
        (field(cfg, "tie_word_embeddings") && field(cfg, "tie_word_embeddings")->type != JSON_BOOL) ||
        enabled(cfg, "attention_bias") ||
        enabled(cfg, "mlp_bias") || enabled(cfg, "sliding_window") || enabled(cfg, "rope_scaling") ||
        enabled(cfg, "quantization_config")) return -1;
    m->dim = dimension(cfg, "hidden_size", 0);
    m->hidden = dimension(cfg, "intermediate_size", 0);
    m->n_layers = dimension(cfg, "num_hidden_layers", 0);
    m->n_heads = dimension(cfg, "num_attention_heads", 0);
    m->n_kv = dimension(cfg, "num_key_value_heads", m->n_heads);
    m->seq_len = dimension(cfg, "max_position_embeddings", 0);
    m->vocab = dimension(cfg, "vocab_size", 0);
    if (!m->dim || !m->hidden || !m->n_layers || !m->n_heads || !m->n_kv || !m->seq_len || !m->vocab ||
        m->n_heads % m->n_kv || m->dim % m->n_heads) return -1;
    m->head_size = m->dim / m->n_heads;
    if (m->head_size % 2 || dimension(cfg, "head_dim", m->head_size) != m->head_size ||
        json_get_number(cfg, "partial_rotary_factor", 1) != 1) return -1;
    m->kv_dim = m->n_kv * m->head_size;
    m->kv_mul = m->n_heads / m->n_kv;
    const JsonValue *rope = field(cfg, "rope_parameters");
    if (rope && rope->type != JSON_NULL) {
        if (!unique_object(rope) || strcmp(json_get_string(rope, "rope_type", ""), "default") ||
            json_get_number(rope, "partial_rotary_factor", 1) != 1) return -1;
    } else rope = cfg;
    double theta = field(rope, "rope_theta") ? json_get_number(rope, "rope_theta", 0) : 10000;
    double eps = field(cfg, "rms_norm_eps") ? json_get_number(cfg, "rms_norm_eps", 0) : 1e-6;
    if (!(theta >= FLT_MIN && theta <= FLT_MAX && eps >= FLT_MIN && eps <= FLT_MAX)) return -1;
    m->rope_base = (float)theta;
    m->rms_epsilon = (float)eps;
    return 0;
}

static int read_config(Model *m, const char *path, int *tied) {
    const char *base = strrchr(path, '/');
    size_t prefix = base ? (size_t)(base + 1 - path) : 0;
    char *name = malloc(prefix + sizeof("config.json"));
    if (!name) return -1;
    memcpy(name, path, prefix);
    memcpy(name + prefix, "config.json", sizeof("config.json"));
    FILE *f = fopen(name, "rb");
    free(name);
    if (!f) return -1;
    struct stat st;
    int rc = -1;
    if (!fstat(fileno(f), &st) && st.st_size > 0 && st.st_size <= 1024 * 1024) {
        size_t len = (size_t)st.st_size;
        char *buf = calloc(len + 1, 1);
        JsonValue cfg = {0};
        if (buf && fread(buf, 1, len, f) == len && !strstr(buf, "\\u0000") &&
            !json_parse(buf, len, &cfg) && !config(m, &cfg)) {
            *tied = json_get_bool(&cfg, "tie_word_embeddings", 0);
            rc = 0;
        }
        json_free(&cfg);
        free(buf);
    }
    fclose(f);
    return rc;
}

static void unpack(float *dst, const uint8_t *src, int n, int type) {
    if (type == PRISM_GGUF_T_F32) {
        memcpy(dst, src, (size_t)n * sizeof(float));
        return;
    }
    for (int i = 0; i < n; i++) {
        uint16_t h;
        memcpy(&h, src + (size_t)i * 2, 2);
        if (type == PRISM_GGUF_T_F16) dst[i] = prism_f16_to_f32(h);
        else {
            uint32_t bits = (uint32_t)h << 16;
            memcpy(dst + i, &bits, 4);
        }
    }
}

static int tensor(Reader *r, int layer, const char *name, int rows, int cols,
                  int head, Matrix *matrix, float *norm) {
    if (layer < 0) snprintf(r->name, sizeof r->name, "%s.weight", name);
    else snprintf(r->name, sizeof r->name, "model.layers.%d.%s.weight", layer, name);
    const JsonValue *obj = json_get_object(r->header, r->name);
    if (!obj || !unique_object(obj) || obj->object.count != 3) return -1;
    const JsonValue *shape = json_get_array(obj, "shape");
    const JsonValue *offsets = json_get_array(obj, "data_offsets");
    if (json_array_len(shape) != (norm ? 1u : 2u) || json_array_number(shape, 0, -1) != (norm ? cols : rows) ||
        (!norm && json_array_number(shape, 1, -1) != cols) || json_array_len(offsets) != 2) return -1;
    const char *dtype = json_get_string(obj, "dtype", "");
    int type;
    if (!strcmp(dtype, "F32")) type = PRISM_GGUF_T_F32;
    else if (!strcmp(dtype, "F16")) type = PRISM_GGUF_T_F16;
    else if (!strcmp(dtype, "BF16")) type = PRISM_GGUF_T_BF16;
    else return -1;
    size_t cells = (size_t)rows * cols, bytes = type == PRISM_GGUF_T_F32 ? 4 : 2;
    double a = json_array_number(offsets, 0, -1), b = json_array_number(offsets, 1, -1);
    if (!(a >= 0 && a < b && b <= r->size) || a != (size_t)a || b != (size_t)b ||
        cells > PTRDIFF_MAX / sizeof(float) || (size_t)b - (size_t)a != cells * bytes) return -1;
    r->spans[r->used++] = (Span){(size_t)a, (size_t)b};
    const uint8_t *src = r->data + (size_t)a;
    if (norm) {
        unpack(norm, src, cols, type);
        return 0;
    }
    if (!head && type == PRISM_GGUF_T_F32 && (uintptr_t)src % sizeof(float) == 0) {
        matrix->data = (const float *)src;
        return 0;
    }
    matrix->converted = malloc(cells * sizeof(float));
    if (!matrix->converted) return -1;
    matrix->data = matrix->converted;
    for (int i = 0; i < rows; i++) {
        /* Hugging Face splits rotary pairs across half-heads; Prism expects adjacent pairs. */
        int from = head ? i - i % head + (i % head) / 2 + (i % 2) * (head / 2) : i;
        unpack(matrix->converted + (size_t)i * cols, src + (size_t)from * cols * bytes, cols, type);
    }
    return 0;
}

static int span_order(const void *a, const void *b) {
    size_t x = ((const Span *)a)->start, y = ((const Span *)b)->start;
    return (x > y) - (x < y);
}

static int weights(Model *m, Reader *r, int tied) {
    const JsonValue *header = r->header;
    size_t count = 2 + 9 * (size_t)m->n_layers + !tied;
    if (header->type != JSON_OBJECT) return -1;
    const JsonValue *meta = field(header, "__metadata__");
    if (header->object.count != count + !!meta) return -1;
    if (meta) {
        if (!unique_object(meta)) return -1;
        for (size_t i = 0; i < meta->object.count; i++)
            if (meta->object.values[i].type != JSON_STRING) return -1;
    }
    int dim = m->dim, hidden = m->hidden;
    size_t norms = (2 * (size_t)m->n_layers + 1) * dim;
    if (norms > r->size / 2 || norms > PTRDIFF_MAX / sizeof(float)) return -1;
    r->spans = calloc(count, sizeof(Span));
    m->layers = calloc(m->n_layers, sizeof(DenseLayer));
    m->norms = malloc(norms * sizeof(float));
    if (!r->spans || !m->layers || !m->norms) return -1;
    if (tensor(r, -1, "model.norm", 1, dim, 0, NULL, m->norms) ||
        tensor(r, -1, "model.embed_tokens", m->vocab, dim, 0, &m->embedding, NULL) ||
        (!tied && tensor(r, -1, "lm_head", m->vocab, dim, 0, &m->output, NULL))) return -1;
    m->w.rms_final = m->norms;
    m->w.tok_emb = m->embedding.data;
    m->w.wcls = tied ? m->w.tok_emb : m->output.data;
    static const char *const names[] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
        "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj", "mlp.up_proj"};
    const int rows[] = {dim, m->kv_dim, m->kv_dim, dim, hidden, dim, hidden};
    for (int l = 0; l < m->n_layers; l++) {
        DenseLayer *layer = &m->layers[l];
        float *norm = m->norms + (2 * (size_t)l + 1) * dim;
        if (tensor(r, l, "input_layernorm", 1, dim, 0, NULL, norm) ||
            tensor(r, l, "post_attention_layernorm", 1, dim, 0, NULL, norm + dim)) return -1;
        layer->attn_norm = norm;
        layer->ffn_norm = norm + dim;
        for (int i = 0; i < LAYER_MATRICES; i++) {
            int cols = i == PDT_W2 - PDT_WQ ? hidden : dim;
            if (tensor(r, l, names[i], rows[i], cols, i < 2 ? m->head_size : 0, &layer->matrix[i], NULL)) return -1;
        }
    }
    r->error = "overlapping, missing or trailing data";
    qsort(r->spans, count, sizeof(Span), span_order);
    size_t next = 0;
    for (size_t i = 0; i < count; i++) {
        if (r->spans[i].start != next) return -1;
        next = r->spans[i].end;
    }
    return next == r->size ? 0 : -1;
}

int load_safetensors(Model *m, const char *path) {
    int tied = 0, rc = -1;
    Reader r = {.error = "missing or unsupported dense Llama config.json"};
    JsonValue header = {0};
    char *buf = NULL;
    if (read_config(m, path, &tied)) goto done;
    r.error = "invalid file or header";
    int fd = open(path, O_RDONLY);
    if (fd < 0) goto done;
    struct stat st;
    if (!fstat(fd, &st) && st.st_size > 8 && st.st_size <= PTRDIFF_MAX) {
        m->map_size = (size_t)st.st_size;
        m->map = mmap(NULL, m->map_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m->map == MAP_FAILED) m->map = NULL;
    }
    close(fd);
    if (!m->map) goto done;
    uint64_t len;
    memcpy(&len, m->map, 8);
    const uint8_t *json = (const uint8_t *)m->map + 8;
    if (!len || len > m->map_size - 8 || len > 100000000 || json[0] != '{') goto done;
    buf = malloc(len + 1);
    if (!buf) goto done;
    memcpy(buf, json, len);
    buf[len] = 0;
    if (strstr(buf, "\\u0000") || json_parse(buf, len, &header)) goto done;
    r.header = &header;
    r.data = json + len;
    r.size = m->map_size - 8 - len;
    r.error = "missing, extra or invalid tensor";
    rc = weights(m, &r, tied);
done:
    if (rc) m->host->log(m->host, PRISM_LOG_ERROR, "model: Safetensors %s: %s %s", path, r.error, r.name);
    free(r.spans);
    json_free(&header);
    free(buf);
    return rc;
}
