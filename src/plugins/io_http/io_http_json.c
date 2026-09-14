#include "io_http_json.h"

#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#define JSON_MAX_DEPTH 64

typedef struct {
    char *buf;
    size_t len;
    size_t pos;
} Parser;

static int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void skip_ws(Parser *p) {
    while (p->pos < p->len && isspace((unsigned char)p->buf[p->pos]))
        p->pos++;
}

static char *parse_string(Parser *p) {
    if (p->pos >= p->len || p->buf[p->pos] != '"') return NULL;
    p->pos++;
    char *start = p->buf + p->pos;
    char *out = start;

    while (p->pos < p->len) {
        char c = p->buf[p->pos];
        if (c == '"') {
            *out = '\0';
            p->pos++;
            return start;
        }
        if (c == '\\') {
            p->pos++;
            if (p->pos >= p->len) return NULL;
            char esc = p->buf[p->pos];
            switch (esc) {
                case '"':  *out++ = '"'; break;
                case '\\': *out++ = '\\'; break;
                case '/':  *out++ = '/'; break;
                case 'n':  *out++ = '\n'; break;
                case 'r':  *out++ = '\r'; break;
                case 't':  *out++ = '\t'; break;
                case 'b':  *out++ = '\b'; break;
                case 'f':  *out++ = '\f'; break;
                case 'u': {

                    if (p->pos + 4 >= p->len) return NULL;
                    int d0 = hex_digit(p->buf[p->pos + 1]);
                    int d1 = hex_digit(p->buf[p->pos + 2]);
                    int d2 = hex_digit(p->buf[p->pos + 3]);
                    int d3 = hex_digit(p->buf[p->pos + 4]);
                    if (d0 < 0 || d1 < 0 || d2 < 0 || d3 < 0) return NULL;
                    unsigned cp = (unsigned)((d0 << 12) | (d1 << 8) | (d2 << 4) | d3);
                    p->pos += 4;

                    if (cp >= 0xD800 && cp <= 0xDBFF) {

                        if (p->pos + 6 >= p->len) return NULL;
                        if (p->buf[p->pos + 1] != '\\' || p->buf[p->pos + 2] != 'u')
                            return NULL;
                        int e0 = hex_digit(p->buf[p->pos + 3]);
                        int e1 = hex_digit(p->buf[p->pos + 4]);
                        int e2 = hex_digit(p->buf[p->pos + 5]);
                        int e3 = hex_digit(p->buf[p->pos + 6]);
                        if (e0 < 0 || e1 < 0 || e2 < 0 || e3 < 0) return NULL;
                        unsigned lo = (unsigned)((e0 << 12) | (e1 << 8) | (e2 << 4) | e3);
                        if (lo < 0xDC00 || lo > 0xDFFF) return NULL;
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        p->pos += 6;
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        return NULL;
                    }

                    if (cp < 0x80) {
                        *out++ = (char)cp;
                    } else if (cp < 0x800) {
                        *out++ = (char)(0xC0 | (cp >> 6));
                        *out++ = (char)(0x80 | (cp & 0x3F));
                    } else if (cp < 0x10000) {
                        *out++ = (char)(0xE0 | (cp >> 12));
                        *out++ = (char)(0x80 | ((cp >> 6) & 0x3F));
                        *out++ = (char)(0x80 | (cp & 0x3F));
                    } else {

                        *out++ = (char)(0xF0 | (cp >> 18));
                        *out++ = (char)(0x80 | ((cp >> 12) & 0x3F));
                        *out++ = (char)(0x80 | ((cp >> 6) & 0x3F));
                        *out++ = (char)(0x80 | (cp & 0x3F));
                    }
                    break;
                }
                default: return NULL;
            }
        } else if ((unsigned char)c < 0x20) {
            return NULL;
        } else {
            *out++ = c;
        }
        p->pos++;
    }
    return NULL;
}

static int parse_value(Parser *p, JsonValue *v, int depth);

static int object_grow(JsonValue *v) {
    if (v->object.count < v->object.cap) return 0;
    size_t new_cap = v->object.cap ? v->object.cap * 2 : 8;
    char **keys = realloc(v->object.keys, new_cap * sizeof(char *));
    if (keys) v->object.keys = keys;
    JsonValue *vals = realloc(v->object.values, new_cap * sizeof(JsonValue));
    if (vals) v->object.values = vals;
    if (!keys || !vals) return -1;
    v->object.cap = new_cap;
    return 0;
}

static int parse_object(Parser *p, JsonValue *v, int depth) {
    v->type = JSON_OBJECT;
    v->object.keys = NULL;
    v->object.values = NULL;
    v->object.count = 0;
    v->object.cap = 0;

    p->pos++;
    skip_ws(p);

    if (p->pos < p->len && p->buf[p->pos] == '}') {
        p->pos++;
        return 0;
    }

    for (;;) {
        skip_ws(p);
        if (p->pos >= p->len || p->buf[p->pos] != '"') goto fail;

        char *key = parse_string(p);
        if (!key) goto fail;

        skip_ws(p);
        if (p->pos >= p->len || p->buf[p->pos] != ':') goto fail;
        p->pos++;
        skip_ws(p);

        if (object_grow(v) != 0) goto fail;

        v->object.keys[v->object.count] = key;
        if (parse_value(p, &v->object.values[v->object.count], depth + 1) != 0)
            goto fail;
        v->object.count++;

        skip_ws(p);
        if (p->pos >= p->len) goto fail;
        if (p->buf[p->pos] == '}') { p->pos++; return 0; }
        if (p->buf[p->pos] != ',') goto fail;
        p->pos++;
    }

fail:

    json_free(v);
    return -1;
}

static int parse_array(Parser *p, JsonValue *v, int depth) {
    v->type = JSON_ARRAY;
    v->array.items = NULL;
    v->array.count = 0;
    v->array.cap = 0;

    p->pos++;
    skip_ws(p);

    if (p->pos < p->len && p->buf[p->pos] == ']') {
        p->pos++;
        return 0;
    }

    for (;;) {
        skip_ws(p);

        if (v->array.count >= v->array.cap) {
            size_t new_cap = v->array.cap ? v->array.cap * 2 : 8;
            JsonValue *items = realloc(v->array.items, new_cap * sizeof(JsonValue));
            if (!items) goto fail;
            v->array.items = items;
            v->array.cap = new_cap;
        }

        if (parse_value(p, &v->array.items[v->array.count], depth + 1) != 0)
            goto fail;
        v->array.count++;

        skip_ws(p);
        if (p->pos >= p->len) goto fail;
        if (p->buf[p->pos] == ']') { p->pos++; return 0; }
        if (p->buf[p->pos] != ',') goto fail;
        p->pos++;
    }

fail:
    json_free(v);
    return -1;
}

static int parse_number(Parser *p, JsonValue *v) {
    size_t start = p->pos;
    if (p->buf[p->pos] == '-') p->pos++;

    if (p->pos >= p->len || p->buf[p->pos] < '0' || p->buf[p->pos] > '9') return -1;
    while (p->pos < p->len && p->buf[p->pos] >= '0' && p->buf[p->pos] <= '9') p->pos++;

    if (p->pos < p->len && p->buf[p->pos] == '.') {
        p->pos++;
        if (p->pos >= p->len || p->buf[p->pos] < '0' || p->buf[p->pos] > '9') return -1;
        while (p->pos < p->len && p->buf[p->pos] >= '0' && p->buf[p->pos] <= '9') p->pos++;
    }

    if (p->pos < p->len && (p->buf[p->pos] == 'e' || p->buf[p->pos] == 'E')) {
        p->pos++;
        if (p->pos < p->len && (p->buf[p->pos] == '+' || p->buf[p->pos] == '-')) p->pos++;
        if (p->pos >= p->len || p->buf[p->pos] < '0' || p->buf[p->pos] > '9') return -1;
        while (p->pos < p->len && p->buf[p->pos] >= '0' && p->buf[p->pos] <= '9') p->pos++;
    }

    char saved = p->buf[p->pos];
    p->buf[p->pos] = '\0';
    v->number = strtod(p->buf + start, NULL);
    v->type = JSON_NUMBER;
    p->buf[p->pos] = saved;
    return 0;
}

static int parse_value(Parser *p, JsonValue *v, int depth) {

    v->type = JSON_NULL;

    if (depth > JSON_MAX_DEPTH) return -1;

    skip_ws(p);
    if (p->pos >= p->len) return -1;

    char c = p->buf[p->pos];

    if (c == '"') {
        char *s = parse_string(p);
        if (!s) return -1;
        v->type = JSON_STRING;
        v->string.data = s;
        v->string.len = strlen(s);
        return 0;
    }

    if (c == '{') return parse_object(p, v, depth);
    if (c == '[') return parse_array(p, v, depth);

    if (c == '-' || (c >= '0' && c <= '9')) return parse_number(p, v);

    if (strncmp(p->buf + p->pos, "true", 4) == 0) {
        v->type = JSON_BOOL;
        v->boolean = 1;
        p->pos += 4;
        return 0;
    }
    if (strncmp(p->buf + p->pos, "false", 5) == 0) {
        v->type = JSON_BOOL;
        v->boolean = 0;
        p->pos += 5;
        return 0;
    }
    if (strncmp(p->buf + p->pos, "null", 4) == 0) {
        v->type = JSON_NULL;
        p->pos += 4;
        return 0;
    }

    return -1;
}

int json_parse(char *buf, size_t len, JsonValue *out) {
    Parser p = { .buf = buf, .len = len, .pos = 0 };
    memset(out, 0, sizeof(*out));
    int rc = parse_value(&p, out, 0);
    if (rc != 0) {
        json_free(out);
        return -1;
    }
    skip_ws(&p);
    if (p.pos != p.len) {
        json_free(out);
        return -1;
    }
    return 0;
}

void json_free(JsonValue *v) {
    if (!v) return;

    if (v->type == JSON_OBJECT) {
        for (size_t i = 0; i < v->object.count; i++) {
            json_free(&v->object.values[i]);
        }
        free(v->object.keys);
        free(v->object.values);
    } else if (v->type == JSON_ARRAY) {
        for (size_t i = 0; i < v->array.count; i++) {
            json_free(&v->array.items[i]);
        }
        free(v->array.items);
    }

    memset(v, 0, sizeof(*v));
}

const char *json_get_string(const JsonValue *obj, const char *key, const char *def) {
    if (!obj || obj->type != JSON_OBJECT) return def;
    for (size_t i = 0; i < obj->object.count; i++) {
        if (strcmp(obj->object.keys[i], key) == 0) {
            const JsonValue *val = &obj->object.values[i];
            if (val->type == JSON_STRING) return val->string.data;
            return def;
        }
    }
    return def;
}

double json_get_number(const JsonValue *obj, const char *key, double def) {
    if (!obj || obj->type != JSON_OBJECT) return def;
    for (size_t i = 0; i < obj->object.count; i++) {
        if (strcmp(obj->object.keys[i], key) == 0) {
            const JsonValue *val = &obj->object.values[i];
            if (val->type == JSON_NUMBER) return val->number;
            return def;
        }
    }
    return def;
}

int json_get_bool(const JsonValue *obj, const char *key, int def) {
    if (!obj || obj->type != JSON_OBJECT) return def;
    for (size_t i = 0; i < obj->object.count; i++) {
        if (strcmp(obj->object.keys[i], key) == 0) {
            const JsonValue *val = &obj->object.values[i];
            if (val->type == JSON_BOOL) return val->boolean;
            return def;
        }
    }
    return def;
}

const JsonValue *json_get_object(const JsonValue *obj, const char *key) {
    if (!obj || obj->type != JSON_OBJECT) return NULL;
    for (size_t i = 0; i < obj->object.count; i++) {
        if (strcmp(obj->object.keys[i], key) == 0) {
            const JsonValue *val = &obj->object.values[i];
            return (val->type == JSON_OBJECT || val->type == JSON_ARRAY) ? val : NULL;
        }
    }
    return NULL;
}

const JsonValue *json_get_array(const JsonValue *obj, const char *key) {
    if (!obj || obj->type != JSON_OBJECT) return NULL;
    for (size_t i = 0; i < obj->object.count; i++) {
        if (strcmp(obj->object.keys[i], key) == 0) {
            const JsonValue *val = &obj->object.values[i];
            return (val->type == JSON_ARRAY) ? val : NULL;
        }
    }
    return NULL;
}

size_t json_array_len(const JsonValue *arr) {
    if (!arr || arr->type != JSON_ARRAY) return 0;
    return arr->array.count;
}

const char *json_array_string(const JsonValue *arr, size_t idx, const char *def) {
    if (!arr || arr->type != JSON_ARRAY || idx >= arr->array.count) return def;
    const JsonValue *item = &arr->array.items[idx];
    return (item->type == JSON_STRING) ? item->string.data : def;
}

double json_array_number(const JsonValue *arr, size_t idx, double def) {
    if (!arr || arr->type != JSON_ARRAY || idx >= arr->array.count) return def;
    const JsonValue *item = &arr->array.items[idx];
    return (item->type == JSON_NUMBER) ? item->number : def;
}

const JsonValue *json_array_item(const JsonValue *arr, size_t idx) {
    if (!arr || arr->type != JSON_ARRAY || idx >= arr->array.count) return NULL;
    return &arr->array.items[idx];
}
