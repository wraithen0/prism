#ifndef IO_HTTP_JSON_H
#define IO_HTTP_JSON_H

#include <stddef.h>

typedef enum {
    JSON_NULL = 0,
    JSON_BOOL,
    JSON_NUMBER,
    JSON_STRING,
    JSON_OBJECT,
    JSON_ARRAY
} JsonType;

typedef struct JsonValue {
    JsonType type;
    union {
        int boolean;
        double number;
        struct { char *data; size_t len; } string;
        struct { struct JsonValue *items; size_t count; size_t cap; } array;
        struct { char **keys; struct JsonValue *values; size_t count; size_t cap; } object;
    };
} JsonValue;

int json_parse(char *buf, size_t len, JsonValue *out);

void json_free(JsonValue *v);

const char *json_get_string(const JsonValue *obj, const char *key, const char *def);
double json_get_number(const JsonValue *obj, const char *key, double def);
int json_get_bool(const JsonValue *obj, const char *key, int def);
const JsonValue *json_get_object(const JsonValue *obj, const char *key);
const JsonValue *json_get_array(const JsonValue *obj, const char *key);

size_t json_array_len(const JsonValue *arr);
const char *json_array_string(const JsonValue *arr, size_t idx, const char *def);
double json_array_number(const JsonValue *arr, size_t idx, double def);
const JsonValue *json_array_item(const JsonValue *arr, size_t idx);

#endif
