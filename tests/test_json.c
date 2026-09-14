#include "../src/plugins/io_http/io_http_json.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int test_count = 0;
static int pass_count = 0;

#define TEST(name) do { test_count++; printf("  %s: ", name); } while(0)
#define PASS() do { pass_count++; printf("OK\n"); } while(0)
#define FAIL(msg) do { printf("FAIL: %s\n", msg); } while(0)

static void test_basic_types(void) {
    JsonValue v;
    char buf[256];

    strcpy(buf, "\"hello\"");
    TEST("string parse");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_STRING &&
        strcmp(v.string.data, "hello") == 0) {
        PASS();
    } else {
        FAIL("string parse");
    }
    json_free(&v);

    strcpy(buf, "42");
    TEST("integer parse");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_NUMBER &&
        v.number == 42.0) {
        PASS();
    } else {
        FAIL("integer parse");
    }

    strcpy(buf, "3.14");
    TEST("float parse");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_NUMBER &&
        v.number > 3.13 && v.number < 3.15) {
        PASS();
    } else {
        FAIL("float parse");
    }

    strcpy(buf, "-17.5");
    TEST("negative parse");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_NUMBER &&
        v.number == -17.5) {
        PASS();
    } else {
        FAIL("negative parse");
    }

    strcpy(buf, "1.5e3");
    TEST("scientific parse");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_NUMBER &&
        v.number == 1500.0) {
        PASS();
    } else {
        FAIL("scientific parse");
    }

    strcpy(buf, "true");
    TEST("true parse");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_BOOL &&
        v.boolean == 1) {
        PASS();
    } else {
        FAIL("true parse");
    }

    strcpy(buf, "false");
    TEST("false parse");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_BOOL &&
        v.boolean == 0) {
        PASS();
    } else {
        FAIL("false parse");
    }

    strcpy(buf, "null");
    TEST("null parse");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_NULL) {
        PASS();
    } else {
        FAIL("null parse");
    }
}

static void test_objects(void) {
    JsonValue v;
    char buf[1024];

    strcpy(buf, "{}");
    TEST("empty object");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_OBJECT &&
        v.object.count == 0) {
        PASS();
    } else {
        FAIL("empty object");
    }
    json_free(&v);

    strcpy(buf, "{\"name\":\"test\",\"value\":42}");
    TEST("simple object");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_OBJECT &&
        v.object.count == 2) {
        const char *name = json_get_string(&v, "name", NULL);
        double val = json_get_number(&v, "value", 0);
        if (name && strcmp(name, "test") == 0 && val == 42.0) {
            PASS();
        } else {
            FAIL("values");
        }
    } else {
        FAIL("parse");
    }
    json_free(&v);

    strcpy(buf, "{\"a\":1}");
    TEST("missing key default");
    if (json_parse(buf, strlen(buf), &v) == 0) {
        const char *s = json_get_string(&v, "missing", "default");
        double n = json_get_number(&v, "missing", 99.0);
        int b = json_get_bool(&v, "missing", 1);
        if (strcmp(s, "default") == 0 && n == 99.0 && b == 1) {
            PASS();
        } else {
            FAIL("defaults");
        }
    } else {
        FAIL("parse");
    }
    json_free(&v);

    strcpy(buf, "  {  \"key\"  :  \"value\"  }  ");
    TEST("whitespace");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_OBJECT) {
        const char *s = json_get_string(&v, "key", NULL);
        if (s && strcmp(s, "value") == 0) {
            PASS();
        } else {
            FAIL("value");
        }
    } else {
        FAIL("parse");
    }
    json_free(&v);
}

static void test_arrays(void) {
    JsonValue v;
    char buf[1024];

    strcpy(buf, "[]");
    TEST("empty array");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_ARRAY &&
        v.array.count == 0) {
        PASS();
    } else {
        FAIL("empty array");
    }
    json_free(&v);

    strcpy(buf, "[1,2,3]");
    TEST("number array");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_ARRAY &&
        v.array.count == 3) {
        double a = json_array_number(&v, 0, 0);
        double b = json_array_number(&v, 1, 0);
        double c = json_array_number(&v, 2, 0);
        if (a == 1.0 && b == 2.0 && c == 3.0) {
            PASS();
        } else {
            FAIL("values");
        }
    } else {
        FAIL("parse");
    }
    json_free(&v);

    strcpy(buf, "[\"hello\",42,true,null]");
    TEST("mixed array");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_ARRAY &&
        v.array.count == 4) {
        const char *s = json_array_string(&v, 0, NULL);
        double n = json_array_number(&v, 1, 0);
        const JsonValue *b = json_array_item(&v, 2);
        const JsonValue *nl = json_array_item(&v, 3);
        if (s && strcmp(s, "hello") == 0 && n == 42.0 &&
            b && b->type == JSON_BOOL && nl && nl->type == JSON_NULL) {
            PASS();
        } else {
            FAIL("types");
        }
    } else {
        FAIL("parse");
    }
    json_free(&v);

    strcpy(buf, "[1,2]");
    TEST("out of bounds");
    if (json_parse(buf, strlen(buf), &v) == 0) {
        double d = json_array_number(&v, 5, -1.0);
        const char *s = json_array_string(&v, 5, "default");
        if (d == -1.0 && strcmp(s, "default") == 0) {
            PASS();
        } else {
            FAIL("defaults");
        }
    } else {
        FAIL("parse");
    }
    json_free(&v);
}

static void test_nested(void) {
    JsonValue v;
    char buf[1024];

    strcpy(buf, "{\"outer\":{\"inner\":\"value\"}}");
    TEST("nested objects");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_OBJECT) {
        const JsonValue *outer = json_get_object(&v, "outer");
        if (outer && outer->type == JSON_OBJECT) {
            const char *s = json_get_string(outer, "inner", NULL);
            if (s && strcmp(s, "value") == 0) {
                PASS();
            } else {
                FAIL("inner value");
            }
        } else {
            FAIL("outer object");
        }
    } else {
        FAIL("parse");
    }
    json_free(&v);

    strcpy(buf, "[{\"id\":1,\"name\":\"a\"},{\"id\":2,\"name\":\"b\"}]");
    TEST("array of objects");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_ARRAY &&
        v.array.count == 2) {
        const JsonValue *first = json_array_item(&v, 0);
        const JsonValue *second = json_array_item(&v, 1);
        if (first && second) {
            double id1 = json_get_number(first, "id", 0);
            const char *name2 = json_get_string(second, "name", NULL);
            if (id1 == 1.0 && name2 && strcmp(name2, "b") == 0) {
                PASS();
            } else {
                FAIL("values");
            }
        } else {
            FAIL("items");
        }
    } else {
        FAIL("parse");
    }
    json_free(&v);
}

static void test_unicode(void) {
    JsonValue v;
    char buf[256];

    strcpy(buf, "\"hello\\nworld\"");
    TEST("newline escape");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_STRING) {
        if (strcmp(v.string.data, "hello\nworld") == 0) {
            PASS();
        } else {
            FAIL("value");
        }
    } else {
        FAIL("parse");
    }
    json_free(&v);

    strcpy(buf, "\"col1\\tcol2\"");
    TEST("tab escape");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_STRING) {
        if (strcmp(v.string.data, "col1\tcol2") == 0) {
            PASS();
        } else {
            FAIL("value");
        }
    } else {
        FAIL("parse");
    }
    json_free(&v);

    strcpy(buf, "\"\\u0041\\u0042\\u0043\"");
    TEST("unicode ASCII");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_STRING) {
        if (strcmp(v.string.data, "ABC") == 0) {
            PASS();
        } else {
            FAIL("value");
        }
    } else {
        FAIL("parse");
    }
    json_free(&v);

    strcpy(buf, "\"say \\\"hello\\\"\"");
    TEST("escaped quote");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_STRING) {
        if (strcmp(v.string.data, "say \"hello\"") == 0) {
            PASS();
        } else {
            FAIL("value");
        }
    } else {
        FAIL("parse");
    }
    json_free(&v);

    strcpy(buf, "\"path\\\\to\\\\file\"");
    TEST("escaped backslash");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_STRING) {
        if (strcmp(v.string.data, "path\\to\\file") == 0) {
            PASS();
        } else {
            FAIL("value");
        }
    } else {
        FAIL("parse");
    }
    json_free(&v);
}

static char *make_deep_array(int depth) {
    char *s = malloc((size_t)depth * 2 + 2);
    if (!s) return NULL;
    int i = 0;
    for (; i < depth; i++) s[i] = '[';
    s[i++] = '1';
    for (int j = 0; j < depth; j++) s[i++] = ']';
    s[i] = '\0';
    return s;
}

static char *make_deep_object(int depth) {
    char *s = malloc((size_t)depth * 6 + 2);
    if (!s) return NULL;
    int i = 0;
    for (int j = 0; j < depth; j++) {
        memcpy(s + i, "{\"a\":", 5);
        i += 5;
    }
    s[i++] = '1';
    for (int j = 0; j < depth; j++) s[i++] = '}';
    s[i] = '\0';
    return s;
}

static void test_depth_limit(void) {
    JsonValue v;
    char *deep;

    TEST("10000-deep array rejected");
    deep = make_deep_array(10000);
    if (!deep) {
        FAIL("malloc");
    } else {
        if (json_parse(deep, strlen(deep), &v) != 0) {
            json_free(&v);
            PASS();
        } else {
            FAIL("should reject");
        }
        free(deep);
    }

    TEST("10000-deep object rejected");
    deep = make_deep_object(10000);
    if (!deep) {
        FAIL("malloc");
    } else {
        if (json_parse(deep, strlen(deep), &v) != 0) {
            PASS();
        } else {
            FAIL("should reject");
        }
        free(deep);
    }

    TEST("60-deep array accepted");
    deep = make_deep_array(60);
    if (!deep) {
        FAIL("malloc");
    } else {
        int ok = (json_parse(deep, strlen(deep), &v) == 0 && v.type == JSON_ARRAY);
        const JsonValue *cur = &v;
        for (int i = 0; ok && i < 60; i++) {
            cur = json_array_item(cur, 0);
            if (!cur) ok = 0;
        }
        if (ok && cur->type == JSON_NUMBER && cur->number == 1.0) {
            PASS();
        } else {
            FAIL("should accept 60 deep");
        }
        json_free(&v);
        free(deep);
    }
}

static void test_unicode_escapes(void) {
    JsonValue v;
    char buf[256];

    TEST("surrogate pair emoji");
    strcpy(buf, "\"\\ud83d\\ude00\"");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_STRING &&
        v.string.len == 4 && strcmp(v.string.data, "\xF0\x9F\x98\x80") == 0) {
        PASS();
    } else {
        FAIL("bad emoji decode");
    }
    json_free(&v);

    TEST("emoji between ASCII");
    strcpy(buf, "\"a\\ud83d\\ude00b\"");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_STRING &&
        strcmp(v.string.data, "a\xF0\x9F\x98\x80" "b") == 0) {
        PASS();
    } else {
        FAIL("mixed emoji");
    }
    json_free(&v);

    TEST("two emoji pairs");
    strcpy(buf, "\"\\ud83d\\ude00\\ud83d\\ude01\"");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_STRING &&
        v.string.len == 8 &&
        strcmp(v.string.data, "\xF0\x9F\x98\x80\xF0\x9F\x98\x81") == 0) {
        PASS();
    } else {
        FAIL("double emoji");
    }
    json_free(&v);

    TEST("BMP 3-byte escape");
    strcpy(buf, "\"\\u20ac\"");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_STRING &&
        strcmp(v.string.data, "\xE2\x82\xAC") == 0) {
        PASS();
    } else {
        FAIL("euro");
    }
    json_free(&v);

    TEST("lone high surrogate rejected");
    strcpy(buf, "\"\\ud83d\"");
    if (json_parse(buf, strlen(buf), &v) != 0) { PASS(); } else { FAIL("should reject"); }

    TEST("lone low surrogate rejected");
    strcpy(buf, "\"\\ude00\"");
    if (json_parse(buf, strlen(buf), &v) != 0) { PASS(); } else { FAIL("should reject"); }

    TEST("high + non-surrogate escape rejected");
    strcpy(buf, "\"\\ud83d\\u0041\"");
    if (json_parse(buf, strlen(buf), &v) != 0) { PASS(); } else { FAIL("should reject"); }

    TEST("high + raw char rejected");
    strcpy(buf, "\"\\ud83dx\"");
    if (json_parse(buf, strlen(buf), &v) != 0) { PASS(); } else { FAIL("should reject"); }

    TEST("high + truncated pair rejected");
    strcpy(buf, "\"\\ud83d\\ude0\"");
    if (json_parse(buf, strlen(buf), &v) != 0) { PASS(); } else { FAIL("should reject"); }

    TEST("GGGG escape rejected");
    strcpy(buf, "\"\\uGGGG\"");
    if (json_parse(buf, strlen(buf), &v) != 0) { PASS(); } else { FAIL("should reject"); }

    TEST("mixed non-hex escape rejected");
    strcpy(buf, "\"\\u00G1\"");
    if (json_parse(buf, strlen(buf), &v) != 0) { PASS(); } else { FAIL("should reject"); }

    TEST("lowercase g escape rejected");
    strcpy(buf, "\"\\u00Ag\"");
    if (json_parse(buf, strlen(buf), &v) != 0) { PASS(); } else { FAIL("should reject"); }

    TEST("quote inside escape rejected");
    strcpy(buf, "\"\\u41\"");
    if (json_parse(buf, strlen(buf), &v) != 0) { PASS(); } else { FAIL("should reject"); }
}

static void test_error_path_cleanup(void) {
    JsonValue v;
    char buf[512];

    TEST("nested failure frees partial tree");
    strcpy(buf, "{\"a\":[1,2,{\"b\":\"x\"}],\"c\":{\"d\":[@garbage");
    if (json_parse(buf, strlen(buf), &v) != 0 && v.type == JSON_NULL) {
        json_free(&v);
        PASS();
    } else {
        FAIL("should reject with zeroed result");
    }

    TEST("object failure after growth");
    strcpy(buf, "{\"k1\":1,\"k2\":2,\"k3\":[1,2,3],\"k4\":{\"x\":[]},\"k5\":tr*ue}");
    if (json_parse(buf, strlen(buf), &v) != 0 && v.type == JSON_NULL) {
        json_free(&v);
        PASS();
    } else {
        FAIL("should reject");
    }

    TEST("trailing garbage releases tree");
    strcpy(buf, "[[1,2],{\"z\":9}] junk");
    if (json_parse(buf, strlen(buf), &v) != 0 && v.type == JSON_NULL) {
        json_free(&v);
        PASS();
    } else {
        FAIL("should reject");
    }

    TEST("depth failure cleanup");
    char *deep = make_deep_array(10000);
    if (deep) {
        if (json_parse(deep, strlen(deep), &v) != 0 && v.type == JSON_NULL) {
            json_free(&v);
            PASS();
        } else {
            FAIL("should reject cleanly");
        }
        free(deep);
    } else {
        FAIL("malloc");
    }
}

static void test_errors(void) {
    JsonValue v;
    char buf[256];

    strcpy(buf, "42 trailing");
    TEST("trailing data");
    if (json_parse(buf, strlen(buf), &v) != 0) {
        PASS();
    } else {
        FAIL("should reject");
    }

    strcpy(buf, "\"unterminated");
    TEST("unterminated string");
    if (json_parse(buf, strlen(buf), &v) != 0) {
        PASS();
    } else {
        FAIL("should reject");
    }

    strcpy(buf, "12.34.56");
    TEST("invalid number");
    if (json_parse(buf, strlen(buf), &v) != 0) {
        PASS();
    } else {
        FAIL("should reject");
    }

    strcpy(buf, "{\"key\":\"value\"");
    TEST("unterminated object");
    if (json_parse(buf, strlen(buf), &v) != 0) {
        PASS();
    } else {
        FAIL("should reject");
    }

    strcpy(buf, "[1,2,]");
    TEST("trailing comma");
    if (json_parse(buf, strlen(buf), &v) != 0) {
        PASS();
    } else {
        FAIL("should reject");
    }

    strcpy(buf, "\"\\x\"");
    TEST("invalid escape");
    if (json_parse(buf, strlen(buf), &v) != 0) {
        PASS();
    } else {
        FAIL("should reject");
    }
}

static void test_real_world(void) {
    JsonValue v;
    char buf[1024];

    strcpy(buf, "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"max_tokens\":100,\"temperature\":0.7}");
    TEST("chat completions request");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_OBJECT) {
        const JsonValue *msgs = json_get_array(&v, "messages");
        double max_tokens = json_get_number(&v, "max_tokens", 0);
        double temp = json_get_number(&v, "temperature", 0);
        if (msgs && json_array_len(msgs) == 1 && max_tokens == 100.0 && temp == 0.7) {
            PASS();
        } else {
            FAIL("values");
        }
    } else {
        FAIL("parse");
    }
    json_free(&v);

    strcpy(buf, "{\"prompt\":\"Once upon a time\",\"max_tokens\":50,\"stream\":true}");
    TEST("completions request");
    if (json_parse(buf, strlen(buf), &v) == 0 && v.type == JSON_OBJECT) {
        const char *prompt = json_get_string(&v, "prompt", NULL);
        double max_tokens = json_get_number(&v, "max_tokens", 0);
        int stream = json_get_bool(&v, "stream", 0);
        if (prompt && strcmp(prompt, "Once upon a time") == 0 &&
            max_tokens == 50.0 && stream == 1) {
            PASS();
        } else {
            FAIL("values");
        }
    } else {
        FAIL("parse");
    }
    json_free(&v);
}

int main(void) {
    printf("=== JSON Parser Tests ===\n\n");

    printf("Basic types:\n");
    test_basic_types();

    printf("\nObjects:\n");
    test_objects();

    printf("\nArrays:\n");
    test_arrays();

    printf("\nNested structures:\n");
    test_nested();

    printf("\nUnicode:\n");
    test_unicode();

    printf("\nDepth limit (H3 hardening):\n");
    test_depth_limit();

    printf("\nStrict unicode escapes / surrogates:\n");
    test_unicode_escapes();

    printf("\nError-path cleanup:\n");
    test_error_path_cleanup();

    printf("\nError handling:\n");
    test_errors();

    printf("\nReal-world examples:\n");
    test_real_world();

    printf("\n=== Results: %d/%d passed ===\n", pass_count, test_count);
    return (pass_count == test_count) ? 0 : 1;
}
