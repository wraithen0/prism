#include "io_http_sse.h"

#include <stdio.h>
#include <string.h>

void sse_init(SseState *s, HttpSocket sock, const char *stream_id) {
    memset(s, 0, sizeof(*s));
    s->sock = sock;
    strncpy(s->stream_id, stream_id, sizeof(s->stream_id) - 1);
    s->stream_id[sizeof(s->stream_id) - 1] = '\0';
    s->token_count = 0;
    s->in_progress = 0;
}

int sse_start(SseState *s) {
    const char *headers =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n"
        "X-Accel-Buffering: no\r\n"
        "\r\n";
    if (http_write_all(s->sock, headers, strlen(headers)) != 0) return -1;
    s->in_progress = 1;
    return 0;
}

static void json_escape(const char *s, size_t n, char *out, size_t cap) {
    size_t k = 0;
    for (size_t i = 0; i < n && k + 6 < cap; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') { out[k++] = '\\'; out[k++] = (char)c; }
        else if (c == '\n') { memcpy(out + k, "\\n", 2); k += 2; }
        else if (c == '\r') { memcpy(out + k, "\\r", 2); k += 2; }
        else if (c == '\t') { out[k++] = '\\'; out[k++] = 't'; }
        else if (c < 0x20) { snprintf(out + k, cap - k, "\\u%04x", c); k += 6; }
        else out[k++] = (char)c;
    }
    out[k] = 0;
}

static int send_event(SseState *s, const char *chunk) {
    char event[8240];
    int n = snprintf(event, sizeof(event), "event: message\ndata: %s\n\n", chunk);
    if (n < 0 || (size_t)n >= sizeof(event) || http_write_all(s->sock, event, (size_t)n) != 0) {
        s->in_progress = 0;
        return -1;
    }
    return 0;
}

int sse_send_token(SseState *s, const char *piece, int piece_len,
                   const char *model_name, int is_first) {
    if (!s->in_progress) return -1;

    char escaped[4096];
    json_escape(piece, (size_t)piece_len, escaped, sizeof(escaped));

    char chunk[8192];
    if (s->is_completion) {
        snprintf(chunk, sizeof(chunk),
            "{\"id\":\"%s\",\"object\":\"text_completion\",\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"text\":\"%s\",\"finish_reason\":null}]}",
            s->stream_id, model_name, escaped);
    } else if (is_first) {
        snprintf(chunk, sizeof(chunk),
            "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"%s\"},"
            "\"finish_reason\":null}]}",
            s->stream_id, model_name, escaped);
    } else {
        snprintf(chunk, sizeof(chunk),
            "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"%s\"},"
            "\"finish_reason\":null}]}",
            s->stream_id, model_name, escaped);
    }

    if (send_event(s, chunk) != 0) return -1;
    s->token_count++;
    return 0;
}

int sse_send_finish(SseState *s, const char *finish_reason, const char *model_name) {
    if (!s->in_progress) return -1;

    char chunk[1024];
    if (s->is_completion) {
        snprintf(chunk, sizeof(chunk),
            "{\"id\":\"%s\",\"object\":\"text_completion\",\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}]}",
            s->stream_id, model_name, finish_reason);
    } else {
        snprintf(chunk, sizeof(chunk),
            "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}",
            s->stream_id, model_name, finish_reason);
    }

    return send_event(s, chunk);
}

int sse_send_done(SseState *s) {
    if (!s->in_progress) return 0;

    const char *done = "event: done\ndata: [DONE]\n\n";
    s->in_progress = 0;
    return http_write_all(s->sock, done, strlen(done));
}
