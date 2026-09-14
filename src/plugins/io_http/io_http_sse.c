#include "io_http_sse.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

void sse_init(SseState *s, int sock, const char *stream_id) {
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
        "Connection: keep-alive\r\n"
        "X-Accel-Buffering: no\r\n"
        "\r\n";
    size_t len = strlen(headers);
    ssize_t sent = 0;
    while ((size_t)sent < len) {
        ssize_t n = write(s->sock, headers + sent, len - (size_t)sent);
        if (n <= 0) return -1;
        sent += n;
    }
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

    char event[8200];
    int event_len = snprintf(event, sizeof(event),
        "event: message\ndata: %s\n\n", chunk);

    size_t total = (size_t)event_len;
    ssize_t sent = 0;
    while ((size_t)sent < total) {
        ssize_t n = write(s->sock, event + sent, total - (size_t)sent);
        if (n <= 0) {
            s->in_progress = 0;
            return -1;
        }
        sent += n;
    }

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

    char event[1040];
    int event_len = snprintf(event, sizeof(event),
        "event: message\ndata: %s\n\n", chunk);

    size_t total = (size_t)event_len;
    ssize_t sent = 0;
    while ((size_t)sent < total) {
        ssize_t n = write(s->sock, event + sent, total - (size_t)sent);
        if (n <= 0) {
            s->in_progress = 0;
            return -1;
        }
        sent += n;
    }
    return 0;
}

int sse_send_done(SseState *s) {
    if (!s->in_progress) return 0;

    const char *done = "event: done\ndata: [DONE]\n\n";
    size_t len = strlen(done);
    ssize_t sent = 0;
    while ((size_t)sent < len) {
        ssize_t n = write(s->sock, done + sent, len - (size_t)sent);
        if (n <= 0) {
            s->in_progress = 0;
            return -1;
        }
        sent += n;
    }
    s->in_progress = 0;
    return 0;
}

int sse_send_complete(int sock, const char *response, size_t response_len) {
    char hdr[256];
    int hdr_len = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n"
        "\r\n",
        response_len);

    size_t total = (size_t)hdr_len;
    ssize_t sent = 0;
    while ((size_t)sent < total) {
        ssize_t n = write(sock, hdr + sent, total - (size_t)sent);
        if (n <= 0) return -1;
        sent += n;
    }

    sent = 0;
    total = response_len;
    while ((size_t)sent < total) {
        ssize_t n = write(sock, response + sent, total - (size_t)sent);
        if (n <= 0) return -1;
        sent += n;
    }

    return (int)(hdr_len + response_len);
}
