#ifndef IO_HTTP_SSE_H
#define IO_HTTP_SSE_H

#include "prism/prism.h"
#include <stddef.h>

typedef struct {
    int sock;
    char stream_id[64];
    int token_count;
    int in_progress;
    int is_completion;
} SseState;

void sse_init(SseState *s, int sock, const char *stream_id);

int sse_start(SseState *s);

int sse_send_token(SseState *s, const char *piece, int piece_len,
                   const char *model_name, int is_first);

int sse_send_finish(SseState *s, const char *finish_reason, const char *model_name);

int sse_send_done(SseState *s);

int sse_send_complete(int sock, const char *response, size_t response_len);

#endif
