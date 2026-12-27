#ifndef PRISM_CACHE_RESPONSE_H
#define PRISM_CACHE_RESPONSE_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t abi;
    int (*lookup)(void *st, const char *prompt, const char *model,
                  double temperature, int max_tokens,
                  char **response, size_t *response_len);
    int (*store)(void *st, const char *prompt, const char *model,
                 double temperature, int max_tokens,
                 const char *response, size_t response_len);
    void (*stats)(void *st, long long *hits, long long *misses,
                  size_t *entries, size_t *memory);
} cache_response_iface_t;

#endif
