#ifndef IO_HTTP_TLS_H
#define IO_HTTP_TLS_H

#include "prism/prism.h"
#include <stddef.h>

typedef struct {
    int enabled;
    char cert_file[256];
    char key_file[256];
    char ca_file[256];
} TlsConfig;

int tls_init(prism_host *host);

void tls_cleanup(void);

int tls_is_available(void);

void *tls_accept(int client_sock, const TlsConfig *config);

ssize_t tls_read(void *ctx, void *buf, size_t len);

ssize_t tls_write(void *ctx, const void *buf, size_t len);

void tls_close(void *ctx);

#endif
