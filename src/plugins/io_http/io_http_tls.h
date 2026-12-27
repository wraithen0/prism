#ifndef IO_HTTP_TLS_H
#define IO_HTTP_TLS_H

#include "prism/prism.h"
#include <sys/types.h>

typedef struct TlsConfig TlsConfig;

typedef struct {
    int fd;
    struct TlsSession *tls;
} HttpSocket;

int tls_init(prism_host *host, int workers, TlsConfig **out);
void tls_cleanup(TlsConfig *config);

int http_socket_open(HttpSocket *sock, TlsConfig *config);
ssize_t http_read(HttpSocket sock, void *buf, size_t len);
int http_write_all(HttpSocket sock, const void *buf, size_t len);
void http_socket_close(HttpSocket sock);

#endif
