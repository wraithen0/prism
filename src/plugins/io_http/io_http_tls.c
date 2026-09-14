#include "io_http_tls.h"

#include <stdio.h>
#include <string.h>

#ifdef PRISM_HTTP_USE_MBEDTLS
#include "mbedtls/ssl.h"
#include "mbedtls/net_sockets.h"
#include "mbedtls/error.h"
#include "mbedtls/debug.h"

typedef struct {
    mbedtls_ssl_context ssl;
    mbedtls_ssl_config conf;
    mbedtls_x509_crt cert;
    mbedtls_pk_context key;
    int initialized;
} TlsContext;

static int g_mbedtls_initialized = 0;

#endif

int tls_init(prism_host *host) {
#ifdef PRISM_HTTP_USE_MBEDTLS
    if (!g_mbedtls_initialized) {
        mbedtls_debug_set_threshold(0);
        g_mbedtls_initialized = 1;
    }
    if (host) {
        host->log(host, PRISM_LOG_INFO, "io.http: TLS support enabled (mbedTLS)");
    }
    return 0;
#else
    if (host) {
        host->log(host, PRISM_LOG_WARN, "io.http: TLS not available (compile with -DPRISM_HTTP_USE_MBEDTLS)");
    }
    return -1;
#endif
}

void tls_cleanup(void) {
#ifdef PRISM_HTTP_USE_MBEDTLS
    g_mbedtls_initialized = 0;
#endif
}

int tls_is_available(void) {
#ifdef PRISM_HTTP_USE_MBEDTLS
    return 1;
#else
    return 0;
#endif
}

void *tls_accept(int client_sock, const TlsConfig *config) {
#ifdef PRISM_HTTP_USE_MBEDTLS
    TlsContext *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;

    mbedtls_ssl_init(&ctx->ssl);
    mbedtls_ssl_config_init(&ctx->conf);
    mbedtls_x509_crt_init(&ctx->cert);
    mbedtls_pk_init(&ctx->key);

    if (config->cert_file[0]) {
        if (mbedtls_x509_crt_parse_file(&ctx->cert, config->cert_file) != 0) {
            fprintf(stderr, "[tls] failed to load certificate: %s\n", config->cert_file);
            goto fail;
        }
    }

    if (config->key_file[0]) {
        if (mbedtls_pk_parse_keyfile(&ctx->key, config->key_file, NULL) != 0) {
            fprintf(stderr, "[tls] failed to load private key: %s\n", config->key_file);
            goto fail;
        }
    }

    if (mbedtls_ssl_config_defaults(&ctx->conf,
                                     MBEDTLS_SSL_IS_SERVER,
                                     MBEDTLS_SSL_TRANSPORT_STREAM,
                                     MBEDTLS_SSL_PRESET_DEFAULT) != 0) {
        goto fail;
    }

    mbedtls_ssl_conf_ca_chain(&ctx->conf, NULL, NULL);
    mbedtls_ssl_conf_own_cert(&ctx->conf, &ctx->cert, &ctx->key);

    if (mbedtls_ssl_setup(&ctx->ssl, &ctx->conf) != 0) {
        goto fail;
    }

    mbedtls_ssl_set_bio(&ctx->ssl, &client_sock, mbedtls_net_send, mbedtls_net_recv, NULL);

    int ret;
    while ((ret = mbedtls_ssl_handshake(&ctx->ssl)) != 0) {
        if (ret != MBEDTLS_ERR_SSL_WANT_READ && ret != MBEDTLS_ERR_SSL_WANT_WRITE) {
            fprintf(stderr, "[tls] handshake failed: -0x%04x\n", -ret);
            goto fail;
        }
    }

    ctx->initialized = 1;
    return ctx;

fail:
    mbedtls_ssl_free(&ctx->ssl);
    mbedtls_ssl_config_free(&ctx->conf);
    mbedtls_x509_crt_free(&ctx->cert);
    mbedtls_pk_free(&ctx->key);
    free(ctx);
    return NULL;
#else
    (void)client_sock;
    (void)config;
    fprintf(stderr, "[tls] TLS not compiled in (rebuild with -DPRISM_HTTP_USE_MBEDTLS)\n");
    return NULL;
#endif
}

ssize_t tls_read(void *ctx, void *buf, size_t len) {
#ifdef PRISM_HTTP_USE_MBEDTLS
    if (!ctx) return -1;
    TlsContext *tls = ctx;
    if (!tls->initialized) return -1;

    int ret = mbedtls_ssl_read(&tls->ssl, buf, len);
    if (ret == MBEDTLS_ERR_SSL_PEER_CLOSE_NOTIFY) return 0;
    if (ret < 0) return -1;
    return (ssize_t)ret;
#else
    (void)ctx;
    (void)buf;
    (void)len;
    return -1;
#endif
}

ssize_t tls_write(void *ctx, const void *buf, size_t len) {
#ifdef PRISM_HTTP_USE_MBEDTLS
    if (!ctx) return -1;
    TlsContext *tls = ctx;
    if (!tls->initialized) return -1;

    int ret = mbedtls_ssl_write(&tls->ssl, buf, len);
    if (ret < 0) return -1;
    return (ssize_t)ret;
#else
    (void)ctx;
    (void)buf;
    (void)len;
    return -1;
#endif
}

void tls_close(void *ctx) {
#ifdef PRISM_HTTP_USE_MBEDTLS
    if (!ctx) return;
    TlsContext *tls = ctx;
    if (tls->initialized) {
        mbedtls_ssl_close_notify(&tls->ssl);
    }
    mbedtls_ssl_free(&tls->ssl);
    mbedtls_ssl_config_free(&tls->conf);
    mbedtls_x509_crt_free(&tls->cert);
    mbedtls_pk_free(&tls->key);
    free(tls);
#else
    (void)ctx;
#endif
}
