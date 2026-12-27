#include "io_http_tls.h"

#include <errno.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <unistd.h>

#ifdef PRISM_HTTP_USE_MBEDTLS
#include <mbedtls/ctr_drbg.h>
#include <mbedtls/entropy.h>
#include <mbedtls/net_sockets.h>
#include <mbedtls/ssl.h>
#include <mbedtls/version.h>
#if defined(MBEDTLS_USE_PSA_CRYPTO) || defined(MBEDTLS_SSL_PROTO_TLS1_3)
#include <psa/crypto.h>
#endif

struct TlsConfig {
    mbedtls_ssl_config conf;
    mbedtls_x509_crt cert;
    mbedtls_pk_context key;
    mbedtls_entropy_context entropy;
    mbedtls_ctr_drbg_context rng;
};

struct TlsSession {
    mbedtls_ssl_context ssl;
    int ready;
};

static int configure(TlsConfig *cfg, const char *cert, const char *key, prism_host *host) {
    mbedtls_ssl_config_init(&cfg->conf);
    mbedtls_x509_crt_init(&cfg->cert);
    mbedtls_pk_init(&cfg->key);
    mbedtls_entropy_init(&cfg->entropy);
    mbedtls_ctr_drbg_init(&cfg->rng);

#if defined(MBEDTLS_USE_PSA_CRYPTO) || defined(MBEDTLS_SSL_PROTO_TLS1_3)
    if (psa_crypto_init() != PSA_SUCCESS) {
        host->log(host, PRISM_LOG_ERROR, "io.http: cannot initialize PSA crypto");
        return -1;
    }
#endif
    const char *step = "seed TLS random generator";
    int rc = mbedtls_ctr_drbg_seed(&cfg->rng, mbedtls_entropy_func, &cfg->entropy,
                                   (const unsigned char *)"prism.io.http", 13);
    if (rc) goto fail;
    step = "load certificate";
    rc = mbedtls_x509_crt_parse_file(&cfg->cert, cert);
    if (rc) goto fail;
    step = "load private key";
#if MBEDTLS_VERSION_MAJOR >= 3
    rc = mbedtls_pk_parse_keyfile(&cfg->key, key, NULL, mbedtls_ctr_drbg_random, &cfg->rng);
    if (rc) goto fail;
    rc = mbedtls_pk_check_pair(&cfg->cert.pk, &cfg->key, mbedtls_ctr_drbg_random, &cfg->rng);
#else
    rc = mbedtls_pk_parse_keyfile(&cfg->key, key, NULL);
    if (rc) goto fail;
    rc = mbedtls_pk_check_pair(&cfg->cert.pk, &cfg->key);
#endif
    if (rc) {
        host->log(host, PRISM_LOG_ERROR, "io.http: TLS certificate and key do not match");
        return -1;
    }
    step = "configure TLS server";
    rc = mbedtls_ssl_config_defaults(&cfg->conf, MBEDTLS_SSL_IS_SERVER,
                                     MBEDTLS_SSL_TRANSPORT_STREAM, MBEDTLS_SSL_PRESET_DEFAULT);
    if (rc) goto fail;
#if MBEDTLS_VERSION_MAJOR < 3
    mbedtls_ssl_conf_min_version(&cfg->conf, MBEDTLS_SSL_MAJOR_VERSION_3, MBEDTLS_SSL_MINOR_VERSION_3);
#endif
    mbedtls_ssl_conf_rng(&cfg->conf, mbedtls_ctr_drbg_random, &cfg->rng);
    rc = mbedtls_ssl_conf_own_cert(&cfg->conf, &cfg->cert, &cfg->key);
    if (!rc) return 0;
fail:
    host->log(host, PRISM_LOG_ERROR, "io.http: cannot %s (mbedTLS %d)", step, rc);
    return -1;
}

static int net_send(void *fd, const unsigned char *buf, size_t len) {
    ssize_t n;
    do { n = send(*(int *)fd, buf, len, MSG_NOSIGNAL); } while (n < 0 && errno == EINTR);
    return n < 0 ? MBEDTLS_ERR_NET_SEND_FAILED : (int)n;
}

static int net_recv(void *fd, unsigned char *buf, size_t len) {
    ssize_t n;
    do { n = recv(*(int *)fd, buf, len, 0); } while (n < 0 && errno == EINTR);
    if (n >= 0) return (int)n;
    if (errno == EAGAIN || errno == EWOULDBLOCK) return MBEDTLS_ERR_SSL_WANT_READ;
    return MBEDTLS_ERR_NET_RECV_FAILED;
}
#endif

int tls_init(prism_host *host, int workers, TlsConfig **out) {
    const char *cert = host->cfg(host, "http.tls.cert", NULL);
    const char *key = host->cfg(host, "http.tls.key", NULL);
    if (!cert && !key) return 0;
    if (!cert || !*cert || !key || !*key) {
        host->log(host, PRISM_LOG_ERROR, "io.http: HTTPS requires both http.tls.cert and http.tls.key");
        return -1;
    }
#ifndef PRISM_HTTP_USE_MBEDTLS
    (void)workers;
    (void)out;
    host->log(host, PRISM_LOG_ERROR, "io.http: built without mbedTLS; rebuild with MBEDTLS_PATH");
    return -1;
#else
#ifndef MBEDTLS_THREADING_PTHREAD
    if (workers > 1) {
        host->log(host, PRISM_LOG_ERROR, "io.http: HTTPS requires threaded mbedTLS or http.max_threads=1");
        return -1;
    }
#else
    (void)workers;
#endif
    TlsConfig *cfg = calloc(1, sizeof(*cfg));
    if (!cfg) return -1;
    if (configure(cfg, cert, key, host) != 0) {
        tls_cleanup(cfg);
        return -1;
    }
    *out = cfg;
    return 0;
#endif
}

void tls_cleanup(TlsConfig *cfg) {
    if (!cfg) return;
#ifdef PRISM_HTTP_USE_MBEDTLS
    mbedtls_ssl_config_free(&cfg->conf);
    mbedtls_x509_crt_free(&cfg->cert);
    mbedtls_pk_free(&cfg->key);
    mbedtls_ctr_drbg_free(&cfg->rng);
    mbedtls_entropy_free(&cfg->entropy);
#if defined(MBEDTLS_USE_PSA_CRYPTO) || defined(MBEDTLS_SSL_PROTO_TLS1_3)
    mbedtls_psa_crypto_free();
#endif
#endif
    free(cfg);
}

int http_socket_open(HttpSocket *sock, TlsConfig *cfg) {
    if (!cfg) return 0;
#ifdef PRISM_HTTP_USE_MBEDTLS
    sock->tls = calloc(1, sizeof(*sock->tls));
    if (!sock->tls) return -1;
    mbedtls_ssl_context *ssl = &sock->tls->ssl;
    mbedtls_ssl_init(ssl);
    if (mbedtls_ssl_setup(ssl, &cfg->conf) != 0) return -1;
    /* The owning Conn, unlike a local descriptor argument, lives until close. */
    mbedtls_ssl_set_bio(ssl, &sock->fd, net_send, net_recv, NULL);
    return 0;
#else
    (void)sock;
    return -1;
#endif
}

ssize_t http_read(HttpSocket sock, void *buf, size_t len) {
#ifdef PRISM_HTTP_USE_MBEDTLS
    struct TlsSession *s = sock.tls;
    if (s) {
        /* Drive the handshake under the same bounded receive loop as HTTP. */
        int rc = s->ready ? 0 : mbedtls_ssl_handshake(&s->ssl);
        if (rc == 0) {
            s->ready = 1;
            rc = mbedtls_ssl_read(&s->ssl, buf, len);
            if (rc > 0) return rc;
        }
        if (rc == MBEDTLS_ERR_SSL_WANT_READ) {
            errno = EAGAIN;
            return -1;
        }
        s->ready = 0;
        if (rc == 0 || rc == MBEDTLS_ERR_SSL_PEER_CLOSE_NOTIFY) return 0;
        errno = EIO;
        return -1;
    }
#endif
    return recv(sock.fd, buf, len, 0);
}

int http_write_all(HttpSocket sock, const void *buf, size_t len) {
    const unsigned char *p = buf;
    while (len) {
        ssize_t n;
#ifdef PRISM_HTTP_USE_MBEDTLS
        if (sock.tls) {
            if (!sock.tls->ready) return -1;
            n = mbedtls_ssl_write(&sock.tls->ssl, p, len);
            if (n <= 0) {
                sock.tls->ready = 0;
                return -1;
            }
        } else
#endif
        {
            n = send(sock.fd, p, len, MSG_NOSIGNAL);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return -1;
        }
        p += n;
        len -= (size_t)n;
    }
    return 0;
}

void http_socket_close(HttpSocket sock) {
#ifdef PRISM_HTTP_USE_MBEDTLS
    if (sock.tls) {
        if (sock.tls->ready) mbedtls_ssl_close_notify(&sock.tls->ssl);
        mbedtls_ssl_free(&sock.tls->ssl);
        free(sock.tls);
    }
#endif
    close(sock.fd);
}
