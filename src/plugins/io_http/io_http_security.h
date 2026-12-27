#ifndef IO_HTTP_SECURITY_H
#define IO_HTTP_SECURITY_H

#include "io_http_tls.h"
#include <stddef.h>
#include <stdint.h>

int http_security_init_keys(const char *config_keys);

int http_security_check_key(const char *auth_header);

void http_security_free_keys(void);

void http_security_init_rate_limit(double rate_per_sec, double burst);

int http_security_check_rate_limit(const char *client_ip);

void http_security_free_rate_limit(void);

void http_security_init_size_limit(size_t max_bytes);

int http_security_check_size(size_t size);

size_t http_security_get_max_size(void);

void http_security_init_timeouts(int recv_timeout_ms, int send_timeout_ms);

int http_security_apply_timeouts(int fd);

int http_security_send_401(HttpSocket sock);
int http_security_send_413(HttpSocket sock);
int http_security_send_429(HttpSocket sock);
int http_security_send_500(HttpSocket sock);

#endif
