#include "io_http_security.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static char **api_keys = NULL;
static size_t n_api_keys = 0;

static int ct_str_equal(const char *a, const char *b) {
    volatile uint8_t diff = 0;
    size_t la = strlen(a);
    size_t lb = strlen(b);
    size_t n = la > lb ? la : lb;
    for (size_t i = 0; i < n; i++) {
        uint8_t ca = i < la ? (uint8_t)a[i] : 0u;
        uint8_t cb = i < lb ? (uint8_t)b[i] : 0u;
        diff = (uint8_t)(diff | (uint8_t)(ca ^ cb));
    }
    diff = (uint8_t)(diff | (uint8_t)((la != lb) ? 1u : 0u));
    return diff == 0;
}

int http_security_init_keys(const char *config_keys) {

    http_security_free_keys();

    const char *env = getenv("PRISM_HTTP_API_KEYS");
    const char *source = env ? env : config_keys;
    if (!source || !*source) return 0;

    size_t count = 1;
    for (const char *p = source; *p; p++) {
        if (*p == ',') count++;
    }

    api_keys = calloc(count + 1, sizeof(char *));
    if (!api_keys) return 0;

    char *buf = strdup(source);
    if (!buf) { free(api_keys); api_keys = NULL; return 0; }

    char *saveptr = NULL;
    char *token = strtok_r(buf, ",", &saveptr);
    while (token) {

        while (*token == ' ' || *token == '\t') token++;

        size_t len = strlen(token);
        while (len > 0 && (token[len-1] == ' ' || token[len-1] == '\t')) {
            token[--len] = '\0';
        }
        if (len > 0 && n_api_keys < count) {
            api_keys[n_api_keys++] = strdup(token);
        }
        token = strtok_r(NULL, ",", &saveptr);
    }

    free(buf);
    return (int)n_api_keys;
}

int http_security_check_key(const char *auth_header) {

    if (n_api_keys == 0) return 1;
    if (!auth_header) return 0;

    const char *prefix = "Bearer ";
    size_t prefix_len = strlen(prefix);
    if (strncmp(auth_header, prefix, prefix_len) != 0) return 0;

    const char *provided = auth_header + prefix_len;
    int ok = 0;
    for (size_t i = 0; i < n_api_keys; i++) {
        if (api_keys[i]) ok |= ct_str_equal(provided, api_keys[i]);
    }
    return ok;
}

void http_security_free_keys(void) {
    if (api_keys) {
        for (size_t i = 0; i < n_api_keys; i++) {
            free(api_keys[i]);
        }
        free(api_keys);
        api_keys = NULL;
        n_api_keys = 0;
    }
}

#define RATE_TABLE_SIZE 64

typedef struct {
    char addr[INET_ADDRSTRLEN];
    double tokens;
    struct timespec last_refill;
} RateEntry;

static pthread_mutex_t rate_lock = PTHREAD_MUTEX_INITIALIZER;

static RateEntry rate_table[RATE_TABLE_SIZE];
static double rate_per_sec = 10.0;
static double rate_burst = 20.0;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

void http_security_init_rate_limit(double rps, double burst) {
    pthread_mutex_lock(&rate_lock);
    rate_per_sec = rps;
    rate_burst = burst;
    memset(rate_table, 0, sizeof(rate_table));
    pthread_mutex_unlock(&rate_lock);
}

int http_security_check_rate_limit(const char *client_ip) {
    if (!client_ip) return 1;

    pthread_mutex_lock(&rate_lock);
    double now = now_sec();
    int allowed = 1;

    int empty_slot = -1;
    int oldest_slot = 0;
    double oldest_time = now;
    int hit = -1;

    for (int i = 0; i < RATE_TABLE_SIZE; i++) {
        if (rate_table[i].addr[0] == '\0') {
            if (empty_slot < 0) empty_slot = i;
            continue;
        }
        if (strcmp(rate_table[i].addr, client_ip) == 0) { hit = i; break; }

        double entry_time = (double)rate_table[i].last_refill.tv_sec
                          + (double)rate_table[i].last_refill.tv_nsec / 1e9;
        if (entry_time < oldest_time) {
            oldest_time = entry_time;
            oldest_slot = i;
        }
    }

    if (hit >= 0) {
        RateEntry *e = &rate_table[hit];

        double elapsed = now - (double)e->last_refill.tv_sec
                             - (double)e->last_refill.tv_nsec / 1e9;
        e->tokens += elapsed * rate_per_sec;
        if (e->tokens > rate_burst) e->tokens = rate_burst;
        clock_gettime(CLOCK_MONOTONIC, &e->last_refill);

        if (e->tokens >= 1.0) {
            e->tokens -= 1.0;
        } else {
            allowed = 0;
        }
    } else {

        RateEntry *e = &rate_table[empty_slot >= 0 ? empty_slot : oldest_slot];
        strncpy(e->addr, client_ip, sizeof(e->addr) - 1);
        e->addr[sizeof(e->addr) - 1] = '\0';
        e->tokens = rate_burst - 1.0;
        clock_gettime(CLOCK_MONOTONIC, &e->last_refill);
        allowed = 1;
    }

    pthread_mutex_unlock(&rate_lock);
    return allowed;
}

void http_security_free_rate_limit(void) {
    pthread_mutex_lock(&rate_lock);
    memset(rate_table, 0, sizeof(rate_table));
    pthread_mutex_unlock(&rate_lock);
}

static size_t max_request_size = 1048576;

void http_security_init_size_limit(size_t max_bytes) {
    max_request_size = max_bytes;
}

int http_security_check_size(size_t size) {
    return size <= max_request_size;
}

size_t http_security_get_max_size(void) {
    return max_request_size;
}

static int recv_timeout_ms = 30000;
static int send_timeout_ms = 120000;

void http_security_init_timeouts(int recv_ms, int send_ms) {
    recv_timeout_ms = recv_ms;
    send_timeout_ms = send_ms;
}

int http_security_apply_timeouts(int fd) {
    struct timeval tv;

    tv.tv_sec = recv_timeout_ms / 1000;
    tv.tv_usec = (recv_timeout_ms % 1000) * 1000;
    if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0) return -1;

    tv.tv_sec = send_timeout_ms / 1000;
    tv.tv_usec = (send_timeout_ms % 1000) * 1000;
    if (setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) != 0) return -1;

    return 0;
}

int http_security_send_401(int sock) {
    const char *resp =
        "HTTP/1.1 401 Unauthorized\r\n"
        "Content-Type: application/json\r\n"
        "WWW-Authenticate: Bearer\r\n"
        "Connection: close\r\n"
        "Content-Length: 75\r\n"
        "\r\n"
        "{\"error\":{\"message\":\"Invalid or missing API key\",\"type\":\"auth_error\"}}";
    size_t len = strlen(resp);
    ssize_t sent = 0;
    while ((size_t)sent < len) {
        ssize_t n = write(sock, resp + sent, len - (size_t)sent);
        if (n <= 0) return -1;
        sent += n;
    }
    return (int)sent;
}

int http_security_send_413(int sock) {
    const char *resp =
        "HTTP/1.1 413 Payload Too Large\r\n"
        "Content-Type: application/json\r\n"
        "Connection: close\r\n"
        "Content-Length: 68\r\n"
        "\r\n"
        "{\"error\":{\"message\":\"Request too large\",\"type\":\"size_error\"}}";
    size_t len = strlen(resp);
    ssize_t sent = 0;
    while ((size_t)sent < len) {
        ssize_t n = write(sock, resp + sent, len - (size_t)sent);
        if (n <= 0) return -1;
        sent += n;
    }
    return (int)sent;
}

int http_security_send_429(int sock) {
    const char *resp =
        "HTTP/1.1 429 Too Many Requests\r\n"
        "Content-Type: application/json\r\n"
        "Retry-After: 1\r\n"
        "Connection: close\r\n"
        "Content-Length: 76\r\n"
        "\r\n"
        "{\"error\":{\"message\":\"Rate limit exceeded\",\"type\":\"rate_limit_error\"}}";
    size_t len = strlen(resp);
    ssize_t sent = 0;
    while ((size_t)sent < len) {
        ssize_t n = write(sock, resp + sent, len - (size_t)sent);
        if (n <= 0) return -1;
        sent += n;
    }
    return (int)sent;
}

int http_security_send_500(int sock) {
    const char *resp =
        "HTTP/1.1 500 Internal Server Error\r\n"
        "Content-Type: application/json\r\n"
        "Connection: close\r\n"
        "Content-Length: 79\r\n"
        "\r\n"
        "{\"error\":{\"message\":\"Internal server error\",\"type\":\"server_error\"}}";
    size_t len = strlen(resp);
    ssize_t sent = 0;
    while ((size_t)sent < len) {
        ssize_t n = write(sock, resp + sent, len - (size_t)sent);
        if (n <= 0) return -1;
        sent += n;
    }
    return (int)sent;
}
