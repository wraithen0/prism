#define _GNU_SOURCE
#include "prism/prism.h"

#include "chat_template.h"
#include "io_http_json.h"
#include "io_http_security.h"
#include "io_http_sse.h"
#include "io_http_tls.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <pthread.h>
#include <semaphore.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <unistd.h>

#define POLL_SLICE_MS 100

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

static pthread_mutex_t g_gen_mutex = PTHREAD_MUTEX_INITIALIZER;

static pthread_mutex_t g_cache_io_mutex = PTHREAD_MUTEX_INITIALIZER;

typedef struct Http {
    prism_host *host;
    const prism_loop_iface *li;
    void *lst;
    const prism_tok_iface *ti;
    void *tst;
    const prism_sampler_iface *si;
    void *sst;

    const cache_response_iface_t *cache;
    void *cache_state;

    int batch_mode;
    TlsConfig *tls;

    int max_requests;
    int max_threads;
    int verbose;
    int streaming;
    long keepalive_idle_ms;
    long recv_timeout_ms;
    double def_temperature, def_top_p;
    int def_top_k;
    long def_seed;

    sem_t slot_gate;
    pthread_mutex_t live_mtx;
    pthread_cond_t live_cv;
    int live;
    volatile int shutdown;
    int served;
} Http;

typedef struct Conn {
    Http *h;
    HttpSocket sock;
    char client_ip[INET_ADDRSTRLEN];

    char *pieces;
    size_t npieces, cappieces;
    size_t *tok_end;
    size_t ntok_end, cap_tok_end;
    int token_count;

    SseState sse;

    int eos_token;
    int hit_eos;
} Conn;

static __thread Conn *tls_conn;

static void note_transaction(Http *h) {
    int done = __atomic_add_fetch(&h->served, 1, __ATOMIC_SEQ_CST);
    if (h->max_requests > 0 && done >= h->max_requests)
        __atomic_store_n(&h->shutdown, 1, __ATOMIC_SEQ_CST);
}

static int server_is_stopping(Http *h) {
    return __atomic_load_n(&h->shutdown, __ATOMIC_SEQ_CST) != 0;
}

static int count_prompt_tokens(Http *h, const char *prompt) {
    if (!h->ti || !prompt) return 0;
    int *ids = malloc(4096 * sizeof *ids);
    if (!ids) return 0;
    int n = h->ti->encode(h->tst, prompt, ids, 4096);
    free(ids);
    return n > 0 ? n : 0;
}

static int conn_generate(Http *h, Conn *c, const char *prompt, int max_tokens,
                         double temperature, double top_p, int top_k, long seed,
                         int *prompt_tokens) {
    c->npieces = 0;
    c->ntok_end = 0;
    c->token_count = 0;
    c->hit_eos = 0;
    c->eos_token = -1;
    if (c->pieces) c->pieces[0] = '\0';

    pthread_mutex_lock(&g_gen_mutex);
    tls_conn = c;
    if (h->ti) c->eos_token = h->ti->eos(h->tst);
    if (h->si && h->si->set_params)
        h->si->set_params(h->sst, temperature, top_p, top_k, seed);
    int rc = h->li->generate(h->lst, prompt, max_tokens);

    int ptoks = count_prompt_tokens(h, prompt);
    tls_conn = NULL;
    pthread_mutex_unlock(&g_gen_mutex);

    if (prompt_tokens) *prompt_tokens = ptoks;
    return rc;
}

static void http_on_token(void *ud, const prism_event *ev) {
    Http *h = ud;
    Conn *c = tls_conn;
    if (!c) return;

    const prism_token_evt *t = ev->data;
    c->token_count++;
    if (c->eos_token >= 0 && t->token == c->eos_token) c->hit_eos = 1;

    if (c->sse.in_progress) {

        if (t->piece && t->piece_len > 0) {
            const char *model = h->host->cfg(h->host, "model.path", "prism-model");
            sse_send_token(&c->sse, t->piece, t->piece_len, model, c->sse.token_count == 0);
        }
        return;
    }

    if (t->piece && t->piece_len > 0) {
        if (c->npieces + (size_t)t->piece_len + 1 > c->cappieces) {
            size_t need = (c->cappieces + (size_t)t->piece_len + 1) * 2;
            char *grown = realloc(c->pieces, need);
            if (!grown) return;
            c->pieces = grown;
            c->cappieces = need;
        }
        memcpy(c->pieces + c->npieces, t->piece, (size_t)t->piece_len);
        c->npieces += (size_t)t->piece_len;
        c->pieces[c->npieces] = 0;
    }

    if (c->ntok_end == c->cap_tok_end) {
        size_t ncap = c->cap_tok_end ? c->cap_tok_end * 2 : 64;
        size_t *grown = realloc(c->tok_end, ncap * sizeof *grown);
        if (!grown) return;
        c->tok_end = grown;
        c->cap_tok_end = ncap;
    }
    c->tok_end[c->ntok_end++] = c->npieces;
}

static int tokens_in_prefix(const Conn *c, size_t bytes) {
    int n = 0;
    for (size_t i = 0; i < c->ntok_end; i++)
        if (c->tok_end[i] <= bytes) n++;
    return n;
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

static int get_client_ip(int sock, char *buf, size_t bufsize) {
    struct sockaddr_in addr;
    socklen_t addr_len = sizeof(addr);
    if (getpeername(sock, (struct sockaddr *)&addr, &addr_len) != 0) return -1;
    if (inet_ntop(AF_INET, &addr.sin_addr, buf, bufsize) == NULL) return -1;
    return 0;
}

static char *find_header(const char *req, size_t reqlen, size_t hdr_limit,
                         const char *name) {
    if (hdr_limit > reqlen) hdr_limit = reqlen;
    const char *p = req;
    const char *end = req + hdr_limit;
    size_t namelen = strlen(name);

    while (p < end) {

        const char *eol = memmem(p, (size_t)(end - p), "\r\n", 2);
        int last = 0;
        if (!eol) { eol = end; last = 1; }

        if ((size_t)(eol - p) > namelen + 1 &&
            strncasecmp(p, name, namelen) == 0 &&
            p[namelen] == ':') {
            const char *val = p + namelen + 1;

            while (val < eol && (*val == ' ' || *val == '\t')) val++;

            size_t vlen = (size_t)(eol - val);
            char *result = malloc(vlen + 1);
            if (!result) return NULL;
            memcpy(result, val, vlen);
            result[vlen] = '\0';
            return result;
        }

        if (last) break;
        p = eol + 2;
    }
    return NULL;
}

static char *json_body(size_t *out_len, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) return NULL;

    char *s = malloc((size_t)need + 1);
    if (!s) return NULL;

    va_start(ap, fmt);
    vsnprintf(s, (size_t)need + 1, fmt, ap);
    va_end(ap);
    *out_len = (size_t)need;
    return s;
}

static int send_400(HttpSocket sock, const char *message) {
    if (!message || !*message) message = "invalid JSON request";
    char *esc = malloc(strlen(message) * 6 + 1);
    if (!esc) return http_security_send_500(sock);
    json_escape(message, strlen(message), esc, strlen(message) * 6 + 1);
    size_t blen = 0;
    char *body = json_body(&blen,
        "{\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\"}}", esc);
    free(esc);
    if (!body) return http_security_send_500(sock);
    char hdr[192];
    int hdr_len = snprintf(hdr, sizeof(hdr),
                           "HTTP/1.1 400 Bad Request\r\n"
                           "Content-Type: application/json\r\n"
                           "Connection: close\r\n"
                           "Content-Length: %zu\r\n\r\n",
                           blen);
    if (hdr_len < 0) { free(body); return -1; }
    int rc = http_write_all(sock, hdr, (size_t)hdr_len);
    if (rc == 0) rc = http_write_all(sock, body, blen);
    free(body);
    return rc == 0 ? hdr_len + (int)blen : -1;
}

static int send_408(HttpSocket sock) {
    static const char body[] =
        "{\"error\":{\"message\":\"request timeout\",\"type\":\"timeout_error\"}}";
    char hdr[160];
    int hdr_len = snprintf(hdr, sizeof(hdr),
                           "HTTP/1.1 408 Request Timeout\r\n"
                           "Content-Type: application/json\r\n"
                           "Connection: close\r\n"
                           "Content-Length: %zu\r\n\r\n",
                           sizeof(body) - 1);
    if (hdr_len < 0) return -1;
    if (http_write_all(sock, hdr, (size_t)hdr_len) != 0) return -1;
    if (http_write_all(sock, body, sizeof(body) - 1) != 0) return -1;
    return hdr_len + (int)sizeof(body) - 1;
}

enum {
    REQ_OK = 0,
    REQ_CLOSED,
    REQ_TIMEOUT,
    REQ_TOO_LARGE,
    REQ_IDLE
};

static int read_request(Http *h, HttpSocket sock, char *buf, size_t cap, size_t *have,
                        size_t *out_len, long idle_budget_ms, long body_budget_ms) {
    size_t total = *have;
    long idle_waited = 0;
    long body_waited = 0;
    for (;;) {
        const char *hdr_end = total >= 4 ? memmem(buf, total, "\r\n\r\n", 4) : NULL;
        if (hdr_end) {
            size_t hdr_limit = (size_t)(hdr_end - buf);
            size_t need = hdr_limit + 4;
            char *cl = find_header(buf, total, hdr_limit, "Content-Length");
            if (cl) {
                long long len = strtoll(cl, NULL, 10);
                free(cl);
                if (len > 0) {
                    if ((unsigned long long)len > (unsigned long long)(cap - need)) {
                        *have = total;
                        return REQ_TOO_LARGE;
                    }
                    need += (size_t)len;
                }
            }
            if (total >= need) {
                *have = total;
                *out_len = need;
                return REQ_OK;
            }
        }

        if (total >= cap) { *have = total; return REQ_TOO_LARGE; }

        ssize_t n = http_read(sock, buf + total, cap - total);
        if (n > 0) { total += (size_t)n; continue; }
        if (n == 0) { *have = total; return REQ_CLOSED; }
        int err = errno;
        if (err == EINTR) continue;
        if (err != EAGAIN && err != EWOULDBLOCK) { *have = total; return REQ_CLOSED; }

        if (total == 0) {
            if (server_is_stopping(h)) return REQ_CLOSED;
            idle_waited += POLL_SLICE_MS;
            if (idle_waited >= idle_budget_ms) return REQ_IDLE;
            continue;
        }
        if (server_is_stopping(h)) { *have = total; return REQ_CLOSED; }
        body_waited += POLL_SLICE_MS;
        if (body_waited >= body_budget_ms) { *have = total; return REQ_TIMEOUT; }
    }
}

#define MAX_STOP_SEQS 8
#define MAX_CHAT_MSGS 32

static const JsonValue *json_member(const JsonValue *obj, const char *key) {
    if (!obj || obj->type != JSON_OBJECT) return NULL;
    for (size_t i = 0; i < obj->object.count; i++)
        if (strcmp(obj->object.keys[i], key) == 0) return &obj->object.values[i];
    return NULL;
}

static int json_num_or_bool(const JsonValue *v, double *out) {
    if (!v) return 0;
    if (v->type == JSON_NUMBER) { *out = v->number; return 1; }
    if (v->type == JSON_BOOL) { *out = v->boolean ? 1.0 : 0.0; return 1; }
    return 0;
}

static long json_clamp_l(double d, long lo, long hi) {
    if (!(d == d)) return lo;
    double span = (double)hi - (double)lo;
    if (d > (double)lo + span) return hi;
    if (d < (double)lo) return lo;
    return (long)d;
}

typedef struct {
    double temperature, top_p;
    int top_k;
    long seed;
    int overridden;
    int settable;
} ReqParams;

static int collect_params(Http *h, const JsonValue *body, ReqParams *p,
                          const char **err) {
    p->temperature = h->def_temperature;
    p->top_p = h->def_top_p;
    p->top_k = h->def_top_k;
    p->seed = h->def_seed;
    p->overridden = 0;
    p->settable = (h->si && h->si->set_params) ? 1 : 0;

    static const char *keys[4] = { "temperature", "top_p", "top_k", "seed" };
    for (int i = 0; i < 4; i++) {
        const JsonValue *v = json_member(body, keys[i]);
        if (!v) continue;
        if (v->type == JSON_NULL) continue;
        double d;
        if (!json_num_or_bool(v, &d)) {
            *err = keys[i];
            return -1;
        }
        p->overridden = 1;
        switch (i) {
        case 0: p->temperature = d > 0.0 ? d : 0.0; break;
        case 1: p->top_p = d; break;
        case 2: p->top_k = (int)json_clamp_l(d, 0, 1000000); break;
        default: p->seed = json_clamp_l(d, -1000000000L, 1000000000L); break;
        }
    }
    return 0;
}

typedef struct { char *seq[MAX_STOP_SEQS]; int n; } StopList;

static void stop_free(StopList *sl) {
    for (int i = 0; i < sl->n; i++) free(sl->seq[i]);
    sl->n = 0;
}

static int collect_stop(const JsonValue *body, StopList *sl, const char **err) {
    memset(sl, 0, sizeof *sl);
    const JsonValue *v = json_member(body, "stop");
    if (!v || v->type == JSON_NULL) return 0;

    const JsonValue *items = NULL;
    size_t nitems = 0;
    char single = 0;
    if (v->type == JSON_STRING) { items = NULL; nitems = 1; single = 1; }
    else if (v->type == JSON_ARRAY) { items = v; nitems = json_array_len(v); single = 0; }
    else { *err = "\"stop\" must be a string or an array of strings"; return -1; }

    for (size_t i = 0; i < nitems; i++) {
        const char *s;
        if (single) {
            s = v->string.data;
        } else {
            const JsonValue *it = json_array_item(items, i);
            if (!it) continue;
            if (it->type != JSON_STRING) {
                *err = "\"stop\" array entries must be strings";
                return -1;
            }
            s = it->string.data;
        }
        if (!s || !*s) continue;
        if (sl->n >= MAX_STOP_SEQS) {
            *err = "too many stop sequences";
            return -1;
        }
        sl->seq[sl->n] = strdup(s);
        if (!sl->seq[sl->n]) { *err = "out of memory"; return -1; }
        sl->n++;
    }
    return 0;
}

static char *cache_identity(const char *prompt, const ReqParams *p,
                            const StopList *sl) {
    size_t flen = 0;
    char *head = json_body(&flen, "v1;t=%.6f;p=%.6f;k=%d;s=%ld;stop=%d",
                           p->temperature, p->top_p, p->top_k, p->seed, sl->n);
    if (!head) return NULL;
    for (int i = 0; i < sl->n; i++) {
        char *grown = json_body(&flen, "%s#%zu:%s", head, strlen(sl->seq[i]),
                                sl->seq[i]);
        if (!grown) { free(head); return NULL; }
        free(head);
        head = grown;
    }
    char *id = json_body(&flen, "%s\001%s", head, prompt ? prompt : "");
    free(head);
    return id;
}

static int apply_stop(const Conn *c, const StopList *sl, size_t *text_len,
                      int *completion_tokens) {
    size_t cut = (size_t)-1;
    for (int i = 0; i < sl->n; i++) {
        size_t m = strlen(sl->seq[i]);
        if (m == 0 || m > *text_len) continue;
        for (size_t off = 0; off + m <= *text_len; off++) {
            if (memcmp(c->pieces + off, sl->seq[i], m) == 0) {
                if (off < cut) cut = off;
                break;
            }
        }
    }
    if (cut == (size_t)-1) return 0;
    *text_len = cut;
    *completion_tokens = tokens_in_prefix(c, cut);
    return 1;
}

static const char *finish_reason(int stopped, int hit_eos) {
    return (stopped || hit_eos) ? "stop" : "length";
}

enum { CONN_CLOSE = 0, CONN_KEEP = 1 };

static int send_json(HttpSocket sock, int keep, const char *extra, const char *body,
                     size_t len) {
    char hdr[256];
    int hdr_len = snprintf(hdr, sizeof(hdr),
                           "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                           "Content-Length: %zu\r\n%sConnection: %s\r\n\r\n",
                           len, extra ? extra : "", keep ? "keep-alive" : "close");
    if (hdr_len < 0) return -1;
    int rc = http_write_all(sock, hdr, (size_t)hdr_len);
    if (rc == 0 && len) rc = http_write_all(sock, body, len);
    return rc;
}

static int http_handle(Conn *c, const char *req, size_t reqlen) {
    Http *h = c->h;
    prism_host *H = h->host;

    char method[16] = "GET", path[512] = "/", version[16] = "HTTP/1.1";
    const char *sp1 = memchr(req, ' ', reqlen);
    if (sp1) {
        size_t mlen = (size_t)(sp1 - req);
        if (mlen >= sizeof(method)) mlen = sizeof(method) - 1;
        memcpy(method, req, mlen);
        method[mlen] = '\0';

        const char *sp2 = memchr(sp1 + 1, ' ', reqlen - (size_t)(sp1 + 1 - req));
        if (sp2) {
            size_t plen = (size_t)(sp2 - sp1 - 1);
            if (plen >= sizeof(path)) plen = sizeof(path) - 1;
            memcpy(path, sp1 + 1, plen);
            path[plen] = '\0';

            const char *eol = memchr(sp2 + 1, '\r', reqlen - (size_t)(sp2 + 1 - req));
            size_t vlen = eol ? (size_t)(eol - (sp2 + 1)) : 0;
            if (vlen) {
                if (vlen >= sizeof(version)) vlen = sizeof(version) - 1;
                memcpy(version, sp2 + 1, vlen);
                version[vlen] = '\0';
            }
        } else {
            size_t plen = reqlen - (size_t)(sp1 + 1 - req);
            if (plen >= sizeof(path)) plen = sizeof(path) - 1;
            memcpy(path, sp1 + 1, plen);
            path[plen] = '\0';
        }
    }

    const char *body = NULL;
    size_t body_len = 0;
    size_t hdr_limit = reqlen;
    const char *hdr_end = memmem(req, reqlen, "\r\n\r\n", 4);
    if (hdr_end) {
        hdr_limit = (size_t)(hdr_end - req);
        body = hdr_end + 4;
        body_len = reqlen - (size_t)(body - req);

        char *cl = find_header(req, reqlen, hdr_limit, "Content-Length");
        if (cl) {
            long content_len = strtol(cl, NULL, 10);
            if (content_len >= 0 && (size_t)content_len < body_len) {
                body_len = (size_t)content_len;
            }
            free(cl);
        }
    }

    int keep = 0;
    char *conn_hdr = find_header(req, reqlen, hdr_limit, "Connection");
    if (!server_is_stopping(h) && strcmp(version, "HTTP/1.0") != 0) {
        keep = !(conn_hdr && strcasecmp(conn_hdr, "close") == 0);
    }
    free(conn_hdr);

    if (!http_security_check_size(reqlen)) {
        http_security_send_413(c->sock);
        return CONN_CLOSE;
    }

    char *auth = find_header(req, reqlen, hdr_limit, "Authorization");
    int auth_ok = http_security_check_key(auth);
    free(auth);
    if (!auth_ok) {
        http_security_send_401(c->sock);
        return CONN_CLOSE;
    }

    if (!http_security_check_rate_limit(c->client_ip)) {
        http_security_send_429(c->sock);
        return CONN_CLOSE;
    }

    if (h->verbose) {
        H->log(H, PRISM_LOG_INFO, "http: %s %s from %s", method, path, c->client_ip);
    }

    char *resp = NULL;
    size_t resp_len = 0;
    const char *model_name = H->cfg(H, "model.path", "prism-model");

    if (strcmp(path, "/health") == 0 || strcmp(path, "/") == 0) {
        resp = json_body(&resp_len, "{\"status\":\"ok\"}");
        if (!resp) { http_security_send_500(c->sock); return CONN_CLOSE; }
    } else if (strcmp(path, "/v1/models") == 0) {
        resp = json_body(&resp_len,
                         "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\","
                         "\"owned_by\":\"prism\"}]}",
                         model_name);
        if (!resp) { http_security_send_500(c->sock); return CONN_CLOSE; }
    } else if (strcmp(path, "/v1/completions") == 0 && body && body_len > 0) {

        char *body_copy = malloc(body_len + 1);
        if (!body_copy) { http_security_send_500(c->sock); return CONN_CLOSE; }
        memcpy(body_copy, body, body_len);
        body_copy[body_len] = '\0';

        JsonValue v;
        if (json_parse(body_copy, body_len, &v) != 0) {
            free(body_copy);
            send_400(c->sock, "invalid JSON request");
            return CONN_CLOSE;
        }

        int stream_int = 0;
        for (size_t i = 0; i < v.object.count; i++) {
            if (strcmp(v.object.keys[i], "stream") == 0) {
                const JsonValue *sv = &v.object.values[i];
                if (sv->type == JSON_BOOL) stream_int = sv->boolean;
                else if (sv->type == JSON_NUMBER) stream_int = (sv->number != 0.0);
                break;
            }
        }

        const char *prompt_value = json_get_string(&v, "prompt", "");
        char *prompt = strdup(prompt_value ? prompt_value : "");
        ReqParams p;
        StopList sl;
        const char *err = NULL;
        if (!prompt) {
            json_free(&v); free(body_copy);
            http_security_send_500(c->sock);
            return CONN_CLOSE;
        }
        if (collect_params(h, &v, &p, &err) != 0) {
            json_free(&v); free(body_copy); free(prompt);
            char msg[96];
            snprintf(msg, sizeof msg, "\"%s\" must be a number", err);
            send_400(c->sock, msg);
            return CONN_CLOSE;
        }
        if (collect_stop(&v, &sl, &err) != 0) {
            json_free(&v); free(body_copy); free(prompt);
            send_400(c->sock, err);
            return CONN_CLOSE;
        }
        if (p.overridden && !p.settable) {
            json_free(&v); free(body_copy); free(prompt); stop_free(&sl);
            send_400(c->sock, "sampler does not support per-request params");
            return CONN_CLOSE;
        }

        if (stream_int && !h->streaming) {
            json_free(&v); free(body_copy); free(prompt); stop_free(&sl);
            send_400(c->sock, "streaming is disabled (http.streaming = 0)");
            return CONN_CLOSE;
        }
        double max_tokens_d = json_get_number(&v, "max_tokens", 128);
        int max_tokens = (int)json_clamp_l(max_tokens_d, 0, 4096);
        if (max_tokens <= 0) max_tokens = 128;
        if (max_tokens > 4096) max_tokens = 4096;

        char *id = cache_identity(prompt, &p, &sl);

        json_free(&v);
        free(body_copy);

        if (!stream_int && id && h->cache && h->cache_state) {
            size_t cached_len = 0;
            char *cached = NULL;
            pthread_mutex_lock(&g_cache_io_mutex);
            char *owned = NULL;
            if (h->cache->lookup(h->cache_state, id, model_name, p.temperature,
                                 max_tokens, &owned, &cached_len) == 0 && owned) {
                cached = malloc(cached_len + 1);
                if (cached) { memcpy(cached, owned, cached_len); cached[cached_len] = 0; }
            }
            pthread_mutex_unlock(&g_cache_io_mutex);
            if (cached) {
                int rc = send_json(c->sock, keep, "X-Cache: HIT\r\n", cached, cached_len);
                free(cached);
                free(id); free(prompt); stop_free(&sl);
                return rc == 0 ? keep : CONN_CLOSE;
            }
        }

        if (stream_int) {
            char stream_id[64];
            snprintf(stream_id, sizeof(stream_id), "cmpl-%ld", H->now_ms(H));
            sse_init(&c->sse, c->sock, stream_id);
            c->sse.is_completion = 1;
            if (sse_start(&c->sse) != 0) {
                free(id); free(prompt); stop_free(&sl);
                return CONN_CLOSE;
            }
            conn_generate(h, c, prompt, max_tokens, p.temperature, p.top_p,
                          p.top_k, p.seed, NULL);
            sse_send_finish(&c->sse, c->hit_eos ? "stop" : "length", model_name);
            sse_send_done(&c->sse);
            free(id); free(prompt); stop_free(&sl);
            return CONN_CLOSE;
        }

        int prompt_tokens = 0;
        conn_generate(h, c, prompt, max_tokens, p.temperature, p.top_p, p.top_k,
                      p.seed, &prompt_tokens);

        size_t text_len = c->npieces;
        int completion_tokens = c->token_count;
        int stopped = apply_stop(c, &sl, &text_len, &completion_tokens);
        const char *fr = finish_reason(stopped, c->hit_eos);

        char *esc = malloc(text_len * 6 + 1);
        if (!esc) {
            free(id); free(prompt); stop_free(&sl);
            http_security_send_500(c->sock);
            return CONN_CLOSE;
        }
        json_escape(c->pieces, text_len, esc, text_len * 6 + 1);

        resp = json_body(&resp_len,
                         "{\"id\":\"cmpl-1\",\"object\":\"text_completion\","
                         "\"model\":\"%s\",\"choices\":[{\"index\":0,\"text\":\"%s\","
                         "\"finish_reason\":\"%s\"}],"
                         "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                         model_name, esc, fr, prompt_tokens, completion_tokens,
                         prompt_tokens + completion_tokens);
        free(esc);
        if (!resp) {
            free(id); free(prompt); stop_free(&sl);
            http_security_send_500(c->sock);
            return CONN_CLOSE;
        }

        if (id && h->cache && h->cache_state && resp_len > 0) {
            pthread_mutex_lock(&g_cache_io_mutex);
            h->cache->store(h->cache_state, id, model_name, p.temperature, max_tokens,
                            resp, resp_len);
            pthread_mutex_unlock(&g_cache_io_mutex);
        }
        free(id);
        free(prompt);
        stop_free(&sl);
    } else if (strcmp(path, "/v1/chat/completions") == 0 && body && body_len > 0) {

        char *body_copy = malloc(body_len + 1);
        if (!body_copy) { http_security_send_500(c->sock); return CONN_CLOSE; }
        memcpy(body_copy, body, body_len);
        body_copy[body_len] = '\0';

        JsonValue v;
        if (json_parse(body_copy, body_len, &v) != 0) {
            free(body_copy);
            send_400(c->sock, "invalid JSON request");
            return CONN_CLOSE;
        }

        const JsonValue *messages = json_get_array(&v, "messages");

        int stream_int = 0;
        for (size_t i = 0; i < v.object.count; i++) {
            if (strcmp(v.object.keys[i], "stream") == 0) {
                const JsonValue *sv = &v.object.values[i];
                if (sv->type == JSON_BOOL) {
                    stream_int = sv->boolean;
                } else if (sv->type == JSON_NUMBER) {
                    stream_int = (sv->number != 0.0);
                }
                break;
            }
        }
        double max_tokens_d = json_get_number(&v, "max_tokens", 128);
        int max_tokens = (int)json_clamp_l(max_tokens_d, 0, 4096);
        if (max_tokens <= 0) max_tokens = 128;
        if (max_tokens > 4096) max_tokens = 4096;

        ReqParams p;
        StopList sl;
        const char *err = NULL;
        if (collect_params(h, &v, &p, &err) != 0) {
            json_free(&v); free(body_copy);
            char msg[96];
            snprintf(msg, sizeof msg, "\"%s\" must be a number", err);
            send_400(c->sock, msg);
            return CONN_CLOSE;
        }
        if (collect_stop(&v, &sl, &err) != 0) {
            json_free(&v); free(body_copy);
            send_400(c->sock, err);
            return CONN_CLOSE;
        }
        if (p.overridden && !p.settable) {
            json_free(&v); free(body_copy); stop_free(&sl);
            send_400(c->sock, "sampler does not support per-request params");
            return CONN_CLOSE;
        }

        if (stream_int && !h->streaming) {
            json_free(&v); free(body_copy); stop_free(&sl);
            send_400(c->sock, "streaming is disabled (http.streaming = 0)");
            return CONN_CLOSE;
        }

        const char *roles[MAX_CHAT_MSGS];
        const char *contents[MAX_CHAT_MSGS];
        int nmsg = 0;
        int too_many = 0;
        if (messages) {
            size_t n_msgs = json_array_len(messages);
            for (size_t i = 0; i < n_msgs; i++) {
                const JsonValue *msg = json_array_item(messages, i);
                if (!msg || msg->type != JSON_OBJECT) continue;
                const char *content = json_get_string(msg, "content", "");
                if (!content || !*content) continue;
                if (nmsg >= MAX_CHAT_MSGS) { too_many = 1; break; }
                const char *role = json_get_string(msg, "role", "user");
                roles[nmsg] = (role && *role) ? role : "user";
                contents[nmsg] = content;
                nmsg++;
            }
        }

        const char *tpl = H->cfg(H, "chat.template", PRISM_CHAT_TPL_PLAIN);
        char *prompt_buf = NULL;
        size_t prompt_len = 0;
        int rc400 = 0;
        const char *why = "";
        if (too_many) {
            rc400 = 1; why = "too many messages";
        } else if (!prism_chat_template_is_known(tpl)) {
            rc400 = 1; why = "unknown chat.template";
        } else {
            size_t cap = 4096;
            for (;;) {
                char *buf = malloc(cap);
                if (!buf) { rc400 = -1; break; }
                int got = prism_chat_render(buf, cap, tpl, roles, contents, nmsg);
                if (got >= 0) { prompt_buf = buf; prompt_len = (size_t)got; break; }
                free(buf);
                if (got == -2) { rc400 = 1; why = "unknown chat.template"; break; }
                if (cap >= 65536) { rc400 = 1; why = "rendered prompt too long"; break; }
                cap *= 2;
            }
        }
        if (rc400 == -1) {
            json_free(&v); free(body_copy); stop_free(&sl);
            http_security_send_500(c->sock);
            return CONN_CLOSE;
        }
        if (rc400) {
            json_free(&v); free(body_copy); stop_free(&sl);
            char msg[96];
            snprintf(msg, sizeof msg, "%s (max %d)", why, MAX_CHAT_MSGS);
            send_400(c->sock, too_many ? msg : why);
            return CONN_CLOSE;
        }

        json_free(&v);
        free(body_copy);

        if (h->verbose)
            H->log(H, PRISM_LOG_DEBUG, "http: chat prompt: %d message(s), %zu byte(s)",
                   nmsg, prompt_len);

        char *id = cache_identity(prompt_buf, &p, &sl);

        if (!stream_int && id && h->cache && h->cache_state) {
            size_t cached_len = 0;
            pthread_mutex_lock(&g_cache_io_mutex);
            char *owned = NULL;
            if (h->cache->lookup(h->cache_state, id, model_name, p.temperature,
                                 max_tokens, &owned, &cached_len) == 0 && owned) {
                resp = malloc(cached_len + 1);
                if (resp) { memcpy(resp, owned, cached_len); resp[cached_len] = 0; }
                resp_len = cached_len;
            }
            pthread_mutex_unlock(&g_cache_io_mutex);
            if (resp) {
                int rc = send_json(c->sock, keep, "X-Cache: HIT\r\n", resp, resp_len);
                free(resp); free(id); free(prompt_buf); stop_free(&sl);
                return rc == 0 ? keep : CONN_CLOSE;
            }
        }

        if (stream_int) {
            char stream_id[64];
            snprintf(stream_id, sizeof(stream_id), "chatcmpl-%ld", H->now_ms(H));

            sse_init(&c->sse, c->sock, stream_id);
            if (sse_start(&c->sse) != 0) {
                free(id); free(prompt_buf); stop_free(&sl);
                return CONN_CLOSE;
            }

            conn_generate(h, c, prompt_buf, max_tokens, p.temperature, p.top_p,
                          p.top_k, p.seed, NULL);

            sse_send_finish(&c->sse, c->hit_eos ? "stop" : "length", model_name);
            sse_send_done(&c->sse);

            free(id); free(prompt_buf); stop_free(&sl);
            return CONN_CLOSE;
        }

        int prompt_tokens = 0;
        conn_generate(h, c, prompt_buf, max_tokens, p.temperature, p.top_p,
                      p.top_k, p.seed, &prompt_tokens);

        size_t text_len = c->npieces;
        int completion_tokens = c->token_count;
        int stopped = apply_stop(c, &sl, &text_len, &completion_tokens);
        const char *fr = finish_reason(stopped, c->hit_eos);

        char *esc = malloc(text_len * 6 + 1);
        if (!esc) {
            free(id); free(prompt_buf); stop_free(&sl);
            http_security_send_500(c->sock);
            return CONN_CLOSE;
        }
        json_escape(c->pieces, text_len, esc, text_len * 6 + 1);

        resp = json_body(&resp_len,
                         "{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion\","
                         "\"model\":\"%s\",\"choices\":[{\"index\":0,"
                         "\"message\":{\"role\":\"assistant\",\"content\":\"%s\"},"
                         "\"finish_reason\":\"%s\"}],"
                         "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                         model_name, esc, fr, prompt_tokens, completion_tokens,
                         prompt_tokens + completion_tokens);
        free(esc);
        if (!resp) {
            free(id); free(prompt_buf); stop_free(&sl);
            http_security_send_500(c->sock);
            return CONN_CLOSE;
        }

        if (id && h->cache && h->cache_state && resp_len > 0) {
            pthread_mutex_lock(&g_cache_io_mutex);
            h->cache->store(h->cache_state, id, model_name, p.temperature, max_tokens,
                            resp, resp_len);
            pthread_mutex_unlock(&g_cache_io_mutex);
        }
        free(id);
        free(prompt_buf);
        stop_free(&sl);
    } else if (strcmp(path, "/v1/cache/stats") == 0) {

        long long hits = 0, misses = 0;
        size_t entries = 0, memory = 0;
        if (h->cache && h->cache_state) {
            pthread_mutex_lock(&g_cache_io_mutex);
            h->cache->stats(h->cache_state, &hits, &misses, &entries, &memory);
            pthread_mutex_unlock(&g_cache_io_mutex);
        }
        resp = json_body(&resp_len,
            "{\"hits\":%lld,\"misses\":%lld,\"hit_rate\":%.4f,"
            "\"entries\":%zu,\"memory_bytes\":%zu,"
            "\"memory_mb\":%.2f}",
            hits, misses,
            (hits + misses) > 0 ? (double)hits / (hits + misses) : 0.0,
            entries, memory, memory / (1024.0 * 1024.0));
        if (!resp) { http_security_send_500(c->sock); return CONN_CLOSE; }
    } else {

        static const char err_body[] = "404: unknown path";
        char hdr[160];
        int hdr_len = snprintf(hdr, sizeof(hdr),
                               "HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\n"
                               "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                               sizeof(err_body) - 1);
        if (http_write_all(c->sock, hdr, (size_t)hdr_len) == 0)
            http_write_all(c->sock, err_body, sizeof(err_body) - 1);
        return CONN_CLOSE;
    }

    int rc = send_json(c->sock, keep, NULL, resp, resp_len);
    free(resp);
    return rc == 0 ? keep : CONN_CLOSE;
}

static void *conn_thread(void *arg) {
    Conn *c = arg;
    Http *h = c->h;
    if (http_socket_open(&c->sock, h->tls) != 0) goto done;
    size_t cap = http_security_get_max_size();
    if (cap > 1048576) cap = 1048576;
    char *buf = malloc(cap + 1);
    size_t have = 0;
    int first = 1;

    if (!buf) {
        http_security_send_500(c->sock);
    } else {
        while (!server_is_stopping(h)) {

            size_t reqlen = 0;
            long idle = first ? h->recv_timeout_ms : h->keepalive_idle_ms;
            int rr = read_request(h, c->sock, buf, cap, &have, &reqlen, idle,
                                  h->recv_timeout_ms);
            if (rr == REQ_OK) {

                size_t rest = have > reqlen ? have - reqlen : 0;
                char saved = rest ? buf[reqlen] : '\0';
                buf[reqlen] = '\0';
                int keep = http_handle(c, buf, reqlen);
                if (rest) buf[reqlen] = saved;
                note_transaction(h);
                first = 0;
                if (keep != CONN_KEEP) break;

                if (rest) memmove(buf, buf + reqlen, rest);
                have = rest;
                continue;
            }
            if (rr == REQ_TOO_LARGE) {
                h->host->log(h->host, PRISM_LOG_DEBUG,
                              "io.http: request exceeds size limit, sending 413");
                http_security_send_413(c->sock);
                note_transaction(h);
            } else if (rr == REQ_TIMEOUT) {
                h->host->log(h->host, PRISM_LOG_DEBUG,
                              "io.http: recv timeout mid-request, sending 408");
                send_408(c->sock);
                note_transaction(h);
            }

            break;
        }
    }

    free(buf);
done:
    free(c->pieces);
    free(c->tok_end);
    http_socket_close(c->sock);
    free(c);

    pthread_mutex_lock(&h->live_mtx);
    sem_post(&h->slot_gate);
    h->live--;
    if (h->live <= 0) pthread_cond_broadcast(&h->live_cv);
    pthread_mutex_unlock(&h->live_mtx);
    return NULL;
}

static int http_run(void *st, const char *prompt) {
    (void)prompt;
    Http *h = st;
    prism_host *H = h->host;

    signal(SIGPIPE, SIG_IGN);

    const char *api_keys = H->cfg(H, "http.api_keys", "");
    int n_api_keys = http_security_init_keys(api_keys);
    if (n_api_keys > 0) {
        H->log(H, PRISM_LOG_INFO, "io.http: loaded %d API key(s)", n_api_keys);
    } else {
        H->log(H, PRISM_LOG_INFO, "io.http: no API keys configured (open access)");
    }

    double rate_per_sec = H->cfg_num(H, "http.rate_per_sec", 10.0);
    double rate_burst = H->cfg_num(H, "http.rate_burst", 20.0);
    http_security_init_rate_limit(rate_per_sec, rate_burst);

    size_t max_size = (size_t)H->cfg_int(H, "http.max_request_bytes", 1048576);
    http_security_init_size_limit(max_size);

    int recv_timeout = (int)H->cfg_int(H, "http.recv_timeout_ms", 30000);
    int send_timeout = (int)H->cfg_int(H, "http.send_timeout_ms", 120000);
    http_security_init_timeouts(recv_timeout, send_timeout);
    h->recv_timeout_ms = recv_timeout > 0 ? recv_timeout : POLL_SLICE_MS;

    h->max_requests = (int)H->cfg_int(H, "http.max_requests", 0);
    h->max_threads = (int)H->cfg_int(H, "http.max_threads", 8);
    if (h->max_threads < 1) h->max_threads = 1;
    if (h->max_threads > 256) h->max_threads = 256;
    h->keepalive_idle_ms = H->cfg_int(H, "http.keepalive_idle_ms", 5000);
    if (h->keepalive_idle_ms < POLL_SLICE_MS) h->keepalive_idle_ms = POLL_SLICE_MS;
    if (tls_init(H, h->max_threads, &h->tls) != 0) return 1;

    if (sem_init(&h->slot_gate, 0, (unsigned)h->max_threads) != 0) {
        H->log(H, PRISM_LOG_ERROR, "io.http: cannot init slot semaphore");
        return 1;
    }
    pthread_mutex_init(&h->live_mtx, NULL);
    pthread_cond_init(&h->live_cv, NULL);
    h->live = 0;
    h->served = 0;
    __atomic_store_n(&h->shutdown, 0, __ATOMIC_SEQ_CST);

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        H->log(H, PRISM_LOG_ERROR, "io.http: cannot create socket");
        return 1;
    }

    int yes = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in addr = { .sin_family = AF_INET, .sin_port = 0 };
    addr.sin_port = htons((uint16_t)H->cfg_int(H, "http.port", 8080));
    const char *host = H->cfg(H, "http.host", "127.0.0.1");
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        H->log(H, PRISM_LOG_ERROR, "io.http: invalid host %s", host);
        close(fd);
        return 1;
    }

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        H->log(H, PRISM_LOG_ERROR, "io.http: cannot bind %s:%d (already running?)",
               host, (int)H->cfg_int(H, "http.port", 8080));
        close(fd);
        return 1;
    }
    socklen_t addr_len = sizeof(addr);
    if (getsockname(fd, (struct sockaddr *)&addr, &addr_len) != 0) {
        H->log(H, PRISM_LOG_ERROR, "io.http: cannot determine listener address");
        close(fd);
        return 1;
    }

    int backlog = h->max_threads * 2;
    if (backlog < 8) backlog = 8;
    if (backlog > 128) backlog = 128;
    if (listen(fd, backlog) != 0) {
        H->log(H, PRISM_LOG_ERROR, "io.http: cannot listen");
        close(fd);
        return 1;
    }

    struct timeval atv = { .tv_sec = 0, .tv_usec = POLL_SLICE_MS * 1000 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &atv, sizeof(atv));

    H->log(H, PRISM_LOG_INFO,
           "io.http: serving on %s://%s:%d (v1/completions, v1/chat/completions, v1/models, auth=%s, rate=%.0f/%.0f, threads=%d, template=%s)",
           h->tls ? "https" : "http", host, (int)ntohs(addr.sin_port),
           n_api_keys > 0 ? "on" : "off",
           rate_per_sec, rate_burst, h->max_threads,
           H->cfg(H, "chat.template", PRISM_CHAT_TPL_PLAIN));

    while (!server_is_stopping(h)) {

        int sw;
        do { sw = sem_wait(&h->slot_gate); } while (sw != 0 && errno == EINTR);
        if (sw != 0) {
            H->log(H, PRISM_LOG_ERROR, "io.http: slot semaphore failed (%s), stopping",
                   strerror(errno));
            break;
        }
        if (server_is_stopping(h)) { sem_post(&h->slot_gate); break; }

        int cs = accept(fd, NULL, NULL);
        if (cs < 0) {
            sem_post(&h->slot_gate);
            int err = errno;
            if (err == EINTR || err == EAGAIN || err == EWOULDBLOCK ||
                err == ECONNABORTED) continue;
            H->log(H, PRISM_LOG_ERROR, "io.http: accept failed (%s), stopping",
                   strerror(err));
            break;
        }

        Conn *c = calloc(1, sizeof *c);
        if (!c) {
            if (!h->tls) http_security_send_500((HttpSocket){.fd = cs});
            close(cs);
            sem_post(&h->slot_gate);
            continue;
        }
        c->h = h;
        c->sock.fd = cs;
        c->cappieces = 1024;
        c->pieces = malloc(c->cappieces);
        if (!c->pieces) {
            if (!h->tls) http_security_send_500(c->sock);
            free(c);
            close(cs);
            sem_post(&h->slot_gate);
            continue;
        }
        c->pieces[0] = '\0';
        if (get_client_ip(cs, c->client_ip, sizeof(c->client_ip)) != 0)
            strncpy(c->client_ip, "unknown", sizeof(c->client_ip) - 1);

        http_security_apply_timeouts(cs);
        struct timeval rtv = { .tv_sec = 0, .tv_usec = POLL_SLICE_MS * 1000 };
        setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));

        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);

        pthread_mutex_lock(&h->live_mtx);
        h->live++;
        pthread_mutex_unlock(&h->live_mtx);
        int prc = pthread_create(&th, &attr, conn_thread, c);
        pthread_attr_destroy(&attr);
        if (prc != 0) {
            pthread_mutex_lock(&h->live_mtx);
            h->live--;
            pthread_mutex_unlock(&h->live_mtx);
            H->log(H, PRISM_LOG_ERROR, "io.http: cannot spawn connection thread (%s)",
                   strerror(prc));
            if (!h->tls) http_security_send_500(c->sock);
            close(cs);
            free(c->pieces);
            free(c);
            sem_post(&h->slot_gate);
        }
    }

    close(fd);
    pthread_mutex_lock(&h->live_mtx);
    while (h->live > 0)
        pthread_cond_wait(&h->live_cv, &h->live_mtx);
    pthread_mutex_unlock(&h->live_mtx);

    H->log(H, PRISM_LOG_INFO, "io.http: served %d transaction(s)",
           __atomic_load_n(&h->served, __ATOMIC_SEQ_CST));
    sem_destroy(&h->slot_gate);
    pthread_mutex_destroy(&h->live_mtx);
    pthread_cond_destroy(&h->live_cv);
    return 0;
}

static const prism_io_iface IFACE = { .abi = PRISM_ABI, .run = http_run };

static int hti_init(prism_plugin *self, prism_host *host) {
    Http *h = calloc(1, sizeof(*h));
    if (!h) return -1;
    h->host = host;
    h->streaming = 1;
    self->state = h;
    return host->provide(host, "io.http", &IFACE, h);
}

static int hti_start(prism_plugin *self) {
    Http *h = self->state;
    prism_host *H = h->host;

    prism_service *ls = H->require(H, H->cfg(H, "loop.active", "loop.generate"));
    if (!ls) return -1;
    h->li = ls->iface;
    h->lst = ls->state;

    prism_service *ts = H->require(H, H->cfg(H, "tokenizer.active", "tok.byte"));
    if (ts) { h->ti = ts->iface; h->tst = ts->state; }

    prism_service *ss = H->require(H, H->cfg(H, "sampler.active", "sampler.basic"));
    if (ss) { h->si = ss->iface; h->sst = ss->state; }

    h->verbose = (int)H->cfg_int(H, "http.verbose", 0);
    h->streaming = (int)H->cfg_int(H, "http.streaming", 1);
    h->def_temperature = H->cfg_num(H, "sampler.temperature", 1.0);
    h->def_top_p = H->cfg_num(H, "sampler.top_p", 1.0);
    h->def_top_k = (int)H->cfg_int(H, "sampler.top_k", 0);
    h->def_seed = (long)H->cfg_int(H, "sampler.seed", 0);

    const char *tpl = H->cfg(H, "chat.template", PRISM_CHAT_TPL_PLAIN);
    if (!prism_chat_template_is_known(tpl))
        H->log(H, PRISM_LOG_WARN,
               "io.http: chat.template=%s is unknown; chat requests will 400 "
               "(use plain, chatml or llama3)", tpl);

    const char *loop_active = H->cfg(H, "loop.active", "loop.generate");
    h->batch_mode = (strcmp(loop_active, "loop.batch") == 0);
    if (h->batch_mode) {
        H->log(H, PRISM_LOG_INFO, "io.http: batch mode enabled (loop.active=loop.batch)");

    }

    const char *bootlist = H->cfg(H, "boot.plugins", "*");
    prism_service *cs = NULL;
    if (!bootlist || !strcmp(bootlist, "*") || strstr(bootlist, "cache.response"))
        cs = H->require(H, "cache.response");
    if (cs && cs->iface) {
        h->cache = (const cache_response_iface_t *)cs->iface;
        h->cache_state = cs->state;
        H->log(H, PRISM_LOG_INFO, "io.http: response cache enabled");
    } else {
        h->cache = NULL;
        h->cache_state = NULL;
    }

    return H->on(H, "token", http_on_token, h);
}

static void hti_stop(prism_plugin *self) {
    Http *h = self->state;
    if (h) {
        tls_cleanup(h->tls);
        http_security_free_keys();
        http_security_free_rate_limit();
        free(h);
    }
}

const prism_plugin *prism_plugin__io_http(void) {
    static prism_plugin p = {
        .abi = PRISM_ABI, .name = "io.http", .version = "0.3.0",
        .layer = PRISM_LAYER_IO, .priority = 101,
        .init = hti_init, .start = hti_start, .stop = hti_stop,
    };
    return &p;
}
