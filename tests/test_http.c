#define _GNU_SOURCE
#include "prism/prism.h"

#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>

#define PORT 18080
#define TX_TOTAL 30

#define TOKEN_STALL_US (20 * 1000)
#define FAST_BUDGET_MS 300
#define BURST_BUDGET_MS 3000

static int g_tx;

static void tx_done(void) { __atomic_fetch_add(&g_tx, 1, __ATOMIC_SEQ_CST); }

static uint32_t rs = 42;
static float frand(void) {
    rs = rs * 1664525u + 1013904223u;
    return (float)(rs >> 9) / 4194304.0f - 1.0f;
}

static void wblock(FILE *f, size_t n, float scale, int ones) {
    for (size_t i = 0; i < n; i++) {
        float v = ones ? 1.0f : frand() * scale;
        fwrite(&v, 4, 1, f);
    }
}

static int write_model(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    const int32_t magic = 0x616b3432, version = 1, shared = 1;
    const int32_t dim = 64, hidden = 128, nl = 2, nh = 8, nkv = 4, vocab = 256, seq = 64;
    const int32_t hyper[7] = { dim, hidden, nl, nh, nkv, vocab, seq };
    fwrite(&magic, 4, 1, f);
    fwrite(&version, 4, 1, f);
    fwrite(hyper, 4, 7, f);
    fwrite(&shared, 4, 1, f);
    int head = dim / nh;
    wblock(f, (size_t)vocab * dim, 0.1f, 0);
    wblock(f, (size_t)nl * dim, 0, 1);
    wblock(f, (size_t)nl * dim * dim, 0.05f, 0);
    wblock(f, (size_t)nl * dim * nkv * head, 0.05f, 0);
    wblock(f, (size_t)nl * dim * nkv * head, 0.05f, 0);
    wblock(f, (size_t)nl * dim * dim, 0.05f, 0);
    wblock(f, (size_t)nl * dim, 0, 1);
    wblock(f, (size_t)nl * hidden * dim, 0.05f, 0);
    wblock(f, (size_t)nl * dim * hidden, 0.05f, 0);
    wblock(f, (size_t)nl * hidden * dim, 0.05f, 0);
    wblock(f, (size_t)dim, 0, 1);
    wblock(f, (size_t)seq * head, 0, 0);
    fclose(f);
    return 0;
}

static prism_runtime *g_rt;
static prism_host *g_h;

static void *server_thread(void *ud) {
    (void)ud;
    prism_service *io = g_h->require(g_h, "io.http");
    assert(io);
    ((const prism_io_iface *)io->iface)->run(io->state, NULL);
    return NULL;
}

static volatile int g_stall_tokens;
static volatile int g_token_events;
static volatile int g_gen_returned;

static void stall_on_token(void *ud, const prism_event *ev) {
    (void)ud;
    (void)ev;
    if (!__atomic_load_n(&g_stall_tokens, __ATOMIC_ACQUIRE)) return;
    __atomic_add_fetch(&g_token_events, 1, __ATOMIC_SEQ_CST);
    usleep(TOKEN_STALL_US);
}

static int connect_port(void) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a = { .sin_family = AF_INET };
    a.sin_port = htons(PORT);
    a.sin_addr.s_addr = inet_addr("127.0.0.1");
    assert(connect(s, (struct sockaddr *)&a, sizeof a) == 0 &&
           "connect failed: has the server already spent its max_requests?");
    return s;
}

static void write_all_client(int s, const char *p, size_t len) {
    while (len) {
        ssize_t w = write(s, p, len);
        assert(w > 0);
        p += w;
        len -= (size_t)w;
    }
}

static long now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static int build_post(char *req, size_t cap, const char *path, const char *payload,
                      int keep_alive) {
    int n = snprintf(req, cap,
                     "POST %s HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                     "Content-Length: %zu\r\nConnection: %s\r\n\r\n%s",
                     path, strlen(payload), keep_alive ? "keep-alive" : "close", payload);
    assert(n > 0 && (size_t)n < cap);
    return n;
}

static int build_get(char *req, size_t cap, const char *path) {
    int n = snprintf(req, cap,
                     "GET %s HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n", path);
    assert(n > 0 && (size_t)n < cap);
    return n;
}

static int transact(const char *req, char *buf, size_t cap, long *ms) {
    long t0 = ms ? now_ms() : 0;
    int s = connect_port();
    write_all_client(s, req, strlen(req));
    int total = 0, r;
    while ((r = (int)recv(s, buf + total, cap - (size_t)total - 1, 0)) > 0)
        total += r;
    assert(r == 0 && "recv error / buffer exhausted");
    close(s);
    buf[total] = 0;
    tx_done();
    if (ms) *ms = now_ms() - t0;
    return total;
}

typedef struct {
    int sock;
    char *buf;
    size_t cap;
    size_t n, used;
} Ka;

static void ka_init(Ka *k, int sock, char *buf, size_t cap) {
    k->sock = sock;
    k->buf = buf;
    k->cap = cap;
    k->n = k->used = 0;
}

static long header_content_length(const char *base, size_t hlen) {
    for (size_t i = 0; i + 15 < hlen; i++)
        if (base[i] == '\n' && strncmp(base + i + 1, "Content-Length:", 15) == 0)
            return strtol(base + i + 16, NULL, 10);
    return -1;
}

static int ka_next(Ka *k, char *out, size_t outcap) {
    long stop_at = now_ms() + 15000;
    for (;;) {
        k->buf[k->n] = '\0';
        char *base = k->buf + k->used;
        size_t avail = k->n - k->used;
        char *sep = avail >= 4 ? (char *)memmem(base, avail, "\r\n\r\n", 4) : NULL;
        if (sep) {
            size_t hdr = (size_t)(sep - base);
            long cl = header_content_length(base, hdr);
            assert(cl >= 0 && "no Content-Length in a keep-alive response");
            size_t want = hdr + 4 + (size_t)cl;
            if (avail >= want) {
                assert(want + 1 < outcap && "response larger than the reader");
                memcpy(out, base, want);
                out[want] = '\0';
                k->used += want;
                tx_done();
                return (int)want;
            }
        }
        assert(now_ms() < stop_at && "response never arrived");
        if (k->used) {
            memmove(k->buf, base, avail);
            k->n = avail;
            k->used = 0;
            continue;
        }
        assert(k->n + 1 < k->cap && "response buffer exhausted");
        ssize_t r = recv(k->sock, k->buf + k->n, k->cap - k->n - 1, 0);
        assert(r > 0 && "server closed a keep-alive connection early");
        k->n += (size_t)r;
    }
}

static int transact_on(Ka *k, const char *req, char *out, size_t outcap) {
    write_all_client(k->sock, req, strlen(req));
    return ka_next(k, out, outcap);
}

static char *http_post(const char *path, const char *payload, int *outlen) {
    char req[8192], buf[16384];
    build_post(req, sizeof req, path, payload, 0);
    transact(req, buf, sizeof buf, NULL);
    char *body = strstr(buf, "\r\n\r\n");
    assert(body && "no HTTP body in response");
    body += 4;
    *outlen = (int)strlen(body);
    return strdup(body);
}

static int json_string_field(const char *body, const char *key, char *out, size_t cap) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\":\"", key);
    const char *p = strstr(body, pat);
    if (!p) { out[0] = '\0'; return 0; }
    p += strlen(pat);
    size_t k = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) p++;
        if (k + 1 >= cap) break;
        out[k++] = *p++;
    }
    out[k] = '\0';
    return 1;
}

static void *long_generation(void *ud) {
    char *buf = ud;
    char req[1024];
    build_post(req, sizeof req, "/v1/completions",
               "{\"prompt\":\"concurrency stall probe\",\"max_tokens\":32,"
               "\"temperature\":0}", 0);
    transact(req, buf, 16384, NULL);
    __atomic_store_n(&g_gen_returned, 1, __ATOMIC_SEQ_CST);
    return NULL;
}

typedef struct {
    char req[512];
    char body[8192];
    long ms;
} Burst;

static void *burst_thread(void *p) {
    Burst *b = p;
    transact(b->req, b->body, sizeof b->body, &b->ms);
    return NULL;
}

int main(void) {
    assert(write_model("/tmp/prism-http.bin") == 0);

    char *args[] = {
        "test_http",
        "--boot.plugins", "kernel.ref,model.llama2c,tok.byte,sampler.basic,loop.generate,io.http,cache.response",
        "--model.path", "/tmp/prism-http.bin",
        "--tokenizer.active", "tok.byte",
        "--sampler.temperature", "0",
        "--generate.max_new", "16",
        "--http.port", "18080",
        "--http.max_requests", "30",
        "--http.max_threads", "4",

        "--http.rate_burst", "100",
        "--log.level", "warn",
        NULL,
    };
    int nargs = 0;
    while (args[nargs]) nargs++;
    g_rt = prism_boot(nargs, args);
    assert(g_rt);
    g_h = prism_runtime_host(g_rt);
    assert(g_h->on(g_h, "token", stall_on_token, NULL) == 0);

    pthread_t th;
    assert(pthread_create(&th, NULL, server_thread, NULL) == 0);
    usleep(200 * 1000);

    char buf[65536];
    char req[2048];
    int len;
    char *body;

    {
        long ms = 0;
        build_get(req, sizeof req, "/v1/models");
        int total = transact(req, buf, sizeof buf, &ms);
        assert(total > 0);
        assert(strstr(buf, "\"object\":\"list\"") && "/v1/models");
        printf("1  models: OK (%d bytes, %ld ms)\n", total, ms);
    }

    body = http_post("/v1/completions", "{\"prompt\":\"hi\",\"max_tokens\":8}", &len);
    printf("2  completions: %s\n", body);
    assert(strstr(body, "\"object\":\"text_completion\""));
    assert(strstr(body, "\"text\":\""));
    assert(strstr(body, "\"finish_reason\":\"length\""));
    assert(strstr(body, "\"completion_tokens\":8") && "max_tokens must be honored");
    free(body);

    body = http_post("/v1/chat/completions",
                     "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"max_tokens\":6}",
                     &len);
    printf("3  chat: %s\n", body);
    assert(strstr(body, "\"object\":\"chat.completion\""));
    assert(strstr(body, "\"role\":\"assistant\""));
    assert(strstr(body, "\"content\":\""));
    assert(strstr(body, "\"completion_tokens\":6") && "max_tokens must be honored");
    assert(strstr(body, "\"prompt_tokens\":5") && "plain template must keep the old prompt");
    free(body);

    {
        const char *payload = "{\"prompt\":\"split packet regression\",\"max_tokens\":8}";
        build_post(req, sizeof req, "/v1/completions", payload, 0);
        size_t hdrs = (size_t)(strlen(req) - strlen(payload));
        size_t first = hdrs + strlen(payload) / 2;

        int s = connect_port();
        assert(write(s, req, first) == (ssize_t)first);
        usleep(100 * 1000);
        size_t rest = strlen(req) - first;
        assert(write(s, req + first, rest) == (ssize_t)rest);

        int total = 0, r;
        while ((r = (int)recv(s, buf + total, sizeof buf - (size_t)total - 1, 0)) > 0)
            total += r;
        assert(r == 0);
        close(s);
        buf[total] = 0;
        tx_done();
        assert(strstr(buf, "200 OK") && "split request must still yield 200");
        assert(strstr(buf, "\"object\":\"text_completion\""));
        assert(strstr(buf, "\"completion_tokens\":8") && "split body must parse fully");
        printf("4  split-request: OK (%d bytes across 2 segments)\n", total);
    }

    {
        const char *payload =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"length check\"}],"
            "\"max_tokens\":60}";
        build_post(req, sizeof req, "/v1/chat/completions", payload, 0);
        int total = transact(req, buf, sizeof buf, NULL);
        char *sep = strstr(buf, "\r\n\r\n");
        assert(sep && "no HTTP body in response");
        size_t body_got = (size_t)total - (size_t)(sep - buf) - 4;
        long body_claimed = header_content_length(buf, (size_t)(sep - buf));
        printf("5  content-length: advertised %ld, received %zu\n", body_claimed, body_got);
        assert(body_claimed >= 0 && "no Content-Length header");
        assert((size_t)body_claimed == body_got &&
               "Content-Length must equal body bytes actually sent");
        assert(strstr(buf, "\"object\":\"chat.completion\""));
    }

    {
        const char *payload = "{\"prompt\":\"hi\",\"max_tokens\":8}";
        build_post(req, sizeof req, "/v1/completions", payload, 0);
        int total = transact(req, buf, sizeof buf, NULL);
        assert(total > 0);
        printf("6  cache-retest: %s\n", buf);
        assert(strstr(buf, "X-Cache: HIT") && "repeated completions must hit cache");
        assert(strstr(buf, "\"completion_tokens\":8"));
    }

    {
        static char genbuf[16384];
        __atomic_store_n(&g_token_events, 0, __ATOMIC_SEQ_CST);
        __atomic_store_n(&g_gen_returned, 0, __ATOMIC_SEQ_CST);
        __atomic_store_n(&g_stall_tokens, 1, __ATOMIC_RELEASE);

        pthread_t gen;
        assert(pthread_create(&gen, NULL, long_generation, genbuf) == 0);

        long deadline = now_ms() + 15000;
        while (!__atomic_load_n(&g_token_events, __ATOMIC_ACQUIRE) && now_ms() < deadline)
            usleep(1000);
        assert(__atomic_load_n(&g_token_events, __ATOMIC_ACQUIRE) > 0 &&
               "generation never emitted a token");

        struct probe {
            const char *name;
            char req[256];
            const char *want;
        } probes[] = {
            { "8  /health", { 0 }, "\"status\":\"ok\"" },
            { "9  /v1/models", { 0 }, "\"object\":\"list\"" },
            { "10 /v1/cache/stats", { 0 }, "\"hits\":" },
            { "11 cached completions", { 0 }, "X-Cache: HIT" },
        };
        build_get(probes[0].req, sizeof probes[0].req, "/health");
        build_get(probes[1].req, sizeof probes[1].req, "/v1/models");
        build_get(probes[2].req, sizeof probes[2].req, "/v1/cache/stats");
        build_post(probes[3].req, sizeof probes[3].req, "/v1/completions",
                   "{\"prompt\":\"hi\",\"max_tokens\":8}", 0);

        for (size_t i = 0; i < sizeof probes / sizeof probes[0]; i++) {
            long ms = 0;
            int total = transact(probes[i].req, buf, sizeof buf, &ms);
            assert(total > 0);
            printf("%s: %ld ms, generation still running: %s\n", probes[i].name, ms,
                   __atomic_load_n(&g_gen_returned, __ATOMIC_ACQUIRE) ? "NO" : "yes");
            assert(strstr(buf, "200 OK") && probes[i].name);
            assert(strstr(buf, probes[i].want) && probes[i].name);
            assert(ms < FAST_BUDGET_MS &&
                   "a model-free endpoint must answer while a generation runs");
            assert(!__atomic_load_n(&g_gen_returned, __ATOMIC_ACQUIRE) &&
                   "the generation had already finished: this run proves nothing");
        }

        pthread_join(gen, NULL);
        __atomic_store_n(&g_stall_tokens, 0, __ATOMIC_RELEASE);
        assert(__atomic_load_n(&g_gen_returned, __ATOMIC_SEQ_CST) && "gen thread lost");
        printf("7  stalled generation: %d token events (32 expected)\n",
               __atomic_load_n(&g_token_events, __ATOMIC_RELAXED));
        assert(__atomic_load_n(&g_token_events, __ATOMIC_RELAXED) == 32);
        char *genbody = strstr(genbuf, "\r\n\r\n");
        assert(genbody && "no body from the concurrent generation");
        genbody += 4;
        assert(strstr(genbody, "\"completion_tokens\":32") &&
               "interleaved requests must not disturb a generation");
        char stalled_text[512];
        assert(json_string_field(genbody, "text", stalled_text, sizeof stalled_text));
        assert(strlen(stalled_text) == 32 && "32 byte-tokens of text expected");
    }

    {
        char raw[16384], b1[8192], b2[8192], b3[8192];
        Ka k;
        ka_init(&k, connect_port(), raw, sizeof raw);

        int t1 = transact_on(&k,
                             "GET /v1/models HTTP/1.1\r\nHost: x\r\n"
                             "Connection: keep-alive\r\n\r\n", b1, sizeof b1);
        assert(t1 > 0);
        assert(strstr(b1, "\"object\":\"list\"") && "keep-alive response 1");
        assert(strstr(b1, "Connection: keep-alive") && "server must agree to keep-alive");

        char both[1024], r2[512], r3[512];
        build_post(r2, sizeof r2, "/v1/completions",
                   "{\"prompt\":\"keepalive probe\",\"max_tokens\":4}", 1);
        build_post(r3, sizeof r3, "/v1/completions",
                   "{\"prompt\":\"pipelined probe\",\"max_tokens\":5}", 0);
        int n = snprintf(both, sizeof both, "%s%s", r2, r3);
        assert(n > 0 && (size_t)n < sizeof both);
        write_all_client(k.sock, both, (size_t)n);

        int t2 = ka_next(&k, b2, sizeof b2);
        assert(t2 > 0);
        assert(strstr(b2, "\"object\":\"text_completion\"") && "keep-alive response 2");
        assert(strstr(b2, "\"completion_tokens\":4"));
        assert(!strstr(b2, "X-Cache") && "a first-seen prompt must not be cached");

        int t3 = ka_next(&k, b3, sizeof b3);
        assert(t3 > 0);
        assert(strstr(b3, "\"completion_tokens\":5") &&
               "a pipelined request the server over-read must still parse");
        assert(strstr(b3, "Connection: close") && "the last one said close");
        close(k.sock);
        printf("12-14 keep-alive + pipeline: 3 transactions over one socket "
               "(%d + %d + %d bytes)\n", t1, t2, t3);
    }

    {
        const char *prompt = "0123456789012345678901234567890123456789";
        char payload[256], b1[8192], b2[8192], t1[4096], t2[4096];

        for (int i = 0; i < 2; i++) {
            snprintf(payload, sizeof payload,
                     "{\"prompt\":\"%s\",\"max_tokens\":%d,\"temperature\":0}",
                     prompt, i ? 31 : 30);
            build_post(req, sizeof req, "/v1/completions", payload, 0);
            int total = transact(req, i ? b2 : b1, i ? sizeof b2 : sizeof b1, NULL);
            assert(total > 0);
            assert(strstr(i ? b2 : b1, "200 OK") && "explicit temperature must be accepted");
            assert(!strstr(i ? b2 : b1, "X-Cache") && "both must be real generations");
        }
        assert(json_string_field(strstr(b1, "\r\n\r\n") + 4, "text", t1, sizeof t1));
        assert(json_string_field(strstr(b2, "\r\n\r\n") + 4, "text", t2, sizeof t2));
        printf("15/16 greedy pair: %zu vs %zu bytes of text\n", strlen(t1), strlen(t2));
        assert(strlen(t1) > 0);
        assert(strcmp(t1, t2) == 0 &&
               "two greedy runs of the same prompt must agree byte for byte");
        assert(strstr(b1, "\"completion_tokens\":24") && "run 1 is sequence-capped");
        assert(strstr(b2, "\"completion_tokens\":24") && "run 2 is sequence-capped");

        body = http_post("/v1/completions",
                         "{\"prompt\":\"temp one seed seven\",\"max_tokens\":8,"
                         "\"temperature\":1.0,\"seed\":7,\"top_p\":0.9,\"top_k\":40}",
                         &len);
        printf("17 seeded: %s\n", body);
        assert(strstr(body, "\"object\":\"text_completion\""));
        assert(strstr(body, "\"completion_tokens\":8"));
        char seeded_text[512];
        assert(json_string_field(body, "text", seeded_text, sizeof seeded_text));
        assert(strcmp(seeded_text, "nnnnnnnn") != 0 &&
               "an explicit temperature must change the sampler's behaviour");
        free(body);
    }

    {
        body = http_post("/v1/completions",
                         "{\"prompt\":\"hi\",\"max_tokens\":8,\"stop\":[\"q\",\"i\"]}",
                         &len);
        printf("18 stop array: %s\n", body);
        assert(strstr(body, "\"finish_reason\":\"stop\"") && "a matched stop is stop");
        assert(json_string_field(body, "text", buf, sizeof buf));
        assert(buf[0] == '\0' && "a stop at offset 0 leaves no text");
        assert(strstr(body, "\"completion_tokens\":0") &&
               "completion_tokens must count the surviving prefix, not the run");
        free(body);

        body = http_post("/v1/completions",
                         "{\"prompt\":\"hi\",\"max_tokens\":8,\"stop\":\"iii\"}", &len);
        printf("19 stop string form: %s\n", body);
        assert(strstr(body, "\"finish_reason\":\"stop\""));
        assert(json_string_field(body, "text", buf, sizeof buf));
        assert(buf[0] == '\0' && "the string form must truncate too");
        free(body);

        body = http_post("/v1/completions",
                         "{\"prompt\":\"hi\",\"max_tokens\":8,\"stop\":[\"zzz\",\"qqq\"]}",
                         &len);
        printf("20 stop unmatched: %s\n", body);
        assert(json_string_field(body, "text", buf, sizeof buf));
        assert(strlen(buf) == 8 && "no match must leave the full text");
        assert(strstr(body, "\"finish_reason\":\"length\"") &&
               "an unmatched stop must not claim a stop finish");
        free(body);

        body = http_post("/v1/completions",
                         "{\"prompt\":\"hi\",\"max_tokens\":8,\"stop\":5}", &len);
        printf("21 stop wrong type: %s\n", body);
        assert(strstr(body, "\"invalid_request_error\"") && "a number stop is a 400");
        assert(strstr(body, "must be a string or an array of strings"));
        free(body);
    }

    {
        const char *payload =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"stream probe\"}],"
            "\"max_tokens\":6,\"stream\":true,\"stop\":[\"e\"]}";
        build_post(req, sizeof req, "/v1/chat/completions", payload, 0);
        int total = transact(req, buf, sizeof buf, NULL);
        assert(total > 0);
        int chunks = 0, pieces = 0;
        for (char *p2 = buf; (p2 = strstr(p2, "event: message")); p2 += 14) chunks++;
        for (char *p2 = buf; (p2 = strstr(p2, "\"content\":\"e\"")); p2 += 14) pieces++;
        printf("22 stream: %d bytes, %d message chunks, %d \"e\" pieces\n",
               total, chunks, pieces);
        assert(strstr(buf, "text/event-stream") && "SSE content type");
        assert(pieces == 6 && "stop must NOT truncate a stream (six tokens asked)");
        assert(chunks == 7 && "six token chunks plus the finish chunk");
        assert(strstr(buf, "\"finish_reason\":\"length\"") &&
               "a stream that ran to its budget reports length");
        assert(strstr(buf, "data: [DONE]") && "stream must be terminated");
    }

    {
        const char *payload =
            "{\"prompt\":\"stream probe\",\"max_tokens\":6,\"stream\":true,\"stop\":[\"e\"]}";
        build_post(req, sizeof req, "/v1/completions", payload, 0);
        int total = transact(req, buf, sizeof buf, NULL);
        assert(total > 0);
        int chunks = 0, pieces = 0;
        for (char *p2 = buf; (p2 = strstr(p2, "event: message")); p2 += 14) chunks++;
        for (char *p2 = buf; (p2 = strstr(p2, "\"text\":\"e\"")); p2 += 10) pieces++;
        printf("22b completions stream: %d bytes, %d message chunks, %d \"e\" pieces\n",
               total, chunks, pieces);
        assert(strstr(buf, "text/event-stream") && "completions SSE content type");
        assert(strstr(buf, "\"object\":\"text_completion\"") &&
               "completions chunks must be text_completion objects");
        assert(!strstr(buf, "chat.completion.chunk") &&
               "completions stream must not emit chat chunks");
        assert(pieces == 6 && "stop must NOT truncate a stream (six tokens asked)");
        assert(chunks == 7 && "six token chunks plus the finish chunk");
        assert(strstr(buf, "\"finish_reason\":\"length\""));
        assert(strstr(buf, "data: [DONE]") && "stream must be terminated");
    }

    {
        char payload[4096];
        int off = snprintf(payload, sizeof payload, "{\"messages\":[");
        for (int i = 0; i < 33; i++)
            off += snprintf(payload + off, sizeof payload - (size_t)off,
                            "%s{\"role\":\"user\",\"content\":\"m%d\"}", i ? "," : "", i);
        off += snprintf(payload + off, sizeof payload - (size_t)off, "],\"max_tokens\":4}");
        assert(off > 0 && (size_t)off < sizeof payload);
        body = http_post("/v1/chat/completions", payload, &len);
        printf("23 too many messages: %s\n", body);
        assert(strstr(body, "\"invalid_request_error\"") && "33 messages must 400");
        assert(strstr(body, "too many messages"));
        free(body);
    }

    {
        enum { NB = 5 };
        static Burst burst[NB];
        pthread_t bt[NB];
        for (int i = 0; i < NB; i++) {
            char payload[128];
            snprintf(payload, sizeof payload,
                     "{\"prompt\":\"burst client number %d\",\"max_tokens\":6}", i);
            build_post(burst[i].req, sizeof burst[i].req, "/v1/completions", payload, 0);
            assert(pthread_create(&bt[i], NULL, burst_thread, &burst[i]) == 0);
        }
        long health_ms = 0;
        build_get(req, sizeof req, "/health");
        int total = transact(req, buf, sizeof buf, &health_ms);
        assert(total > 0 && strstr(buf, "\"status\":\"ok\""));
        for (int i = 0; i < NB; i++) pthread_join(bt[i], NULL);

        printf("24-29 burst of %d generations (max_threads=4) + /health in %ld ms\n",
               NB, health_ms);
        int slowest = 0;
        for (int i = 0; i < NB; i++) {
            char *bb = strstr(burst[i].body, "\r\n\r\n");
            assert(bb && "burst client got no body");
            assert(strstr(burst[i].body, "200 OK") && "every admitted client must answer");
            assert(strstr(bb, "\"completion_tokens\":6"));
            char text[512];
            assert(json_string_field(bb, "text", text, sizeof text));
            assert(strlen(text) == 6 && "6 byte-tokens expected");

            for (size_t j = 1; j < strlen(text); j++)
                assert(text[j] == text[0] && "responses leaked between connections");
            printf("   client %d: %ld ms, text=%s\n", i, burst[i].ms, text);
            if (burst[i].ms > slowest) slowest = (int)burst[i].ms;
        }
        assert(slowest > 0 && health_ms < BURST_BUDGET_MS);
    }

    int tx = __atomic_load_n(&g_tx, __ATOMIC_SEQ_CST);
    printf("transactions made: %d (http.max_requests = %d)\n", tx, TX_TOTAL);
    assert(tx == TX_TOTAL && "every request this suite makes must be counted");
    pthread_join(th, NULL);
    prism_shutdown(g_rt);
    printf("test_http OK (models, completions, chat, split-request, Content-Length, "
           "cache, concurrent generation, keep-alive + pipeline, bounded admission, "
           "sampling params, stop, 400s)\n");
    return 0;
}
