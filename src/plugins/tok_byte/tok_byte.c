#include "prism/prism.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    prism_host *host;
    int vocab;
    char piece[2];
} ByteTok;

static int be_encode(void *st, const char *text, int *out, int max) {
    (void)st;
    int n = (int)strlen(text);
    if (n > max) return -1;
    for (int i = 0; i < n; i++) out[i] = (unsigned char)text[i];
    return n;
}

static const char *be_decode(void *st, int token, int *len) {
    ByteTok *t = st;
    if (token < 0 || token >= t->vocab) return NULL;
    t->piece[0] = (char)token;
    t->piece[1] = 0;
    if (len) *len = 1;
    return t->piece;
}

static int be_bos(void *st) { (void)st; return -1; }
static int be_eos(void *st) { (void)st; return -1; }

static const prism_tok_iface IFACE = {
    .abi = PRISM_ABI,
    .encode = be_encode,
    .decode = be_decode,
    .bos = be_bos,
    .eos = be_eos,
};

static int bt_init(prism_plugin *self, prism_host *host) {
    (void)self;
    ByteTok *t = calloc(1, sizeof *t);
    if (!t) return -1;
    t->host = host;
    self->state = t;
    return host->provide(host, "tok.byte", &IFACE, t);
}

static int bt_start(prism_plugin *self) {
    ByteTok *t = self->state;
    t->vocab = (int)strtol(t->host->cfg(t->host, "tokenizer.vocab", "256"), NULL, 10);
    if (t->vocab < 256) t->vocab = 256;
    return 0;
}

static void bt_stop(prism_plugin *self) { free(self->state); }

const prism_plugin *prism_plugin__tok_byte(void) {
    static prism_plugin p = {
        .abi = PRISM_ABI, .name = "tok.byte", .version = "0.1.0",
        .layer = PRISM_LAYER_TOKENIZER, .priority = 100,
        .init = bt_init, .start = bt_start, .stop = bt_stop,
    };
    return &p;
}
