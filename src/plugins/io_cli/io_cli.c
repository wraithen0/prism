#define _GNU_SOURCE
#include "prism/prism.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    prism_host *host;
    const prism_loop_iface *li;
    void *lst;
    int newline_needed;
} Cli;

static void cli_on_token(void *ud, const prism_event *ev) {
    Cli *c = ud;
    const prism_token_evt *t = ev->data;
    if (t->piece && t->piece_len > 0) {
        fwrite(t->piece, 1, (size_t)t->piece_len, stdout);
        c->newline_needed = 1;
    }
    fflush(stdout);
}

static int cli_run(void *st, const char *prompt) {
    Cli *c = st;
    prism_host *h = c->host;
    int max_new = (int)h->cfg_int(h, "generate.max_new", 256);

    if (prompt) {
        int rc = c->li->generate(c->lst, prompt, max_new);
        if (c->newline_needed) putchar('\n');
        return rc < 0 ? 1 : 0;
    }
    fprintf(stderr, "prism interactive — empty line to continue, 'quit' to exit\n");
    char *line = NULL;
    size_t cap = 0;
    for (;;) {
        fprintf(stderr, "prism> ");
        fflush(stderr);
        ssize_t n = getline(&line, &cap, stdin);
        if (n < 0) break;
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
        if (n == 0) continue;
        if (!strcmp(line, "quit") || !strcmp(line, "exit") || !strcmp(line, "/q")) break;
        c->newline_needed = 0;
        c->li->generate(c->lst, line, max_new);
        if (c->newline_needed) putchar('\n');
        fflush(stdout);
    }
    free(line);
    return 0;
}

static const prism_io_iface IFACE = { .abi = PRISM_ABI, .run = cli_run };

static int cli_init(prism_plugin *self, prism_host *host) {
    (void)self;
    Cli *c = calloc(1, sizeof *c);
    if (!c) return -1;
    c->host = host;
    self->state = c;
    return host->provide(host, "io.cli", &IFACE, c);
}

static int cli_start(prism_plugin *self) {
    Cli *c = self->state;
    prism_host *h = c->host;
    prism_service *ls = h->require(h, h->cfg(h, "loop.active", "loop.generate"));
    if (!ls) return -1;
    c->li = ls->iface;
    c->lst = ls->state;
    return h->on(h, "token", cli_on_token, c);
}

static void cli_stop(prism_plugin *self) { free(self->state); }

const prism_plugin *prism_plugin__io_cli(void) {
    static prism_plugin p = {
        .abi = PRISM_ABI, .name = "io.cli", .version = "0.1.0",
        .layer = PRISM_LAYER_IO, .priority = 100,
        .init = cli_init, .start = cli_start, .stop = cli_stop,
    };
    return &p;
}
