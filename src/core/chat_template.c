#include "chat_template.h"

#include <string.h>

#define MK_L "<" "|"
#define MK_R "|" ">"

typedef struct {
    char *p;
    size_t cap, n;
    int over;
} W;

static void w_put(W *w, const char *s, size_t len) {
    if (len == 0) return;
    if (w->n + len >= w->cap) {
        w->over = 1;
        return;
    }
    memcpy(w->p + w->n, s, len);
    w->n += len;
    w->p[w->n] = '\0';
}

static void w_str(W *w, const char *s) { w_put(w, s, strlen(s)); }
static void w_ch(W *w, char c) { w_put(w, &c, 1); }

static void render_plain(W *w, const char *const *contents, int n) {

    for (int i = 0; i < n; i++) {
        if (i) w_ch(w, '\n');
        w_str(w, contents[i]);
    }
}

static void render_chatml(W *w, const char *const *roles,
                          const char *const *contents, int n) {
    for (int i = 0; i < n; i++) {
        w_str(w, MK_L "im_start" MK_R);
        w_str(w, roles && roles[i] ? roles[i] : "user");
        w_ch(w, '\n');
        w_str(w, contents[i]);
        w_ch(w, '\n');
        w_str(w, MK_L "im_end" MK_R);
        w_ch(w, '\n');
    }
    w_str(w, MK_L "im_start" MK_R "assistant" );
    w_ch(w, '\n');
}

static void render_llama3(W *w, const char *const *roles,
                          const char *const *contents, int n) {
    for (int i = 0; i < n; i++) {

        if (i == 0) w_str(w, MK_L "begin_of_text" MK_R);
        w_str(w, MK_L "start_header_id" MK_R);
        w_str(w, roles && roles[i] ? roles[i] : "user");
        w_str(w, MK_L "end_header_id" MK_R);
        w_ch(w, '\n');
        w_str(w, contents[i]);
        w_ch(w, '\n');
        w_str(w, MK_L "eot_id" MK_R);
    }
    w_str(w, MK_L "start_header_id" MK_R "assistant" MK_L "end_header_id" MK_R);
    w_ch(w, '\n');
}

int prism_chat_template_is_known(const char *tpl) {
    if (!tpl) return 0;
    return strcmp(tpl, PRISM_CHAT_TPL_PLAIN) == 0 ||
           strcmp(tpl, PRISM_CHAT_TPL_CHATML) == 0 ||
           strcmp(tpl, PRISM_CHAT_TPL_LLAMA3) == 0;
}

int prism_chat_render(char *out, size_t cap, const char *tpl,
                      const char *const *roles, const char *const *contents,
                      int n) {
    if (!out || cap == 0 || n < 0) return -1;
    if (n > 0 && !contents) return -1;
    if (!prism_chat_template_is_known(tpl)) return -2;

    for (int i = 0; i < n; i++)
        if (!contents[i]) return -1;

    out[0] = '\0';
    W w = { out, cap, 0, 0 };

    if (!strcmp(tpl, PRISM_CHAT_TPL_PLAIN)) {
        render_plain(&w, contents, n);
    } else if (!strcmp(tpl, PRISM_CHAT_TPL_CHATML)) {
        render_chatml(&w, roles, contents, n);
    } else {
        render_llama3(&w, roles, contents, n);
    }

    if (w.over || w.n > (size_t)0x7fffffff) return -1;
    return (int)w.n;
}
