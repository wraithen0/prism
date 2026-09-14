#ifndef PRISM_CHAT_TEMPLATE_H
#define PRISM_CHAT_TEMPLATE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PRISM_CHAT_TPL_PLAIN  "plain"
#define PRISM_CHAT_TPL_CHATML "chatml"
#define PRISM_CHAT_TPL_LLAMA3 "llama3"

int prism_chat_template_is_known(const char *tpl);

int prism_chat_render(char *out, size_t cap, const char *tpl,
                      const char *const *roles, const char *const *contents,
                      int n);

#ifdef __cplusplus
}
#endif
#endif
