#include "prism/prism.h"

#include "../src/core/chat_template.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>

#define MK_L "<" "|"
#define MK_R "|" ">"

static int failures = 0;
static int checks = 0;

static void expect_str(const char *what, const char *got, const char *want) {
    checks++;
    if (!got || strcmp(got, want) != 0) {
        failures++;
        printf("FAIL %s\n  got:  \"%s\"\n  want: \"%s\"\n", what,
               got ? got : "(null)", want);
    } else {
        printf("ok   %s (%d bytes)\n", what, (int)strlen(got));
    }
}

static void expect_int(const char *what, long got, long want) {
    checks++;
    if (got != want) {
        failures++;
        printf("FAIL %s: got %ld, want %ld\n", what, got, want);
    } else {
        printf("ok   %s (%ld)\n", what, got);
    }
}

#define BUF_CAP 4096
static char buf[BUF_CAP];

static int render(const char *tpl, const char *const *roles,
                  const char *const *contents, int n) {
    memset(buf, 0xAA, sizeof buf);
    return prism_chat_render(buf, sizeof buf, tpl, roles, contents, n);
}

int main(void) {

    expect_int("plain is known", prism_chat_template_is_known(PRISM_CHAT_TPL_PLAIN), 1);
    expect_int("chatml is known", prism_chat_template_is_known(PRISM_CHAT_TPL_CHATML), 1);
    expect_int("llama3 is known", prism_chat_template_is_known(PRISM_CHAT_TPL_LLAMA3), 1);
    expect_int("chat is not a template", prism_chat_template_is_known("chat"), 0);
    expect_int("empty is not a template", prism_chat_template_is_known(""), 0);
    expect_int("NULL is not a template", prism_chat_template_is_known(NULL), 0);

    {
        const char *const roles[] = { "system", "user", "assistant" };
        const char *const contents[] = { "a", "b", "c" };
        expect_int("plain renders 5 bytes", render(PRISM_CHAT_TPL_PLAIN, roles, contents, 3), 5);
        expect_str("plain joins contents with newline", buf, "a\nb\nc");

        const char *const one_r[] = { "user" };
        const char *const one_c[] = { "hello" };
        expect_int("plain single == content", render(PRISM_CHAT_TPL_PLAIN, one_r, one_c, 1), 5);
        expect_str("plain single message", buf, "hello");

        expect_int("plain no messages", render(PRISM_CHAT_TPL_PLAIN, NULL, NULL, 0), 0);
        expect_str("plain empty prompt", buf, "");
    }

    {
        const char *const roles[] = { "user" };
        const char *const contents[] = { "hello" };
        const int n = render(PRISM_CHAT_TPL_CHATML, roles, contents, 1);
        expect_int("chatml turn+primer length", n,
                   (int)strlen(MK_L "im_start" MK_R "user\nhello\n" MK_L "im_end" MK_R "\n"
                               MK_L "im_start" MK_R "assistant\n"));
        expect_str("chatml single turn", buf,
                   MK_L "im_start" MK_R "user\nhello\n" MK_L "im_end" MK_R "\n"
                   MK_L "im_start" MK_R "assistant\n");

        const char *const roles2[] = { "system", "user" };
        const char *const contents2[] = { "be brief", "hi" };
        expect_str("chatml two turns",
                   (prism_chat_render(buf, sizeof buf, PRISM_CHAT_TPL_CHATML, roles2,
                                      contents2, 2) >= 0 ? buf : ""),
                   MK_L "im_start" MK_R "system\nbe brief\n" MK_L "im_end" MK_R "\n"
                   MK_L "im_start" MK_R "user\nhi\n" MK_L "im_end" MK_R "\n"
                   MK_L "im_start" MK_R "assistant\n");

        expect_int("chatml primer only", render(PRISM_CHAT_TPL_CHATML, NULL, NULL, 0),
                   (int)strlen(MK_L "im_start" MK_R "assistant\n"));
        expect_str("chatml primer without turns", buf,
                   MK_L "im_start" MK_R "assistant\n");

        const char *const roles3[] = { NULL };
        const char *const contents3[] = { "x" };
        expect_str("chatml NULL role becomes user",
                   (prism_chat_render(buf, sizeof buf, PRISM_CHAT_TPL_CHATML, roles3,
                                      contents3, 1) >= 0 ? buf : ""),
                   MK_L "im_start" MK_R "user\nx\n" MK_L "im_end" MK_R "\n"
                   MK_L "im_start" MK_R "assistant\n");
    }

    {
        const char *const roles[] = { "user" };
        const char *const contents[] = { "hello" };
        expect_int("llama3 single turn",
                   render(PRISM_CHAT_TPL_LLAMA3, roles, contents, 1),
                   (int)strlen(MK_L "begin_of_text" MK_R
                               MK_L "start_header_id" MK_R "user" MK_L "end_header_id" MK_R
                               "\nhello\n" MK_L "eot_id" MK_R
                               MK_L "start_header_id" MK_R "assistant" MK_L "end_header_id" MK_R
                               "\n"));
        expect_str("llama3 single turn bytes", buf,
                   MK_L "begin_of_text" MK_R
                   MK_L "start_header_id" MK_R "user" MK_L "end_header_id" MK_R
                   "\nhello\n" MK_L "eot_id" MK_R
                   MK_L "start_header_id" MK_R "assistant" MK_L "end_header_id" MK_R "\n");

        const char *const roles2[] = { "system", "user", "assistant", "user" };
        const char *const contents2[] = { "s", "u", "a", "u2" };
        expect_int("llama3 four turns",
                   render(PRISM_CHAT_TPL_LLAMA3, roles2, contents2, 4),
                   (int)strlen(
                       MK_L "begin_of_text" MK_R
                       MK_L "start_header_id" MK_R "system" MK_L "end_header_id" MK_R
                       "\ns\n" MK_L "eot_id" MK_R
                       MK_L "start_header_id" MK_R "user" MK_L "end_header_id" MK_R
                       "\nu\n" MK_L "eot_id" MK_R
                       MK_L "start_header_id" MK_R "assistant" MK_L "end_header_id" MK_R
                       "\na\n" MK_L "eot_id" MK_R
                       MK_L "start_header_id" MK_R "user" MK_L "end_header_id" MK_R
                       "\nu2\n" MK_L "eot_id" MK_R
                       MK_L "start_header_id" MK_R "assistant" MK_L "end_header_id" MK_R "\n"));

        int openers = 0;
        for (const char *p = strstr(buf, MK_L "begin_of_text" MK_R); p;
             p = strstr(p + 1, MK_L "begin_of_text" MK_R)) openers++;
        expect_int("llama3 emits begin_of_text once", openers, 1);

        expect_int("llama3 primer only", render(PRISM_CHAT_TPL_LLAMA3, NULL, NULL, 0),
                   (int)strlen(MK_L "start_header_id" MK_R "assistant"
                               MK_L "end_header_id" MK_R "\n"));
    }

    {
        const char *const roles[] = { "user" };
        const char *const contents[] = { "hello" };
        const char *want =
            MK_L "im_start" MK_R "user\nhello\n" MK_L "im_end" MK_R "\n"
            MK_L "im_start" MK_R "assistant\n";
        size_t exact = strlen(want);

        expect_int("fits exactly with NUL room",
                   prism_chat_render(buf, exact + 1, PRISM_CHAT_TPL_CHATML, roles,
                                     contents, 1), (int)exact);
        expect_int("one byte too small",
                   prism_chat_render(buf, exact, PRISM_CHAT_TPL_CHATML, roles,
                                     contents, 1), -1);

        {
            const char *const many_r[] = { "user", "user" };
            const char *const many_c[] = { "aaaaa", "bbbbb" };
            char small[16];
            memset(small, 'Z', sizeof small);
            expect_int("overflow returns -1",
                       prism_chat_render(small, 8, PRISM_CHAT_TPL_PLAIN, many_r, many_c, 2), -1);
            expect_int("overflow prefix is what fit", strcmp(small, "aaaaa\n") == 0, 1);
            expect_int("overflow stayed inside cap", small[8] == 'Z', 1);
        }

        expect_int("zero capacity rejected",
                   prism_chat_render(buf, 0, PRISM_CHAT_TPL_PLAIN, roles, contents, 1), -1);
        expect_int("NULL out rejected",
                   prism_chat_render(NULL, BUF_CAP, PRISM_CHAT_TPL_PLAIN, roles, contents, 1), -1);
        expect_int("NULL contents rejected",
                   prism_chat_render(buf, BUF_CAP, PRISM_CHAT_TPL_PLAIN, roles, NULL, 1), -1);
        const char *const badc[] = { NULL };
        expect_int("NULL content entry rejected",
                   prism_chat_render(buf, BUF_CAP, PRISM_CHAT_TPL_PLAIN, roles, badc, 1), -1);
        expect_int("negative message count rejected",
                   prism_chat_render(buf, BUF_CAP, PRISM_CHAT_TPL_PLAIN, roles, contents, -1), -1);
        expect_int("unknown template is -2",
                   prism_chat_render(buf, BUF_CAP, "zelp", roles, contents, 1), -2);
        expect_int("NULL template is -2",
                   prism_chat_render(buf, BUF_CAP, NULL, roles, contents, 1), -2);
    }

    {
        const char *roles[32];
        const char *contents[32];
        static char text[32][64];
        for (int i = 0; i < 32; i++) {
            snprintf(text[i], sizeof text[i], "message number %d with some content", i);
            roles[i] = i % 2 ? "assistant" : "user";
            contents[i] = text[i];
        }
        int n = prism_chat_render(buf, sizeof buf, PRISM_CHAT_TPL_CHATML, roles, contents, 32);
        expect_int("32 chatml messages fit", n > 0, 1);
        expect_int("32 turns all closed",
                   (int)(strstr(buf, MK_L "im_end" MK_R "\n" MK_L "im_start" MK_R
                                "assistant\n") != NULL), 1);
        expect_int("output is NUL terminated", buf[n] == '\0', 1);
    }

    printf("\n=== %s: %d checks, %d failure(s) ===\n", failures ? "FAIL" : "PASS",
           checks, failures);
    return failures ? 1 : 0;
}
