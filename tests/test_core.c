#include "prism/prism.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int ev_count = 0;
static void on_ev(void *ud, const prism_event *ev) {
    (void)ev;
    (*(int *)ud)++;
}

int main(void) {
    char *argv[] = { "test_core", "--boot.plugins", "kernel.ref", NULL };
    prism_runtime *rt = prism_boot(3, argv);
    assert(rt);
    prism_host *h = prism_runtime_host(rt);

    prism_service *ks = h->require(h, "kernel.ref");
    assert(ks && ks->iface);
    assert(((const prism_kernels *)ks->iface)->abi == PRISM_ABI);
    assert(h->require(h, "does.notexist") == NULL);

    assert(strcmp(h->cfg(h, "boot.plugins", ""), "kernel.ref") == 0);
    assert(h->cfg_int(h, "sampler.top_k", 7) == 0);
    assert(h->cfg_int(h, "missing.key", 42) == 42);

    assert(h->on(h, "tok*", on_ev, &ev_count) == 0);
    static prism_token_evt ev;
    h->emit(h, "token", &ev);
    h->emit(h, "token", &ev);
    assert(ev_count == 2);
    h->emit(h, "unrelated", &ev);
    assert(ev_count == 2);

    prism_runtime_dump(rt, stdout);
    prism_shutdown(rt);

    {
        char *b2[] = { "test_core",
                       "--plugins.path", "no-such-dir-xyz:build/plugins",
                       "--boot.plugins", "kernel.ref,model.llama2c",
                       "--log.level", "error", NULL };
        int n2 = 0;
        while (b2[n2]) n2++;
        prism_runtime *rt2 = prism_boot_with_config(n2, b2, PRISM_BOOT_NO_START, NULL);
        assert(rt2 && "explicit boot list must search ALL plugins.path dirs");
        prism_host *h2 = prism_runtime_host(rt2);
        assert(h2->require(h2, "kernel.ref"));
        assert(h2->require(h2, "model.llama2c"));
        prism_shutdown(rt2);
    }

    {
        char *b3[] = { "test_core",
                       "--plugins.path", "build/plugins:build/plugins",
                       "--boot.plugins", "*",
                       "--log.level", "error", NULL };
        int n3 = 0;
        while (b3[n3]) n3++;
        prism_runtime *rt3 = prism_boot_with_config(n3, b3, PRISM_BOOT_NO_START, NULL);
        assert(rt3 && "boot.plugins=* must scan every path component");
        prism_host *h3 = prism_runtime_host(rt3);
        assert(h3->require(h3, "kernel.ref"));
        assert(h3->require(h3, "model.llama2c"));
        assert(h3->require(h3, "io.http"));
        prism_shutdown(rt3);
    }

    {
        prism_config *cf = prism_config_new();
        assert(cf);
        char k[32];
        for (int i = 0; i < 40; i++) {
            snprintf(k, sizeof k, "t.%d", i);
            prism_cfg_set(cf, k, "v");
        }
        assert(strcmp(prism_cfg_get(cf, "t.39", ""), "v") == 0);
        prism_cfg_set(cf, "t.39", "updated");
        assert(strcmp(prism_cfg_get(cf, "t.39", ""), "updated") == 0);
        prism_cfg_set(cf, "t.39", "again");
        assert(strcmp(prism_cfg_get(cf, "t.39", ""), "again") == 0);
        prism_cfg_free(cf);
        free(cf);
    }

    printf("test_core OK (registry, config layers, event bus, multi-dir plugin scan)\n");
    return 0;
}
