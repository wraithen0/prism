#include "prism/prism.h"

#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    unsigned flags = 0;
    int pipeline_mode = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--list") == 0) flags = PRISM_BOOT_NO_START;
        if (strcmp(argv[i], "--pipeline") == 0 && i + 1 < argc) pipeline_mode = 1;
    }

    prism_config *pc = NULL;
    if (pipeline_mode) {
        const char *pfile = NULL;
        for (int i = 1; i < argc - 1; i++)
            if (strcmp(argv[i], "--pipeline") == 0) pfile = argv[i + 1];
        pc = prism_config_new();
        prism_config_load_file(pc, pfile);
        if (prism_pipeline_prepare(NULL, pc) != 0) return 1;
    }

    prism_runtime *rt = prism_boot_with_config(argc, argv, flags, pc);
    if (!rt) return 1;

    if (flags & PRISM_BOOT_NO_START) {
        prism_runtime_dump(rt, stdout);
        prism_shutdown(rt);
        return 0;
    }

    prism_host *h = prism_runtime_host(rt);
    int rc;
    if (pipeline_mode && h->cfg_int(h, "run.bench", 0)) {
        rc = prism_pipeline_run(h);
    } else {
        prism_service *io = h->require(h, h->cfg(h, "io.active", "io.cli"));
        if (!io) { prism_shutdown(rt); return 1; }
        const prism_io_iface *i = io->iface;
        const char *prompt = h->cfg(h, "run.prompt", "");
        rc = i->run(io->state, *prompt ? prompt : NULL);
    }

    prism_shutdown(rt);
    return rc;
}
