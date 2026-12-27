#include "prism/prism.h"

#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    unsigned flags = 0;
    const char *pipeline = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--list") == 0) flags = PRISM_BOOT_NO_START;
        if (strcmp(argv[i], "--pipeline") == 0 && i + 1 < argc) pipeline = argv[i + 1];
    }

    prism_config pc = {0};
    if (pipeline) {
        prism_config_load_file(&pc, pipeline);
        if (prism_pipeline_prepare(NULL, &pc) != 0) {
            prism_cfg_free(&pc);
            return 1;
        }
    }

    prism_runtime *rt = prism_boot_with_config(argc, argv, flags, pipeline ? &pc : NULL);
    prism_cfg_free(&pc);
    if (!rt) return 1;

    if (flags & PRISM_BOOT_NO_START) {
        prism_runtime_dump(rt, stdout);
        prism_shutdown(rt);
        return 0;
    }

    prism_host *h = prism_runtime_host(rt);
    int rc;
    if (pipeline && h->cfg_int(h, "run.bench", 0)) {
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
