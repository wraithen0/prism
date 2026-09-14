#include "prism/prism.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s <model> <out-prefix>\n", argv[0]); return 2; }
    char mpath[1024], pfx[1024];
    snprintf(mpath, sizeof mpath, "%s", argv[1]);
    snprintf(pfx, sizeof pfx, "%s", argv[2]);

    char *args[] = { (char*)"parity_probe",
        (char*)"--boot.plugins", (char*)"kernel.ref,model.llama2c,tok.bpe,sampler.basic,loop.generate",
        (char*)"--kernels.active", (char*)"kernel.ref",
        (char*)"--model.path", mpath,
        (char*)"--tokenizer.active", (char*)"tok.bpe",
        (char*)"--log.level", (char*)"warn" };
    prism_runtime *rt = prism_boot((int)(sizeof args / sizeof args[0]), args);
    if (!rt) { fprintf(stderr, "boot failed\n"); return 1; }
    prism_host *h = prism_runtime_host(rt);
    prism_service *ms = h->require(h, "model.llama2c");
    if (!ms) { prism_shutdown(rt); return 1; }
    const prism_model_iface *mi = ms->iface;
    const prism_model_meta *meta = mi->meta(ms->state);
    fprintf(stderr, "probe: vocab=%d dim=%d layers=%d heads=%d kv=%d seq=%d shared=%d\n",
            meta->vocab_size, meta->dim, meta->n_layers, meta->n_heads,
            meta->n_kv_heads, meta->seq_len, meta->shared_classifier);

    int steps[2] = { 1, 9038 };
    for (int s = 0; s < 2; s++) {
        const float *lg = mi->forward(ms->state, steps[s], s);
        if (!lg) { fprintf(stderr, "forward failed at step %d\n", s); prism_shutdown(rt); return 1; }
        char file[1100];
        snprintf(file, sizeof file, "%s_pos%d.bin", pfx, s);
        FILE *f = fopen(file, "wb");
        int v = meta->vocab_size;
        fwrite(&v, 4, 1, f);
        fwrite(lg, 4, (size_t)v, f);
        fclose(f);
        fprintf(stderr, "wrote %s (argmax region: ", file);
        int best = 0; for (int i = 1; i < v; i++) if (lg[i] > lg[best]) best = i;
        fprintf(stderr, "id=%d)\n", best);
    }
    prism_shutdown(rt);
    (void)argc;
    return 0;
}
