#include "prism/prism.h"

#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: pack_model <llama2c-fp32.bin> <out.prism>\n");
        return 1;
    }
    return prism_pack_quantize_q8(NULL, argv[1], argv[2]) == 0 ? 0 : 1;
}
