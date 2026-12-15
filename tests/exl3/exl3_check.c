/* PC check of the EXL3 reference code the NPU test is built on (ggml/src/ggml-hexagon/htp/exl3-ref.h):
 * against the vectors gen_vectors.py made with ExLlamaV3's GPU kernel, the scalar decoder, the
 * lane-parallel layout and the emulation of the two HVX kernels (decode, fused int8 GEMV) must give the
 * expected sums and dot products exactly. Usage: exl3_check <exl3-vectors.bin> */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "exl3-ref.h"

static void * xread(FILE * f, size_t n) {
    void * p = malloc(n ? n : 1);
    if (fread(p, 1, n, f) != n) {
        fprintf(stderr, "truncated vector file\n");
        exit(2);
    }
    return p;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <exl3-vectors.bin>\n", argv[0]);
        return 2;
    }
    FILE * f = fopen(argv[1], "rb");
    if (!f) {
        perror(argv[1]);
        return 2;
    }
    char magic[8];
    uint32_t n_cases, reserved;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "EXL3VEC1", 8) || fread(&n_cases, 4, 1, f) != 1 || fread(&reserved, 4, 1, f) != 1) {
        fprintf(stderr, "not an EXL3VEC1 file\n");
        return 2;
    }
    int fails = 0;
    for (uint32_t ci = 0; ci < n_cases; ++ci) {
        char name[33] = { 0 };
        uint32_t hdr[8];
        if (fread(name, 1, 32, f) != 32 || fread(hdr, 4, 8, f) != 8) {
            fprintf(stderr, "truncated vector file\n");
            return 2;
        }
        const int bits = (int) hdr[0], hb = (int) hdr[1], tiles_k = (int) hdr[2], tiles_n = (int) hdr[3];
        const int k = 16 * tiles_k, n = 16 * tiles_n;
        uint8_t *  packed = xread(f, hdr[4]);
        int8_t *   x      = xread(f, hdr[5]);
        uint16_t * sums   = xread(f, hdr[6]);
        int32_t *  acc    = xread(f, hdr[7]);
        if (hdr[4] != (uint32_t) (tiles_k * tiles_n * exl3_tile_bytes(bits, hb)) || hdr[5] != (uint32_t) k ||
            hdr[6] != (uint32_t) k * n * 2 || hdr[7] != (uint32_t) n * 4) {
            fprintf(stderr, "%s: sizes do not match its shape\n", name);
            return 2;
        }

        exl3_pos tab[256];
        exl3_pos_table(bits, hb, tab);

        /* 1. the scalar decoder, as the phone tool's CPU check and the DSP's scalar mode run it */
        uint16_t * mine = malloc((size_t) k * n * 2);
        clock_t t0 = clock();
        exl3_decode_matrix(packed, bits, hb, tiles_k, tiles_n, mine);
        double ms = (double) (clock() - t0) * 1000.0 / CLOCKS_PER_SEC;
        int bad_scalar = memcmp(mine, sums, (size_t) k * n * 2) != 0;

        /* 2. the lane-parallel layout and the emulated HVX decode */
        uint8_t * inter = malloc(hdr[4]);
        int bad_inter = 0, bad_gemv = 0;
        if (exl3_repack32(packed, bits, hb, tiles_k, tiles_n, inter) != 0) {
            bad_inter = -1;
        } else {
            uint32_t * sums_inter = malloc((size_t) k * n * 4);
            exl3_decode32_emul(inter, bits, hb, tiles_k, tiles_n, tab, sums_inter);
            uint16_t * back = malloc((size_t) k * n * 2);
            exl3_sums_from_inter(sums_inter, tiles_k, tiles_n, tab, back);
            bad_inter = memcmp(back, sums, (size_t) k * n * 2) != 0;
            free(back);
            free(sums_inter);

            /* 3. the emulated fused GEMV */
            int32_t * my_acc = malloc((size_t) n * 4);
            exl3_gemv32_emul(inter, bits, hb, tiles_k, tiles_n, tab, x, my_acc);
            bad_gemv = memcmp(my_acc, acc, (size_t) n * 4) != 0;
            free(my_acc);
        }

        printf("%-20s %d%s bits %5d x %4d : scalar %s (%.1f ms)  lanes %s  gemv %s\n", name, bits, hb ? ".5" : "", k, n,
               bad_scalar ? "WRONG" : "ok", ms, bad_inter < 0 ? "n/a" : bad_inter ? "WRONG" : "ok", bad_inter < 0 ? "n/a" : bad_gemv ? "WRONG" : "ok");
        fails += bad_scalar || bad_inter > 0 || bad_gemv;

        free(inter);
        free(mine);
        free(acc);
        free(sums);
        free(x);
        free(packed);
    }
    fclose(f);
    printf("%d cases failed\n", fails);
    return fails ? 1 : 0;
}
