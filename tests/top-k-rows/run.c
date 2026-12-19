// op_top_k_rows (htp/top-k-rows-ops.c, the NPU's K/V row lists of a decode step) against the CPU op it replaces,
// ggml_compute_forward_top_k_rows with n_group 1 (transcribed below): every entry of the I32 list and of the F16 mask,
// for picks with dead and out-of-range entries, blocks with the n_kv sentinel of a padded block, tails out of range,
// several rows with strided inputs, one device or several. The kernel runs on a model of the caches (stub/htp-ctx.h):
// inputs are stale until their lines are dropped, outputs reach memory only when cleaned.
#include "htp-ctx.h"
#include "top-k-rows-ops.c"

emu_pair emu_pairs[EMU_PAIRS];
int emu_n_pairs = 0;

static unsigned rng = 1;
static unsigned rnd(unsigned n) { rng = rng * 1103515245u + 12345u; return ((rng >> 8) & 0xffffff) % n; }
static int cmp_i32(const void * a, const void * b) { int32_t x = *(const int32_t *) a, y = *(const int32_t *) b; return x < y ? -1 : x > y; }

static int cases = 0, bad = 0;

// n_top picks of n_pick blocks (n_blk cells), n_extra tail cells, lists of n_res, rows rows, the score row strided
static void one(uint32_t n_kv, uint32_t n_pick, uint32_t n_top, uint32_t n_blk, uint32_t n_extra, uint32_t n_res,
                uint32_t rows, bool f16, uint32_t n_dev) {
    emu_n_pairs = 0;
    const uint32_t s_stride = n_pick + 5;  // floats a score row (a view of a wider tensor)
    int32_t * top_r; float * score_r; int32_t * blk_r; int32_t * ext_r; uint8_t * dst_r;
    int32_t * top_s = emu_buffer((void **) &top_r, (size_t) rows * n_top * 4, false);
    float *   sc_s  = emu_buffer((void **) &score_r, (size_t) rows * s_stride * 4, false);
    int32_t * blk_s = emu_buffer((void **) &blk_r, (size_t) n_pick * n_blk * 4, false);
    int32_t * ext_s = emu_buffer((void **) &ext_r, (size_t) rows * n_extra * 4 + 4, false);
    const uint32_t es = f16 ? 2 : 4;
    uint8_t * dst_s = emu_buffer((void **) &dst_r, (size_t) rows * n_res * es, true);

    for (uint32_t b = 0; b < n_pick; ++b)
        for (uint32_t c = 0; c < n_blk; ++c)  // the last block padded with the n_kv sentinel, now and then a cell past it
            blk_r[b * n_blk + c] = (b == n_pick - 1 && c >= n_blk / 2) ? (int32_t) n_kv : (int32_t) (b * n_blk + c) + (rnd(50) == 0 ? (int32_t) n_kv : 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < s_stride; ++b) score_r[r * s_stride + b] = rnd(9) == 0 ? -INFINITY : (float) rnd(1000) / 7.0f;
        // distinct picks in any order, a few dead (-1, past n_pick)
        uint8_t * used = calloc(n_pick, 1);
        for (uint32_t k = 0; k < n_top; ++k) {
            uint32_t p;
            do p = rnd(n_pick); while (used[p] && k < n_pick);
            used[p] = 1;
            top_r[r * n_top + k] = rnd(40) == 0 ? -1 : rnd(40) == 0 ? (int32_t) (n_pick + rnd(9)) : (int32_t) p;
        }
        free(used);
        for (uint32_t c = 0; c < n_extra; ++c) ext_r[r * n_extra + c] = rnd(10) == 0 ? (int32_t) (n_kv + c) : (int32_t) (n_kv - 1 - c - r);
    }

    struct htp_tensor t_top = { .data = (uint64_t) (uintptr_t) top_s, .ne = { n_top, rows, 1, 1 }, .nb = { 4, n_top * 4, rows * n_top * 4, rows * n_top * 4 } };
    struct htp_tensor t_sc  = { .data = (uint64_t) (uintptr_t) sc_s, .ne = { n_pick, rows, 1, 1 }, .nb = { 4, s_stride * 4, rows * s_stride * 4, rows * s_stride * 4 } };
    struct htp_tensor t_blk = { .data = (uint64_t) (uintptr_t) blk_s, .ne = { n_blk, n_pick, 1, 1 }, .nb = { 4, n_blk * 4, n_pick * n_blk * 4, n_pick * n_blk * 4 } };
    struct htp_tensor t_ext = { .data = (uint64_t) (uintptr_t) ext_s, .ne = { n_extra, rows, 1, 1 }, .nb = { 4, n_extra * 4, rows * n_extra * 4, rows * n_extra * 4 } };
    struct htp_tensor t_dst = { .data = (uint64_t) (uintptr_t) dst_s, .ne = { n_res, rows, 1, 1 }, .nb = { es, n_res * es, rows * n_res * es, rows * n_res * es } };

    static uint8_t spad[512 * 1024];
    for (uint32_t d = 0; d < n_dev; ++d) {
        struct htp_context ctx = { .mdev = { n_dev, d, { 0, 0 } }, .ddr_spad_base = spad, .ddr_spad_size = sizeof(spad) };
        struct htp_ops_context octx = { .ctx = &ctx, .src = { &t_top, &t_sc, &t_blk, &t_ext }, .dst = &t_dst };
        struct htp_top_k_rows_kernel_params kp = { n_kv, n_res, n_top, n_blk, n_pick, n_extra, rows, rows, 1, f16 };
        memcpy(octx.kernel_params, &kp, sizeof(kp));
        if (op_top_k_rows(&octx) != HTP_STATUS_OK) { bad++; printf("FAIL: status\n"); return; }
    }

    // the CPU op, n_group 1
    int errs = 0;
    int32_t * picks = malloc(n_top * 4);
    for (uint32_t r = 0; r < rows && !errs; ++r) {
        memcpy(picks, top_r + r * n_top, n_top * 4);
        qsort(picks, n_top, 4, cmp_i32);
        for (uint32_t e = 0; e < n_res; ++e) {
            int32_t c = -1;
            if (e < n_top * n_blk) {
                const int32_t p = picks[e / n_blk];
                bool live = p >= 0 && (uint32_t) p < n_pick;
                if (live) live = score_r[r * s_stride + p] > -INFINITY;
                if (live) c = blk_r[(uint32_t) p * n_blk + e % n_blk];
            } else if (e < n_top * n_blk + n_extra) {
                c = ext_r[r * n_extra + (e - n_top * n_blk)];
            }
            if (c < 0 || (uint32_t) c >= n_kv) c = -1;
            const uint8_t * got = dst_r + ((size_t) r * n_res + e) * es;
            const bool ok = f16 ? *(const uint16_t *) got == (c >= 0 ? 0 : 0xfc00) : *(const int32_t *) got == c;
            if (!ok && errs++ < 1)
                printf("FAIL n_kv %u n_pick %u n_top %u n_blk %u n_extra %u n_res %u rows %u %s dev %u: row %u entry %u want %d\n",
                       n_kv, n_pick, n_top, n_blk, n_extra, n_res, rows, f16 ? "f16" : "i32", n_dev, r, e, c);
        }
    }
    free(picks);
    bad += errs != 0;
    ++cases;
    for (int i = 0; i < emu_n_pairs; ++i) { free(emu_pairs[i].real); free(emu_pairs[i].shadow); }
}

int main(void) {
    for (int f16 = 0; f16 < 2; ++f16)
        for (uint32_t dev = 1; dev <= 3; dev += 2) {
            one(92160, 23040, 512, 4, 3, 2304, 1, f16, dev);    // decode at -c 92160
            one(4096, 1024, 512, 4, 3, 2304, 1, f16, dev);      // every block picked
            one(1000, 250, 250, 4, 3, 1280, 2, f16, dev);       // fewer blocks than the budget, two sequences
            one(30720, 7680, 512, 4, 3, 2304, 5, f16, dev);     // a few rows (drafts)
            one(513, 129, 64, 4, 0, 300, 3, f16, dev);          // no tail
            one(2048, 2048, 100, 1, 7, 160, 4, f16, dev);       // one cell a pick
            for (int k = 0; k < 20; ++k) {
                const uint32_t n_blk = 1 + rnd(8), n_pick = 8 + rnd(3000), n_top = 1 + rnd(n_pick < 700 ? n_pick : 700);
                const uint32_t n_extra = rnd(9), n_res = n_top * n_blk + n_extra + rnd(300);
                one(n_pick * n_blk + rnd(5), n_pick, n_top, n_blk, n_extra, n_res, 1 + rnd(6), f16, dev);
            }
        }
    printf("%s: %d top-k-rows cases (i32 and f16 lists, 1 and 3 devices, up to -c 92160), %d failed\n", bad ? "FAILED" : "PASSED", cases, bad);
    return bad != 0;
}
