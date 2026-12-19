// op_top_k_rows (htp/top-k-rows-ops.c, the NPU's K/V row lists of a decode step) against the CPU op it replaces,
// ggml_compute_forward_top_k_rows with n_group 1 (transcribed below): every entry of the I32 list and of the F16 mask,
// alone or both from one call (the fused pair, either first), for picks with dead and out-of-range entries, blocks
// with the n_kv sentinel of a padded block, tails out of range, several rows with strided inputs, one device or
// several, 1 to 7 worker threads (run one after another, the last first), picks with a block twice (the sort), more
// blocks than the bitmap takes, lists shorter than the picks' entries and a DDR scratch for fewer jobs than threads.
// The kernel runs on a model of the caches (stub/htp-ctx.h): inputs are stale until their lines are dropped, outputs
// reach memory only when cleaned.
#include "htp-ctx.h"
#include "top-k-rows-ops.c"

emu_pair emu_pairs[EMU_PAIRS];
int emu_n_pairs = 0;

static unsigned rng = 1;
static unsigned rnd(unsigned n) { rng = rng * 1103515245u + 12345u; return ((rng >> 8) & 0xffffff) % n; }
static int cmp_i32(const void * a, const void * b) { int32_t x = *(const int32_t *) a, y = *(const int32_t *) b; return x < y ? -1 : x > y; }

static int cases = 0, bad = 0;

enum { OUT_I32 = 1, OUT_F16 = 2 };

struct opts {
    int      outs;      // OUT_I32 | OUT_F16
    bool     f16_first; // both: dsts[0] is the mask
    uint32_t n_hvx;
    uint32_t n_threads; // kp->n_threads
    bool     dups;      // a few blocks picked twice
    size_t   spad;      // DDR scratch bytes, 0: 512 KB
    uint32_t want_jobs; // the jobs the call must run, 0: any
};

// n_top picks of n_pick blocks (n_blk cells), n_extra tail cells, lists of n_res, rows rows, the score row strided
static void one(uint32_t n_kv, uint32_t n_pick, uint32_t n_top, uint32_t n_blk, uint32_t n_extra, uint32_t n_res,
                uint32_t rows, uint32_t n_dev, struct opts o) {
    emu_n_pairs = 0;
    const uint32_t s_stride = n_pick + 5;  // floats a score row (a view of a wider tensor)
    int32_t * top_r; float * score_r; int32_t * blk_r; int32_t * ext_r; int32_t * li_r = NULL; uint16_t * mf_r = NULL;
    int32_t * top_s = emu_buffer((void **) &top_r, (size_t) rows * n_top * 4, false);
    float *   sc_s  = emu_buffer((void **) &score_r, (size_t) rows * s_stride * 4, false);
    int32_t * blk_s = emu_buffer((void **) &blk_r, (size_t) n_pick * n_blk * 4, false);
    int32_t * ext_s = emu_buffer((void **) &ext_r, (size_t) rows * n_extra * 4 + 4, false);
    int32_t * li_s  = (o.outs & OUT_I32) ? emu_buffer((void **) &li_r, (size_t) rows * n_res * 4, true) : NULL;
    uint16_t * mf_s = (o.outs & OUT_F16) ? emu_buffer((void **) &mf_r, (size_t) rows * n_res * 2, true) : NULL;

    for (uint32_t b = 0; b < n_pick; ++b)
        for (uint32_t c = 0; c < n_blk; ++c)  // the last block padded with the n_kv sentinel, now and then a cell past it
            blk_r[b * n_blk + c] = (b == n_pick - 1 && c >= n_blk / 2) ? (int32_t) n_kv : (int32_t) (b * n_blk + c) + (rnd(50) == 0 ? (int32_t) n_kv : 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < s_stride; ++b) score_r[r * s_stride + b] = rnd(9) == 0 ? -INFINITY : (float) rnd(1000) / 7.0f;
        // distinct picks in any order, a few dead (-1..-3, past n_pick), with dups a few blocks twice
        uint8_t * used = calloc(n_pick, 1);
        for (uint32_t k = 0; k < n_top; ++k) {
            uint32_t p;
            do p = rnd(n_pick); while (used[p] && k < n_pick);
            used[p] = 1;
            top_r[r * n_top + k] = rnd(40) == 0 ? -1 - (int32_t) rnd(3) : rnd(40) == 0 ? (int32_t) (n_pick + rnd(9)) : (int32_t) p;
            if (o.dups && k > 0 && rnd(30) == 0) top_r[r * n_top + k] = top_r[r * n_top + rnd(k)];
        }
        free(used);
        for (uint32_t c = 0; c < n_extra; ++c) ext_r[r * n_extra + c] = rnd(10) == 0 ? (int32_t) (n_kv + c) : (int32_t) (n_kv - 1 - c - r);
    }

    struct htp_tensor t_top = { .data = (uint64_t) (uintptr_t) top_s, .ne = { n_top, rows, 1, 1 }, .nb = { 4, n_top * 4, rows * n_top * 4, rows * n_top * 4 } };
    struct htp_tensor t_sc  = { .data = (uint64_t) (uintptr_t) sc_s, .ne = { n_pick, rows, 1, 1 }, .nb = { 4, s_stride * 4, rows * s_stride * 4, rows * s_stride * 4 } };
    struct htp_tensor t_blk = { .data = (uint64_t) (uintptr_t) blk_s, .ne = { n_blk, n_pick, 1, 1 }, .nb = { 4, n_blk * 4, n_pick * n_blk * 4, n_pick * n_blk * 4 } };
    struct htp_tensor t_ext = { .data = (uint64_t) (uintptr_t) ext_s, .ne = { n_extra, rows, 1, 1 }, .nb = { 4, n_extra * 4, rows * n_extra * 4, rows * n_extra * 4 } };
    struct htp_tensor t_li  = { .data = (uint64_t) (uintptr_t) li_s, .ne = { n_res, rows, 1, 1 }, .nb = { 4, n_res * 4, rows * n_res * 4, rows * n_res * 4 } };
    struct htp_tensor t_mf  = { .data = (uint64_t) (uintptr_t) mf_s, .ne = { n_res, rows, 1, 1 }, .nb = { 2, n_res * 2, rows * n_res * 2, rows * n_res * 2 } };

    const bool both = o.outs == (OUT_I32 | OUT_F16);
    const bool f16  = o.outs == OUT_F16 || (both && o.f16_first);
    const struct htp_tensor * d0 = f16 ? &t_mf : &t_li;
    const struct htp_tensor * d1 = both ? (f16 ? &t_li : &t_mf) : NULL;

    static uint8_t spad[512 * 1024];
    const uint32_t n_hvx = o.n_hvx ? o.n_hvx : 1;
    for (uint32_t d = 0; d < n_dev; ++d) {
        struct { uint32_t n_threads, n_runs, n_jobs; } queue = { n_hvx, 0, 0 };
        struct htp_context ctx = { .mdev = { n_dev, d, { 0, 0 } }, .ddr_spad_base = spad, .ddr_spad_size = o.spad ? o.spad : sizeof(spad),
                                   .hvx_queue = (work_queue_t) &queue };
        struct htp_ops_context octx = { .ctx = &ctx, .src = { &t_top, &t_sc, &t_blk, &t_ext }, .dsts = { d0, d1 }, .n_hvx = n_hvx };
        struct htp_top_k_rows_kernel_params kp = { n_kv, n_res, n_top, n_blk, n_pick, n_extra, rows, rows, 1, o.n_threads, f16 };
        memcpy(octx.kernel_params, &kp, sizeof(kp));
        if (op_top_k_rows(&octx) != HTP_STATUS_OK) { bad++; printf("FAIL: status\n"); return; }
        if (octx.ddr_spad_used != 0) { bad++; printf("FAIL: the DDR scratch is not given back\n"); return; }
        if (o.want_jobs && n_dev == 1 && queue.n_jobs != o.want_jobs) {
            bad++; printf("FAIL n_top %u rows %u n_hvx %u: %u jobs, want %u\n", n_top, rows, n_hvx, queue.n_jobs, o.want_jobs); return;
        }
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
            const bool ok_i = !li_r || li_r[(size_t) r * n_res + e] == c;
            const bool ok_f = !mf_r || mf_r[(size_t) r * n_res + e] == (c >= 0 ? 0 : 0xfc00);
            if ((!ok_i || !ok_f) && errs++ < 1)
                printf("FAIL n_kv %u n_pick %u n_top %u n_blk %u n_extra %u n_res %u rows %u outs %d%s dev %u hvx %u thr %u%s: row %u entry %u want %d (%s)\n",
                       n_kv, n_pick, n_top, n_blk, n_extra, n_res, rows, o.outs, o.f16_first ? " f16 first" : "", n_dev, n_hvx, o.n_threads,
                       o.dups ? " dups" : "", r, e, c, ok_i ? "mask" : "list");
        }
    }
    free(picks);
    bad += errs != 0;
    ++cases;
    for (int i = 0; i < emu_n_pairs; ++i) { free(emu_pairs[i].alloc[0]); free(emu_pairs[i].alloc[1]); }
}

int main(void) {
    static const int outs[4][2] = { { OUT_I32, 0 }, { OUT_F16, 0 }, { OUT_I32 | OUT_F16, 0 }, { OUT_I32 | OUT_F16, 1 } };
    for (int oi = 0; oi < 4; ++oi)
        for (uint32_t dev = 1; dev <= 3; dev += 2)
            for (uint32_t hvx = 1; hvx <= 7; hvx += 3) {
                struct opts o = { .outs = outs[oi][0], .f16_first = outs[oi][1], .n_hvx = hvx };
                one(92160, 23040, 512, 4, 3, 2304, 1, dev, o);    // decode at -c 92160
                one(4096, 1024, 512, 4, 3, 2304, 1, dev, o);      // every block picked
                one(1000, 250, 250, 4, 3, 1280, 2, dev, o);       // fewer blocks than the budget, two sequences
                one(30720, 7680, 512, 4, 3, 2304, 5, dev, o);     // a few rows (drafts)
                one(513, 129, 64, 4, 0, 300, 3, dev, o);          // no tail
                one(2048, 2048, 100, 1, 7, 160, 4, dev, o);       // one cell a pick
                one(4096, 1024, 512, 4, 3, 2040, 1, dev, o);      // the list ends inside the picks' entries
                one(4096, 1024, 512, 4, 3, 1500, 2, dev, o);
                one(1024, 64, 64, 16, 3, 1031, 1, dev, o);        // 16 cells a pick: runs over two lines
                o.dups = true;
                one(92160, 23040, 512, 4, 3, 2304, 1, dev, o);    // a few blocks picked twice: the sort
                one(30720, 7680, 300, 3, 2, 1000, 3, dev, o);
                o.dups = false;
                one(2400000, 600000, 200, 4, 3, 1000, 1, dev, o); // more blocks than the bitmap takes: the sort
                for (int k = 0; k < 12; ++k) {
                    const uint32_t n_blk = 1 + rnd(8), n_pick = 8 + rnd(3000), n_top = 1 + rnd(n_pick < 700 ? n_pick : 700);
                    const uint32_t n_extra = rnd(9), n_res = n_top * n_blk + n_extra + rnd(300) - (rnd(4) == 0 ? rnd(n_top * n_blk) : 0);
                    o.dups = rnd(4) == 0;
                    o.n_threads = rnd(3) == 0 ? 1 + rnd(4) : 0;
                    one(n_pick * n_blk + rnd(5), n_pick, n_top, n_blk, n_extra, n_res > 0 ? n_res : 1, 1 + rnd(6), dev, o);
                }
            }

    // the jobs: chunks of >= 80 picks, one per thread; kp->n_threads caps them; a short scratch takes fewer
    const struct opts both = { .outs = OUT_I32 | OUT_F16, .n_hvx = 6 };
    struct opts o = both;
    o.want_jobs = 6; one(92160, 23040, 512, 4, 3, 2304, 1, 1, o);          // 512 picks: 6 chunks of 85-86
    o.want_jobs = 2; one(4096, 1024, 200, 4, 3, 900, 1, 1, o);             // 200 picks: 2 chunks
    o.want_jobs = 6; one(30720, 7680, 512, 4, 3, 2304, 5, 1, o);           // 5 rows: 2 chunks each, 10 units, 6 jobs
    o.want_jobs = 1; one(513, 129, 64, 4, 0, 300, 1, 1, o);                // 64 picks: one job
    o.n_threads = 3; o.want_jobs = 3; one(92160, 23040, 512, 4, 3, 2304, 1, 1, o);
    o = both; o.spad = 2 * (2048 + 2944) + 100; o.want_jobs = 2;           // a scratch for two jobs (picks + 720-word bitmap)
    one(92160, 23040, 512, 4, 3, 2304, 1, 1, o);

    printf("%s: %d top-k-rows cases (i32 and f16 lists, alone and fused, 1 and 3 devices, 1-7 threads, up to -c 92160), %d failed\n",
           bad ? "FAILED" : "PASSED", cases, bad);
    return bad != 0;
}
