// fa_push_rows_tile against a plain reference gather: the tile the compute stages receive in rows mode
// must be the listed cache rows at their list positions, padding slots zeroed, whatever the list, the row
// layout, the head, the DMA's completion timing and the ring's size - and the list must be read after its
// cache lines are dropped (the caches hold the previous graph's copy until then). build.sh extracts the
// shipped functions' text into rows_helpers.inc, so this runs the kernel's own code.
#include "emu_env.h"
#include "rows_helpers.inc"
#include "pop_compat.h"

#define MAX_CELLS 4096
#define MAX_ROW   512
#define BLOCK    64

int emu_mode = 0;
unsigned emu_copies = 0;
unsigned emu_drops = 0;
unsigned emu_underflow = 0;
unsigned emu_dropped = 0;
emu_pair emu_pairs[EMU_PAIRS];
int emu_n_pairs = 0;

static uint8_t (*cache_r)[MAX_CELLS][MAX_ROW];   // [head][cell][byte]: what the cache holds
static uint8_t (*cache_s)[MAX_CELLS][MAX_ROW];   // what scalar loads of it would see
static int32_t * list_r, * list_s;

static uint8_t tile[2][BLOCK * MAX_ROW];
static int bad = 0, cases = 0;
static uint32_t list_live;

static unsigned rng_state = 7;
static unsigned rnd(unsigned n) { return emu_rand(&rng_state) % n; }

// the list generators fill the entries and return how many DMA runs a correct scan makes of them
static uint32_t gen_list(int kind, uint32_t rows, uint32_t n_cells) {
    for (uint32_t i = 0; i < BLOCK; ++i) list_r[i] = -1;
    switch (kind) {
        case 0:  // picks: runs of 4 cells, each 16 cells past the last, as kpool = 4 gives
            for (uint32_t i = 0; i < rows; i += 4) {
                const int32_t r = (int32_t) ((i / 4) * 4 + 16) % (int32_t) n_cells;
                for (uint32_t k = 0; k < 4 && i + k < rows; ++k) list_r[i + k] = r + (int32_t) k;
            }
            break;
        case 1:  // every other entry padding, the live ones scattered
            for (uint32_t i = 0; i < rows; ++i) list_r[i] = (i & 1) ? -1 : (int32_t) (rnd(n_cells) & ~1u);
            break;
        case 2:  // all padding
            break;
        case 3:  // random: adjacent picks sometimes merge into longer runs
            {
                int32_t r = 0;
                for (uint32_t i = 0; i < rows; ++i) {
                    if (rnd(5) == 0) { list_r[i] = -1; continue; }
                    r = rnd(3) ? r + (int32_t) (1 + rnd(3)) : (int32_t) rnd(n_cells);
                    if (r >= (int32_t) n_cells) r = (int32_t) rnd(n_cells);
                    list_r[i] = r;
                }
            }
            break;
        case 4:  // cache row 0 right after padding: the run count's edge
            list_r[0] = -1; list_r[1] = 0; list_r[2] = -1; list_r[3] = 0; list_r[4] = 1; list_r[5] = 2; list_r[6] = -1; list_r[7] = 0;
            break;
        case 5:  // every entry a different, non-adjacent cell: the most runs there can be
            for (uint32_t i = 0; i < rows; ++i) list_r[i] = (int32_t) ((i * 2 + 1) % n_cells);
            break;
    }
    uint32_t runs = 0, live = 0;
    for (uint32_t i = 0; i < rows; ++i) {
        runs += list_r[i] >= 0 && (i == 0 || list_r[i - 1] < 0 || list_r[i - 1] != list_r[i] - 1);
        live += list_r[i] >= 0;
    }
    list_live = live;
    return runs;
}

static void one(int kind, uint32_t rows, size_t row_real, size_t row_padded, uint32_t ik2, int mode, size_t cap, unsigned pre) {
    const uint32_t n_cells = 1000;
    const uint32_t runs = gen_list(kind, rows, n_cells) & 0xffffu;
    const uint32_t live = list_live;  // set by gen_list: the entries that name a cache row
    // the cache changes from graph to graph; the caches' copy of it does not, until its lines are dropped
    for (uint32_t h = 0; h < 2; ++h) {
        for (uint32_t c = 0; c < n_cells; ++c) {
            for (size_t b = 0; b < row_real; ++b) cache_r[h][c][b] = (uint8_t) (17 * c + 3 * b + 91 * h + 5 + cases);
        }
    }

    struct htp_tensor t = { 0 };
    t.ne[0] = 256; t.ne[1] = n_cells; t.ne[2] = 2;
    t.nb[1] = MAX_ROW;                // the cache's row stride: neither of the tile's row sizes
    t.nb[2] = sizeof(cache_r[0]);     // the second head starts where the array's second plane does
    t.data = (uint64_t) (uintptr_t) cache_s;

    dma_queue q = { 0 };
    q.cap = cap; q.seed = 11 + cases;
    emu_mode = mode; emu_copies = 0; emu_drops = 0; emu_underflow = 0; emu_dropped = 0;
    static uint8_t scratch[16];
    for (unsigned i = 0; i < pre; ++i) dma_queue_push(&q, dma_make_data(scratch, scratch), 0, 0, 0, 0);  // descriptors already in flight
    uint8_t * tl = &tile[0][0];
    memset(tile, 0xA5, sizeof(tile));
    fa_push_rows_tile(&q, &t, tl, row_padded, row_real, ik2, list_s, rows);

    const unsigned pushed = q.push;
    for (unsigned i = 0; i < pre; ++i) dma_queue_pop(&q);  // the descriptors queued first retire first
    void * const got = POP_TILE(&q, true);  // the popper the kernels use
    const bool empty = q.pop == q.push;
    // with room for the runs they go by DMA (one transfer each), otherwise by plain copies: none
#ifdef FA_ROWS_RING_RESERVE
    // and room to spare for what the kernels queue before their next pop
    const bool by_dma = (size_t) runs + 1 + FA_ROWS_RING_RESERVE <= cap - 1 - pre;
#else
    const bool by_dma = (size_t) runs + 2 <= cap - pre;
#endif
    const unsigned want_copies = by_dma ? runs : 0;
    // the list's lines are dropped before the scan; rows loaded in place have theirs dropped too
    const unsigned list_lines = (unsigned) ((rows * sizeof(int32_t) + 63) / 64);
    const unsigned row_lines = (unsigned) ((row_real + 63) / 64);
    const unsigned want_drops = list_lines + (by_dma ? 0 : live * row_lines);

    // the reference gather, from the cache itself
    static uint8_t want[BLOCK * MAX_ROW];
    memset(want, 0xA5, sizeof(want));
    for (uint32_t i = 0; i < rows; ++i) {
        if (list_r[i] < 0) {
            memset(want + i * row_padded, 0, row_padded);
        } else {
            memcpy(want + i * row_padded, &cache_r[ik2][list_r[i]][0], row_real);
        }
    }

    int ok = got == (void *) tl && empty && emu_underflow == 0 && emu_dropped == 0 && pushed == pre + (by_dma ? runs + 1 : 1) && emu_copies == want_copies &&
             emu_drops == want_drops && memcmp(want, tile, sizeof(want)) == 0;
    if (!ok) {
        ++bad;
        printf("FAIL kind %d rows %u row %zu/%zu head %u mode %d cap %zu pre %u: dst %s empty %d pushed %u (want %u) copies %u (want %u) "
               "dropped %u lines (want %u) tile %s\n",
               kind, rows, row_real, row_padded, ik2, mode, cap, pre, got == (void *) tl ? "ok" : "WRONG", empty,
               pushed, pre + (by_dma ? runs + 1 : 1), emu_copies, want_copies, emu_drops, want_drops,
               memcmp(want, tile, sizeof(want)) ? "WRONG" : "ok");
    }
    ++cases;
}

int main(void) {
    emu_buffer((void **) &cache_r, (void **) &cache_s, sizeof(*cache_r) * 2);
    emu_buffer((void **) &list_r, (void **) &list_s, BLOCK * sizeof(int32_t));

    static const size_t layouts[][2] = { { 512, 512 }, { 272, 384 }, { 336, 384 }, { 496, 512 } };  // f16 DK 256; q8_0 DK 256; q8_0 DK 320; padded
    for (int kind = 0; kind < 6; ++kind) {
        for (int ri = 0; ri < 4; ++ri) {
            for (uint32_t ik2 = 0; ik2 < 2; ++ik2) {
                for (int mode = 0; mode < 3; ++mode) {
                    one(kind, BLOCK, layouts[ri][0], layouts[ri][1], ik2, mode, 256, 0);      // the ring's size, empty: the DMA path
                    one(kind, BLOCK, layouts[ri][0], layouts[ri][1], ik2, mode, 256, 40);     // holding another block's descriptors
                    one(kind, 7, layouts[ri][0], layouts[ri][1], ik2, mode, 256, 0);          // a tail block
                    one(kind, BLOCK, layouts[ri][0], layouts[ri][1], ik2, mode, 256, 250);    // nearly full: short lists still by DMA,
                    one(kind, BLOCK, layouts[ri][0], layouts[ri][1], ik2, mode, 4, 0);        // long ones by copies
                    one(kind, BLOCK, layouts[ri][0], layouts[ri][1], ik2, mode, RING_CAP, RING_CAP - 70);  // the shipped ring, nearly full
                }
            }
        }
    }

    // fa_rows_list: the entries of one block and q slice are where the pointer says
    {
        int32_t * lists_r, * lists_s;
        emu_buffer((void **) &lists_r, (void **) &lists_s, 3 * 300 * sizeof(int32_t));
        for (size_t i = 0; i < 3 * 300; ++i) lists_r[i] = (int32_t) i;
        struct htp_tensor kv = { 0 };
        kv.ne[0] = 300; kv.ne[1] = 3; kv.nb[1] = 300 * sizeof(int32_t);
        kv.data = (uint64_t) (uintptr_t) lists_s;
        for (uint32_t s = 0; s < 3; ++s) {
            for (uint32_t start = 0; start < 300; start += 64) {
                const int32_t * p = fa_rows_list(&kv, s, start);
                if (p != lists_s + s * 300 + start) { ++bad; printf("FAIL fa_rows_list slice %u start %u\n", s, start); }
                ++cases;
            }
        }
    }

    printf("%s: %d cases, %d failed\n", bad ? "FAILED" : "PASSED", cases, bad);
    return bad != 0;
}
