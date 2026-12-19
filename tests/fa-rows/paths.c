// The K/V tile traffic of each flash-attention path, list or no list: the pushes and pops of flash_attn_ext_f16_thread_impl
// (HVX; its split-kv twin queues the same way), hmx_flash_attn_ext's pipelined loop and its sequential loop, replayed in the
// order the kernels issue them (Q, K, V, mask descriptors; block 0, the prefetches two and one ahead). The K/V pushes and
// pops are the shipped helpers cut from the source (fa_push_rows_tile, fa_pop_tile) and, without a list, the same single
// 2-D descriptor the kernels queue. Every K/V pop must hand back the tile the block went to, holding that block's rows
// (the listed cache rows, or the cache rows in order), and the queue must come out empty without ever being popped dry.
// What this checks is the helpers under each path's order; the order itself is written down here from the kernels
// (flash-attn-ops.c: HVX 1854-1965, HMX pipelined 5858-6040 + fa_prefetch_block, sequential 6080-6160, fa_push_kv_head_init),
// so a kernel that changes its order needs this changed with it. test-backend-ops runs the kernels themselves on the phone.
#include "emu_env.h"
#include "rows_helpers.inc"
#include "pop_compat.h"

#define CELLS 1024
#define ROWB  512
#define BC    64
#define MAXB  ((CELLS + BC - 1) / BC)

int emu_mode = 0;
unsigned emu_copies = 0, emu_drops = 0, emu_underflow = 0, emu_dropped = 0;
emu_pair emu_pairs[EMU_PAIRS];
int emu_n_pairs = 0;

static uint8_t (*kc_r)[CELLS][ROWB], (*kc_s)[CELLS][ROWB];   // K cache [head][cell][byte]: memory, and what loads see
static uint8_t (*vc_r)[CELLS][ROWB], (*vc_s)[CELLS][ROWB];
static int32_t * list_r, * list_s;
static uint8_t kt[2][BC * ROWB], vt[2][BC * ROWB];            // the VTCM tiles, two buffers each
static uint8_t q_dst[64], q_src[64], m_dst[16][64], m_src[16][64];

static struct htp_tensor tk, tv;
static dma_queue q;
static bool rows;            // the op has a list
static bool legacy_seq;      // replay the sequential loop's prefetch as it was before a3efe78 (no list): must be caught
static uint32_t head, row_real, row_pad, nek1;
static int bad_here;

static unsigned rng = 5;
static unsigned rnd(unsigned n) { return emu_rand(&rng) % n; }

static void push_kv_tiles(uint8_t * k_tile, uint8_t * v_tile, uint32_t blk, bool through_list) {
    const uint32_t start = blk * BC, cnt = nek1 - start < BC ? nek1 - start : BC;
    if (through_list) {
        fa_push_rows_tile(&q, &tk, k_tile, row_pad, row_real, head, list_s + start, cnt);
        fa_push_rows_tile(&q, &tv, v_tile, row_pad, row_real, head, list_s + start, cnt);
    } else {
        dma_queue_push(&q, dma_make_data(k_tile, tk.data + (dma_addr_t) start * tk.nb[1] + (dma_addr_t) head * tk.nb[2]), row_pad, tk.nb[1], row_real, cnt);
        dma_queue_push(&q, dma_make_data(v_tile, tv.data + (dma_addr_t) start * tv.nb[1] + (dma_addr_t) head * tv.nb[2]), row_pad, tv.nb[1], row_real, cnt);
    }
}
static void push_kv(uint8_t * k_tile, uint8_t * v_tile, uint32_t blk) { push_kv_tiles(k_tile, v_tile, blk, rows); }
static void push_one(uint8_t * dst, uint8_t * src) { dma_queue_push(&q, dma_make_data(dst, src), 1, 1, 1, 1); }
static void push_mask(uint32_t mg) { for (uint32_t g = 0; g < mg; ++g) push_one(m_dst[g], m_src[g]); }
static void pop_plain(uint32_t n) { for (uint32_t i = 0; i < n; ++i) dma_queue_pop(&q); }

static void check(const char * what, void * got, uint8_t * tile, uint32_t blk, bool is_v) {
    if (got != (void *) tile) {
        bad_here++;
        return;
    }
    const uint32_t start = blk * BC, cnt = nek1 - start < BC ? nek1 - start : BC;
    uint8_t (*c)[CELLS][ROWB] = is_v ? vc_r : kc_r;
    for (uint32_t i = 0; i < cnt; ++i) {
        const int32_t cell = rows ? list_r[start + i] : (int32_t) (start + i);
        const uint8_t * t = tile + (size_t) i * row_pad;
        const bool ok = cell < 0 ? (t[0] == 0 && memcmp(t, t + 1, row_pad - 1) == 0) : memcmp(t, &c[head][cell][0], row_real) == 0;
        if (!ok) {
            bad_here++;
            return;
        }
    }
}

// flash_attn_ext_f16_thread_impl: Q rows, then blocks 0 and 1 (K, V, mask); per block pop K, V, mask, then refill
// the same tiles with the block two ahead
static void path_hvx(const uint32_t * act, uint32_t n, bool mask, uint32_t G) {
    for (uint32_t g = 0; g < G; ++g) push_one(q_dst, q_src);
    for (uint32_t s = 0; s < n && s < 2; ++s) {
        push_kv(kt[s % 2], vt[s % 2], act[s]);
        if (mask) push_mask(1);
    }
    pop_plain(G);
    for (uint32_t s = 0; s < n; ++s) {
        check("K", POP_TILE(&q, rows), kt[s % 2], act[s], false);
        check("V", POP_TILE(&q, rows), vt[s % 2], act[s], true);
        if (mask) pop_plain(1);
        if (s + 2 < n) {
            push_kv(kt[s % 2], vt[s % 2], act[s + 2]);
            if (mask) push_mask(1);
        }
    }
}

// hmx_flash_attn_ext, pipelined (3+ blocks, mask broadcast): fa_push_kv_head_init (Q, block 0 + mask), block 1 by
// fa_prefetch_block; K0 popped ahead; per step pop V, mask, the next K, and prefetch two ahead into this step's buffer
static void path_hmx_pipe(const uint32_t * act, uint32_t n, bool mask) {
    push_one(q_dst, q_src);
    if (n > 0) {
        push_kv(kt[0], vt[0], act[0]);
        if (mask) push_mask(1);
    }
    pop_plain(1);
    if (n > 1) {
        push_kv(kt[1], vt[1], act[1]);
        if (mask) push_mask(1);
    }
    if (n == 0) return;
    check("K", POP_TILE(&q, rows), kt[0], act[0], false);
    uint32_t buf = 0;
    for (uint32_t s = 0; s < n; ++s) {
        check("V", POP_TILE(&q, rows), vt[buf], act[s], true);
        if (mask) pop_plain(1);
        if (s + 1 < n) check("K", POP_TILE(&q, rows), kt[1 - buf], act[s + 1], false);
        if (s + 2 < n) {
            push_kv(kt[buf], vt[buf], act[s + 2]);
            if (mask) push_mask(1);
        }
        buf = 1 - buf;
    }
}

// hmx_flash_attn_ext, sequential (under 3 blocks, or a mask per head: mg descriptors a block): init queues Q and
// block 0's K/V only; per step queue the mask, prefetch the next K/V into the other buffer, pop K, V, mask
static void path_hmx_seq(const uint32_t * act, uint32_t n, bool mask, uint32_t mg) {
    push_one(q_dst, q_src);
    if (n > 0) push_kv(kt[0], vt[0], act[0]);
    pop_plain(1);
    uint32_t buf = 0;
    for (uint32_t s = 0; s < n; ++s) {
        if (mask) push_mask(mg);
        if (s + 1 < n) push_kv_tiles(kt[1 - buf], vt[1 - buf], act[s + 1], rows && !legacy_seq);
        check("K", POP_TILE(&q, rows), kt[buf], act[s], false);
        check("V", POP_TILE(&q, rows), vt[buf], act[s], true);
        if (mask) pop_plain(mg);
        buf = 1 - buf;
    }
}

static void gen_list(void) {
    int32_t r = 0;
    for (uint32_t i = 0; i < nek1; ++i) {
        if (rnd(6) == 0) { list_r[i] = -1; continue; }
        r = rnd(4) ? r + 1 : (int32_t) (rnd(CELLS / 4) * 4);  // runs of picks, jumps between them
        if (r >= CELLS) r = 0;
        list_r[i] = r;
    }
}

static int cases = 0, bad = 0;
static int tally[3][2][2];   // [path][list][failed]

static void one(int path, bool with_list, const uint32_t * act, uint32_t n, bool mask, uint32_t mg, int mode, uint32_t layout, uint32_t h) {
    static const uint32_t layouts[][2] = { { 512, 512 }, { 272, 384 } };  // f16 head 256; q8_0 head 256
    rows = with_list; head = h; row_real = layouts[layout][0]; row_pad = layouts[layout][1];
    nek1 = with_list ? 600 : CELLS - 40;   // a short last block either way
    for (uint32_t hh = 0; hh < 2; ++hh)
        for (uint32_t c = 0; c < CELLS; ++c)
            for (uint32_t b = 0; b < ROWB; ++b) {
                kc_r[hh][c][b] = (uint8_t) (13 * c + 7 * b + 29 * hh + cases);
                vc_r[hh][c][b] = (uint8_t) (31 * c + 3 * b + 17 * hh + 2 * cases + 1);
            }
    if (with_list) gen_list();
    memset(kt, 0xA5, sizeof(kt)); memset(vt, 0xA5, sizeof(vt));
    memset(&q, 0, sizeof(q)); q.cap = RING_CAP; q.seed = 3 + cases;
    emu_mode = mode; emu_underflow = 0; emu_dropped = 0; bad_here = 0;

    if (path == 0) path_hvx(act, n, mask, 8);
    else if (path == 1) path_hmx_pipe(act, n, mask);
    else path_hmx_seq(act, n, mask, mg);

    const bool drained = q.pop == q.push;
    const bool failed = bad_here || emu_underflow || emu_dropped || !drained;
    tally[path][with_list][failed]++;
    if (failed) {
        ++bad;
        if (bad <= 3) {
            printf("FAIL %s %s%s blocks %u mask %d/%u mode %d row %u/%u head %u: %d bad pops, %u pops of an empty queue, %u left queued\n",
                   path == 0 ? "HVX" : path == 1 ? "HMX-pipelined" : "HMX-sequential", with_list ? "list" : "no list",
                   legacy_seq ? " (pre-a3efe78 prefetch)" : "", n, mask, mg, mode, row_real, row_pad, head, bad_here,
                   emu_underflow, q.push - q.pop);
        }
    }
    ++cases;
}

int main(int argc, char ** argv) {
    legacy_seq = argc > 1 && strcmp(argv[1], "legacy-seq") == 0;
    emu_buffer((void **) &kc_r, (void **) &kc_s, sizeof(*kc_r) * 2);
    emu_buffer((void **) &vc_r, (void **) &vc_s, sizeof(*vc_r) * 2);
    emu_buffer((void **) &list_r, (void **) &list_s, CELLS * sizeof(int32_t));
    tk.nb[1] = ROWB; tk.nb[2] = sizeof(kc_r[0]); tk.data = (uint64_t) (uintptr_t) kc_s; tk.ne[1] = CELLS; tk.ne[2] = 2;
    tv.nb[1] = ROWB; tv.nb[2] = sizeof(vc_r[0]); tv.data = (uint64_t) (uintptr_t) vc_s; tv.ne[1] = CELLS; tv.ne[2] = 2;

    // the active blocks after the mask scan: none, one, two, three, a gapped set, every block (the last one short)
    static const uint32_t a0[] = { 0 }, a1[] = { 0, 1 }, a2[] = { 0, 1, 2 }, a3[] = { 0, 2, 3, 5, 8 }, a4[] = { 1, 4, 6, 7, 9 };
    static uint32_t aall[MAXB];
    struct { const uint32_t * a; uint32_t n; } sets[] = { { a0, 0 }, { a0, 1 }, { a1, 2 }, { a2, 3 }, { a3, 5 }, { a4, 5 }, { aall, 0 } };
    const int n_sets = sizeof(sets) / sizeof(sets[0]);

    for (int path = 0; path < 3; ++path) {
        for (int with_list = 0; with_list < 2; ++with_list) {
            const uint32_t n_blk = ((with_list ? 600 : CELLS - 40) + BC - 1) / BC;
            for (uint32_t i = 0; i < n_blk; ++i) aall[i] = i;
            sets[n_sets - 1].n = n_blk;
            for (int si = 0; si < n_sets; ++si) {
                if (path == 1 && sets[si].n < 3 && sets[si].n != 0) continue;  // the pipelined loop needs 3+ blocks
                for (int mask = 0; mask < 2; ++mask) {
                    for (uint32_t mg = 1; mg <= (path == 2 && mask ? 8u : 1u); mg += 7) {
                        for (int mode = 0; mode < 3; ++mode) {
                            for (uint32_t layout = 0; layout < 2; ++layout) {
                                for (uint32_t h = 0; h < 2; ++h) {
                                    one(path, with_list, sets[si].a, sets[si].n, mask, mg, mode, layout, h);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    static const char * names[] = { "HVX", "HMX pipelined", "HMX sequential" };
    for (int p = 0; p < 3; ++p)
        for (int l = 0; l < 2; ++l)
            printf("  %-15s %-8s %3d passed, %3d failed\n", names[p], l ? "list" : "no list", tally[p][l][0], tally[p][l][1]);
    printf("%s: %d path cases, %d failed%s\n", bad ? "FAILED" : "PASSED", cases, bad, legacy_seq ? " (sequential prefetch as before a3efe78)" : "");
    return bad != 0;
}
