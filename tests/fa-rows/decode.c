// The K/V traffic of a decode token through hmx_flash_attn_ext's pipelined loop at deep caches: one list a token,
// 2,304 entries (its top 512 pool blocks of 4 cells in block order, its 3 tail cells, -1 padding), key blocks of
// Bc 768. The picks are drawn from a score that is white noise (scattered: up to ~192 runs a tile) or an AR(1) walk
// over the blocks (clustered, as real picks tend to be), at caches of 8K-96K cells (the phone runs -c 92160). Same order and checks as prompt.c:
// every pop its tile with the listed rows, no push dropped, the ring drained. It also counts the tiles that took the
// direct copy (runs + 1 + FA_ROWS_RING_RESERVE past the free slots) and the ring's deepest fill, at a 256 ring and at
// the shipped one (RING_CAP, from main.c's HTP_DMA_QUEUE_CAPACITY).
#include "emu_env.h"
#include "rows_helpers.inc"
#include "pop_compat.h"

#define ROW_REAL  272   // q8_0, head size 256
#define ROW_PAD   384
#define NEK1      2304  // GGML_PAD(2051, 256)
#define BC        768
#define MAX_CELLS 98304

int emu_mode = 0;
unsigned emu_copies = 0, emu_drops = 0, emu_underflow = 0, emu_dropped = 0;
emu_pair emu_pairs[EMU_PAIRS];
int emu_n_pairs = 0;

static uint8_t * kc_r, * kc_s, * vc_r, * vc_s;  // [head][cell][ROW_REAL]
static int32_t * list_r, * list_s;
static uint8_t kt[2][BC * ROW_PAD], vt[2][BC * ROW_PAD];
static uint8_t q_dst[64], q_src[64], m_dst[64], m_src[64], o_dst[64], o_src[64];
static struct htp_tensor tk, tv;
static dma_queue q;
static uint32_t n_cells, head;
static int bad_here;
static unsigned tiles, direct_tiles, max_depth;
static unsigned rng = 7;
static unsigned rnd(unsigned n) { return (unsigned) (((uint64_t) emu_rand(&rng) << 15 | emu_rand(&rng)) % n); }
static float frnd(void) { return (float) rnd(1000000) / 1e6f; }

static void note_depth(void) { if (q.push - q.pop > max_depth) max_depth = q.push - q.pop; }
static void push_one(uint8_t * dst, uint8_t * src) { dma_queue_push(&q, dma_make_data(dst, src), 1, 1, 1, 1); note_depth(); }
static void push_tile(struct htp_tensor * t, uint8_t * tile, uint32_t start, uint32_t cnt) {
    bool live = false;
    for (uint32_t i = 0; i < cnt; ++i) live |= list_r[start + i] >= 0;
    const unsigned before = q.push;
    fa_push_rows_tile(&q, t, tile, ROW_PAD, ROW_REAL, head, list_s + start, cnt);
    note_depth();
    if (live) { ++tiles; direct_tiles += q.push - before == 1; }  // only the sentinel queued: the rows were copied
}
static void push_kv(uint32_t buf, uint32_t blk) {
    const uint32_t start = blk * BC, cnt = NEK1 - start < BC ? NEK1 - start : BC;
    push_tile(&tk, kt[buf], start, cnt);
    push_tile(&tv, vt[buf], start, cnt);
}
static void check(void * got, uint8_t * tile, uint32_t blk, bool is_v) {
    if (got != (void *) tile) { bad_here++; return; }
    const uint32_t start = blk * BC, cnt = NEK1 - start < BC ? NEK1 - start : BC;
    const uint8_t * c = is_v ? vc_r : kc_r;
    for (uint32_t i = 0; i < cnt; ++i) {
        const int32_t cell = list_r[start + i];
        const uint8_t * t = tile + (size_t) i * ROW_PAD;
        const bool ok = cell < 0 ? (t[0] == 0 && memcmp(t, t + 1, ROW_PAD - 1) == 0)
                                 : memcmp(t, c + ((size_t) head * n_cells + cell) * ROW_REAL, ROW_REAL) == 0;
        if (!ok) { bad_here++; return; }
    }
}

static const float * sort_scores;
static int by_score(const void * a, const void * b) {
    const float x = sort_scores[*(const uint32_t *) a], y = sort_scores[*(const uint32_t *) b];
    return x < y ? 1 : x > y ? -1 : 0;
}

// one token's list; rho 0: white-noise scores, else an AR(1) walk with that correlation from block to block
static void gen_list(float rho) {
    const uint32_t n_pool = n_cells / 4, top = 512 < n_pool ? 512 : n_pool;
    static float s[MAX_CELLS / 4];
    static uint8_t picked[MAX_CELLS / 4];
    static uint32_t order[MAX_CELLS / 4];
    float w = 0.0f;
    for (uint32_t b = 0; b < n_pool; ++b) {
        w = rho * w + (1.0f - rho) * (frnd() - 0.5f);
        s[b] = w + (rho > 0.0f ? 0.02f * frnd() : 0.0f);
        order[b] = b; picked[b] = 0;
    }
    sort_scores = s;
    qsort(order, n_pool, sizeof(uint32_t), by_score);
    for (uint32_t i = 0; i < top; ++i) picked[order[i]] = 1;
    uint32_t e = 0;
    for (uint32_t b = 0; b < n_pool; ++b)
        if (picked[b]) for (uint32_t c = 0; c < 4; ++c) list_r[e++] = (int32_t) (b * 4 + c);
    for (int c = 0; c < 3; ++c) list_r[e++] = (int32_t) (n_cells - 3 + c);
    while (e < NEK1) list_r[e++] = -1;
}

static int cases = 0, bad = 0;

static void one(uint32_t cells, size_t cap, int mode) {
    n_cells = cells;
    uint32_t act[NEK1 / BC + 1], n = 0;
    for (uint32_t b = 0; b * BC < NEK1; ++b) {
        const uint32_t start = b * BC, cnt = NEK1 - start < BC ? NEK1 - start : BC;
        bool any = false;
        for (uint32_t i = 0; i < cnt; ++i) any |= list_r[start + i] >= 0;
        if (any) act[n++] = b;
    }
    memset(&q, 0, sizeof(q)); q.cap = cap; q.seed = 5 + cases;
    emu_mode = mode; emu_underflow = 0; emu_dropped = 0; bad_here = 0;

    push_one(o_dst, o_src);
    for (head = 0; head < 2; ++head) {
        if (head == 0) { push_one(q_dst, q_src); push_kv(0, act[0]); push_one(m_dst, m_src); }
        dma_queue_pop(&q); dma_queue_pop(&q);
        if (n > 1) { push_kv(1, act[1]); push_one(m_dst, m_src); }
        check(POP_TILE(&q, true), kt[0], act[0], false);
        uint32_t buf = 0;
        for (uint32_t s = 0; s < n; ++s) {
            check(POP_TILE(&q, true), vt[buf], act[s], true);
            dma_queue_pop(&q);
            if (s + 1 < n) check(POP_TILE(&q, true), kt[1 - buf], act[s + 1], false);
            if (s + 2 < n) { push_kv(buf, act[s + 2]); push_one(m_dst, m_src); }
            buf = 1 - buf;
        }
        push_one(o_dst, o_src);
        if (head + 1 < 2) { push_one(q_dst, q_src); push_kv(0, act[0]); push_one(m_dst, m_src); }
    }
    dma_queue_pop(&q);

    const bool failed = bad_here || emu_underflow || emu_dropped || q.pop != q.push;
    if (failed && ++bad <= 4)
        printf("FAIL cache %u ring %zu mode %d: %d bad pops, %u pushes dropped, %u pops of an empty ring, %u left queued\n",
               cells, cap, mode, bad_here, emu_dropped, emu_underflow, q.push - q.pop);
    ++cases;
}

int main(void) {
    emu_buffer((void **) &kc_r, (void **) &kc_s, (size_t) 2 * MAX_CELLS * ROW_REAL);
    emu_buffer((void **) &vc_r, (void **) &vc_s, (size_t) 2 * MAX_CELLS * ROW_REAL);
    emu_buffer((void **) &list_r, (void **) &list_s, NEK1 * sizeof(int32_t));
    for (size_t i = 0; i < (size_t) 2 * MAX_CELLS * ROW_REAL; ++i) { kc_r[i] = (uint8_t) (i * 13 + 7); vc_r[i] = (uint8_t) (i * 31 + 3); }
    tk.nb[1] = ROW_REAL; tv.nb[1] = ROW_REAL;
    tk.data = (uint64_t) (uintptr_t) kc_s; tv.data = (uint64_t) (uintptr_t) vc_s;

    static const uint32_t caches[] = { 8192, 16384, 32768, 49152, 65536, 81920, 92160, 98304 };
    static const float rhos[] = { 0.0f, 0.9f, 0.98f };
    const size_t caps[] = { 256, RING_CAP };
    printf("decode tiles (Bc %d) that took the direct copy, of those with listed rows; the ring's deepest fill\n", BC);
    for (unsigned ri = 0; ri < 3; ++ri) {
        printf("  picks %s:\n", rhos[ri] == 0.0f ? "scattered (white-noise scores)" : rhos[ri] < 0.95f ? "clustered (AR(1) 0.9)" : "clustered (AR(1) 0.98)");
        for (unsigned ci = 0; ci < 8; ++ci) {
            tk.nb[2] = tv.nb[2] = (uint64_t) caches[ci] * ROW_REAL;
            n_cells = caches[ci];
            printf("    cache %6u:", caches[ci]);
            for (unsigned k = 0; k < 2; ++k) {
                tiles = direct_tiles = max_depth = 0;
                for (int seed = 0; seed < 6; ++seed) {
                    rng = 7 + 131 * seed + ci;
                    gen_list(rhos[ri]);
                    for (int mode = 0; mode < 3; ++mode) one(caches[ci], caps[k], mode);
                }
                printf("  ring %4zu: %3.0f%% direct, depth %3u", caps[k], 100.0 * direct_tiles / (tiles ? tiles : 1), max_depth);
            }
            printf("\n");
        }
    }
    printf("%s: %d decode cases (caches 8,192-98,304 cells, rings 256 and %d), %d failed\n", bad ? "FAILED" : "PASSED", cases, RING_CAP, bad);
    return bad != 0;
}
