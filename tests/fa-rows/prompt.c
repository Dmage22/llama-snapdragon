// The K/V traffic of a prompt ubatch through hmx_flash_attn_ext's pipelined loop, at the phone's sizes: Qwen4's QSA
// layers with a 1,024-token ubatch take one list per group of 8 tokens, 18,432 entries long (8 x 2,304), and the
// solver picks key blocks of Bc = 1,280-2,048 entries for it (hmx_fa_find_chunk_size, 4-8 MiB of VTCM). Lists are
// built as ggml_compute_forward_top_k_rows_grouped builds them: the pool blocks any token of the group picked, in
// block order, 4 cells each, then each token's tail cells, then -1 padding. Once the cache outgrows the 2,051-cell
// budget, the blocks nobody picked leave gaps, so a key block holds tens to hundreds of runs - which, by DMA, can fill
// the 256-slot ring to its last slot, and then the V sentinel or the mask behind it is dropped.
// Per kv head, as the kernel queues it: the dummy O writeback (first head), fa_push_kv_head_init (Q, block 0's K, V,
// mask), the two pops, block 1 by fa_prefetch_block, K0 popped; per step V, mask, the next K, the prefetch two ahead;
// the O store, then the next head's init before the O is popped. Every K/V pop must hand back its tile holding the
// block's listed rows, no push may be dropped, and the ring must drain.
#include "emu_env.h"
#include "rows_helpers.inc"
#include "pop_compat.h"

#define ROW_REAL 272   // q8_0, head size 256
#define ROW_PAD  384
#define NEK1     18432 // 8 x GGML_PAD(2051, 256)
#define MAX_BC   2048
#define MAX_CELLS 30720

int emu_mode = 0;
unsigned emu_copies = 0, emu_drops = 0, emu_underflow = 0, emu_dropped = 0;
emu_pair emu_pairs[EMU_PAIRS];
int emu_n_pairs = 0;

static uint8_t * kc_r, * kc_s, * vc_r, * vc_s;  // [head][cell][ROW_REAL]
static int32_t * list_r, * list_s;
static uint8_t kt[2][MAX_BC * ROW_PAD], vt[2][MAX_BC * ROW_PAD];
static uint8_t q_dst[64], q_src[64], m_dst[64], m_src[64], o_dst[64], o_src[64];
static struct htp_tensor tk, tv;
static dma_queue q;
static uint32_t BC, n_cells, head;
static int bad_here;
static unsigned rng = 7;
static unsigned rnd(unsigned n) { return (unsigned) (((uint64_t) emu_rand(&rng) << 15 | emu_rand(&rng)) % n); }

static void push_one(uint8_t * dst, uint8_t * src) { dma_queue_push(&q, dma_make_data(dst, src), 1, 1, 1, 1); }
static void push_kv(uint32_t buf, uint32_t blk) {
    const uint32_t start = blk * BC, cnt = NEK1 - start < BC ? NEK1 - start : BC;
    fa_push_rows_tile(&q, &tk, kt[buf], ROW_PAD, ROW_REAL, head, list_s + start, cnt);
    fa_push_rows_tile(&q, &tv, vt[buf], ROW_PAD, ROW_REAL, head, list_s + start, cnt);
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

// one group's list: each of 8 tokens picks 512 of the n_cells/4 pool blocks by a shared score plus its own noise
static uint32_t gen_list(float noise) {
    const uint32_t n_pool = n_cells / 4, top = 512 < n_pool ? 512 : n_pool;
    static float base[MAX_CELLS / 4], s[MAX_CELLS / 4];
    static uint8_t picked[MAX_CELLS / 4];
    static uint32_t order[MAX_CELLS / 4];
    for (uint32_t b = 0; b < n_pool; ++b) { base[b] = (float) rnd(1000000) / 1e6f; picked[b] = 0; }
    for (int j = 0; j < 8; ++j) {
        for (uint32_t b = 0; b < n_pool; ++b) { s[b] = base[b] + noise * (float) rnd(1000000) / 1e6f; order[b] = b; }
        sort_scores = s;
        qsort(order, n_pool, sizeof(uint32_t), by_score);
        for (uint32_t i = 0; i < top; ++i) picked[order[i]] = 1;
    }
    uint32_t e = 0, union_blocks = 0;
    for (uint32_t b = 0; b < n_pool; ++b) {
        if (!picked[b]) continue;
        ++union_blocks;
        for (uint32_t c = 0; c < 4; ++c) list_r[e++] = (int32_t) (b * 4 + c);
    }
    for (int j = 0; j < 8; ++j)  // each token's tail: the cells of its own unfinished block
        for (int c = 0; c < 3; ++c) list_r[e++] = (int32_t) (n_cells - 8 + j) - c > 0 ? (int32_t) (n_cells - 8 + j) - c : -1;
    while (e < NEK1) list_r[e++] = -1;
    return union_blocks;
}

static int cases = 0, bad = 0;
static unsigned max_runs_seen = 0;

static void one(uint32_t bc, uint32_t cells, float noise, int mode, uint32_t ub) {
    BC = bc; n_cells = cells;
    // the mask scan keeps the blocks with any live entry: every listed cell is live in some row of its group
    uint32_t act[NEK1 / 64 + 1], n = 0;
    for (uint32_t b = 0; b * BC < NEK1; ++b) {
        const uint32_t start = b * BC, cnt = NEK1 - start < BC ? NEK1 - start : BC;
        bool any = false;
        unsigned runs = 0;
        for (uint32_t i = 0; i < cnt; ++i) {
            const int32_t r = list_r[start + i];
            any |= r >= 0;
            runs += r >= 0 && (i == 0 || list_r[start + i - 1] < 0 || list_r[start + i - 1] != r - 1);
        }
        if (any) act[n++] = b;
        if (runs > max_runs_seen) max_runs_seen = runs;
    }
    memset(&q, 0, sizeof(q)); q.cap = RING_CAP; q.seed = 3 + cases;
    emu_mode = mode; emu_underflow = 0; emu_dropped = 0; bad_here = 0;

    push_one(o_dst, o_src);                               // the prologue's dummy O writeback
    for (head = 0; head < 2; ++head) {
        if (head == 0) {                                  // fa_push_kv_head_init (the next heads' come below)
            push_one(q_dst, q_src);
            push_kv(0, act[0]);
            push_one(m_dst, m_src);
        }
        dma_queue_pop(&q); dma_queue_pop(&q);             // the previous O writeback and Q
        if (n > 1) { push_kv(1, act[1]); push_one(m_dst, m_src); }
        check(POP_TILE(&q, true), kt[0], act[0], false);
        uint32_t buf = 0;
        for (uint32_t s = 0; s < n; ++s) {
            check(POP_TILE(&q, true), vt[buf], act[s], true);
            dma_queue_pop(&q);                            // mask
            if (s + 1 < n) check(POP_TILE(&q, true), kt[1 - buf], act[s + 1], false);
            if (s + 2 < n) { push_kv(buf, act[s + 2]); push_one(m_dst, m_src); }
            buf = 1 - buf;
        }
        push_one(o_dst, o_src);                           // the O store
        if (head + 1 < 2) {                               // the next head's init, before the O is popped
            push_one(q_dst, q_src);
            push_kv(0, act[0]);
            push_one(m_dst, m_src);
        }
    }
    dma_queue_pop(&q);                                    // the last O

    const bool failed = bad_here || emu_underflow || emu_dropped || q.pop != q.push;
    if (failed && ++bad <= 4)
        printf("FAIL Bc %u cache %u noise %.2f mode %d: %u blocks in the union, %u active key blocks: %d bad pops, "
               "%u pushes dropped, %u pops of an empty ring, %u left queued\n",
               BC, n_cells, noise, mode, ub, n, bad_here, emu_dropped, emu_underflow, q.push - q.pop);
    ++cases;
}

int main(void) {
    emu_buffer((void **) &kc_r, (void **) &kc_s, (size_t) 2 * MAX_CELLS * ROW_REAL);
    emu_buffer((void **) &vc_r, (void **) &vc_s, (size_t) 2 * MAX_CELLS * ROW_REAL);
    emu_buffer((void **) &list_r, (void **) &list_s, NEK1 * sizeof(int32_t));
    for (size_t i = 0; i < (size_t) 2 * MAX_CELLS * ROW_REAL; ++i) { kc_r[i] = (uint8_t) (i * 13 + 7); vc_r[i] = (uint8_t) (i * 31 + 3); }
    tk.nb[1] = ROW_REAL; tv.nb[1] = ROW_REAL;
    tk.data = (uint64_t) (uintptr_t) kc_s; tv.data = (uint64_t) (uintptr_t) vc_s;

    static const uint32_t bcs[] = { 1280, 1984, 2048, 768 };
    static const uint32_t caches[] = { 2048, 3072, 4096, 30720 };
    static const float noises[] = { 0.02f, 0.1f, 0.3f, 1.0f, 5.0f };
    for (unsigned ci = 0; ci < 4; ++ci) {
        tk.nb[2] = tv.nb[2] = (uint64_t) caches[ci] * ROW_REAL;   // heads one after the other
        n_cells = caches[ci];
        for (unsigned ni = 0; ni < 5; ++ni)
            for (int seed = 0; seed < 4; ++seed) {
                const uint32_t ub = gen_list(noises[ni]);
                for (unsigned bi = 0; bi < 4; ++bi)
                    for (int mode = 0; mode < 3; ++mode) one(bcs[bi], caches[ci], noises[ni], mode, ub);
            }
    }
    printf("%s: %d prompt cases (Bc 768-2048, caches 2,048-30,720 cells), %d failed; up to %u runs in a key block\n",
           bad ? "FAILED" : "PASSED", cases, bad, max_runs_seen);
    return bad != 0;
}
