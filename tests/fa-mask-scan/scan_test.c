// Host test of fa_scan_active_blocks / fa_scan_mask_strip_hvx (htp/flash-attn-ops.c), cut out of the source at
// build time (scan.inc). Checks the active-block list and tile masks against a plain reference for k-pool-like
// sparse masks (2,051 live cells in groups of 4, the rest -inf) over decode caches of 8K..92K cells with the HVX
// decode scratch (64 KB), prompt strips, and the HMX tile-mask path. Built with -DOLD it runs the pre-fix code
// and prints how many blocks it reports (all of them once the mask row outgrows the scratch).
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint16_t __fp16;  // only bit patterns are compared
typedef uint64_t dma_addr_t;
typedef struct { dma_addr_t dst, src; } dma_data;
#define dma_make_data(d, s) ((dma_data) { (dma_addr_t) (uintptr_t) (d), (dma_addr_t) (uintptr_t) (s) })
typedef struct { int dummy; } dma_queue;
static dma_data last_dma;
static size_t   dma_bytes;
static void dma_queue_push(dma_queue * q, dma_data d, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows) {
    (void) q;
    for (size_t r = 0; r < nrows; ++r) {
        memcpy((uint8_t *) (uintptr_t) d.dst + r * dst_stride, (const uint8_t *) (uintptr_t) d.src + r * src_stride, row_size);
    }
    // poison the row tails the kernel may load (masked off) so a read past them would show
    for (size_t r = 0; r < nrows; ++r) {
        if (dst_stride > row_size) {
            memset((uint8_t *) (uintptr_t) d.dst + r * dst_stride + row_size, 0x11, dst_stride - row_size);
        }
    }
    dma_bytes += row_size * nrows;
    last_dma = d;
}
static dma_data dma_queue_pop(dma_queue * q) { (void) q; return last_dma; }

struct htp_tensor { uint64_t data; uint64_t nb[4]; uint32_t ne[4]; };

typedef struct { int dummy; } htp_thread_t;
typedef struct work_queue_s * work_queue_t;
typedef void (*work_queue_func_t)(const htp_thread_t *, unsigned int, unsigned int, void *);
static int wq_runs;
static void work_queue_run(work_queue_t q, work_queue_func_t f, void * data, unsigned int n) {
    (void) q;
    ++wq_runs;
    for (unsigned i = 0; i < n; ++i) f(NULL, n, i, data);
}

struct fastdiv_values { uint32_t d; };
static struct fastdiv_values init_fastdiv_values(uint32_t d) { struct fastdiv_values v = { d }; return v; }
static uint32_t fastdiv(uint32_t n, const struct fastdiv_values * v) { return n / v->d; }

#define MIN(a, b) ((a) < (b) ? (a) : (b))
static size_t hex_round_up(size_t n, size_t m) { return (n + m - 1) / m * m; }
static uint32_t hex_align_up(uint32_t n, uint32_t m) { return (n + m - 1) / m * m; }
#define HMX_FP16_TILE_N_ROWS 32
#define FA_MAX_ROW_TILES 128
#define FA_MAX_KV_BLOCKS 2048
#define HTP_MAX_NHVX 8

// ---- HVX stand-ins (128-byte vectors, byte predicates) ----
typedef struct { uint8_t b[128]; } HVX_Vector;
typedef struct { uint8_t b[128]; } HVX_VectorPred;
static HVX_Vector Q6_Vh_vsplat_R(uint32_t x) { HVX_Vector v; for (int i = 0; i < 64; ++i) { v.b[2*i] = x & 0xFF; v.b[2*i+1] = (x >> 8) & 0xFF; } return v; }
static HVX_Vector Q6_V_vzero(void) { HVX_Vector v; memset(&v, 0, sizeof v); return v; }
static HVX_Vector Q6_V_vor_VV(HVX_Vector a, HVX_Vector b) { for (int i = 0; i < 128; ++i) a.b[i] |= b.b[i]; return a; }
static HVX_Vector Q6_V_vxor_VV(HVX_Vector a, HVX_Vector b) { for (int i = 0; i < 128; ++i) a.b[i] ^= b.b[i]; return a; }
static HVX_Vector Q6_V_vand_VV(HVX_Vector a, HVX_Vector b) { for (int i = 0; i < 128; ++i) a.b[i] &= b.b[i]; return a; }
static HVX_VectorPred Q6_Q_vcmp_eq_VhVh(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPred q; for (int i = 0; i < 64; ++i) { uint8_t e = (a.b[2*i] == b.b[2*i] && a.b[2*i+1] == b.b[2*i+1]); q.b[2*i] = q.b[2*i+1] = e; } return q;
}
static HVX_VectorPred Q6_Q_not_Q(HVX_VectorPred q) { for (int i = 0; i < 128; ++i) q.b[i] = !q.b[i]; return q; }
static HVX_VectorPred Q6_Q_and_QQ(HVX_VectorPred a, HVX_VectorPred b) { for (int i = 0; i < 128; ++i) a.b[i] = a.b[i] && b.b[i]; return a; }
static HVX_Vector Q6_V_vand_QV(HVX_VectorPred q, HVX_Vector v) { for (int i = 0; i < 128; ++i) if (!q.b[i]) v.b[i] = 0; return v; }
static HVX_VectorPred Q6_Q_vsetq2_R(uint32_t n) { HVX_VectorPred q; uint32_t m = n & 127u; if (m == 0) m = 128; for (uint32_t i = 0; i < 128; ++i) q.b[i] = i < m; return q; }
static HVX_Vector Q6_V_vror_VR(HVX_Vector v, uint32_t n) { HVX_Vector r; for (int i = 0; i < 128; ++i) r.b[i] = v.b[(i + n) & 127]; return r; }
static uint32_t Q6_R_vextract_VR(HVX_Vector v, uint32_t off) { uint32_t x; memcpy(&x, &v.b[off & ~3u], 4); return x; }

#include "scan.inc"

// ---- reference ----
#define NINF 0xFC00u
static void ref_blocks(const uint16_t * m, size_t ld, uint32_t r0, uint32_t nr, uint32_t nek1, uint32_t Bc, uint32_t nb, uint8_t * any) {
    memset(any, 0, nb);
    for (uint32_t r = r0; r < r0 + nr; ++r)
        for (uint32_t c = 0; c < nek1; ++c)
            if (m[(size_t) r * ld + c] != NINF) any[c / Bc] = 1;
}

static uint32_t rng = 12345u;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }

// rows x ld fp16 mask: per row, n_live cells in groups of 4 (k-pool blocks), clustered or spread
static uint16_t * make_mask(uint32_t rows, uint32_t ld, uint32_t nek1, uint32_t n_live, int clustered) {
    uint16_t * m = (uint16_t *) malloc((size_t) rows * ld * 2);
    for (size_t i = 0; i < (size_t) rows * ld; ++i) m[i] = NINF;
    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t groups = (n_live + 3) / 4, ng = nek1 / 4;
        for (uint32_t g = 0; g < groups; ++g) {
            uint32_t gi = clustered ? ((rnd() % 64 < 40) ? (ng - 1 - rnd() % 256) : (rnd() % 600) * 4 % ng + (rnd() % 4)) : rnd() % ng;
            if (gi >= ng) gi = ng - 1;
            for (uint32_t c = 0; c < 4; ++c) {
                uint16_t val = (rnd() & 1) ? 0x0000 : (uint16_t) (0x3000 + rnd() % 0x800);
                m[(size_t) r * ld + gi * 4 + c] = val;
            }
        }
    }
    return m;
}

static int fails;

static void run_case(const char * name, uint32_t nek1, uint32_t rows, uint32_t q_start, uint32_t n_rows_q, uint32_t Bc,
                     size_t scratch_bytes, uint32_t n_hvx, int clustered, int print) {
    const uint32_t ld = nek1 + 32;  // a padded mask row, as the graph's
    uint16_t * m = make_mask(rows, ld, nek1, 2051, clustered);
    struct htp_tensor t = { (uint64_t) (uintptr_t) m, { 2, (uint64_t) ld * 2, (uint64_t) ld * 2 * rows, (uint64_t) ld * 2 * rows }, { ld, rows, 1, 1 } };
    const uint32_t nb = (nek1 + Bc - 1) / Bc;
    uint8_t * scratch = (uint8_t *) malloc(hex_round_up(scratch_bytes, 128) + 128);
    static uint16_t active[FA_MAX_KV_BLOCKS];
    static uint8_t  any[FA_MAX_KV_BLOCKS], ref[FA_MAX_KV_BLOCKS];
    dma_queue dq;
    dma_bytes = 0; wq_runs = 0;
#ifdef OLD
    uint32_t na = fa_scan_active_blocks(&dq, n_hvx > 1 ? (work_queue_t) 1 : NULL, n_hvx, &t, q_start, n_rows_q, 1, 1, 0, 0, nek1, Bc, nb,
                                        scratch, scratch_bytes, active, NULL, NULL);
#else
    uint32_t na = fa_scan_active_blocks(&dq, n_hvx > 1 ? (work_queue_t) 1 : NULL, n_hvx, &t, q_start, n_rows_q, 1, 1, 0, 0, nek1, Bc, nb,
                                        scratch, scratch_bytes, any, active, NULL, NULL);
#endif
    ref_blocks(m, ld, q_start, n_rows_q, nek1, Bc, nb, ref);
    uint32_t nr = 0; int bad = 0;
    for (uint32_t b = 0; b < nb; ++b) if (ref[b]) { if (nr >= na || active[nr] != b) bad = 1; ++nr; }
    if (nr == 0) nr = 1;
    if (na != nr) bad = 1;
    if (print) printf("%-28s n_kv %6u  blocks %5u  active %5u (live %5u)  mask DMA %7zu B  %s\n", name, nek1, nb, na, nr, dma_bytes,
                      bad ? "MISMATCH" : "ok");
#ifndef OLD
    if (bad) ++fails;
#endif
    free(m); free(scratch);
}

#ifndef OLD
// HMX tile-mask path (unchanged by the fix): G=8, Bc=256, rows fit
static void run_tile_case(uint32_t nek1, uint32_t n_rows_q, uint32_t Bc, uint32_t G, size_t scratch_bytes, uint32_t n_hvx) {
    const uint32_t ld = nek1;
    uint16_t * m = make_mask(n_rows_q, ld, nek1, 600, 0);
    struct htp_tensor t = { (uint64_t) (uintptr_t) m, { 2, (uint64_t) ld * 2, 0, 0 }, { ld, n_rows_q, 1, 1 } };
    const uint32_t nb = (nek1 + Bc - 1) / Bc, n_rt = (n_rows_q * G + 31) / 32;
    uint8_t * scratch = (uint8_t *) malloc(hex_round_up(scratch_bytes, 128) + 128);
    static uint32_t tm[512][FA_MAX_ROW_TILES], rt[512][FA_MAX_ROW_TILES];
    static uint16_t active[FA_MAX_KV_BLOCKS]; static uint8_t any[FA_MAX_KV_BLOCKS];
    bool bin;
    dma_queue dq;
    uint32_t na = fa_scan_active_blocks(&dq, (work_queue_t) 1, n_hvx, &t, 0, n_rows_q, G, n_rt, 0, 0, nek1, Bc, nb, scratch, scratch_bytes,
                                        any, active, tm, &bin);
    memset(rt, 0, sizeof rt);
    for (uint32_t r = 0; r < n_rows_q; ++r)
        for (uint32_t c = 0; c < nek1; ++c)
            if (m[(size_t) r * ld + c] != NINF) {
                uint32_t b = c / Bc, ct = (c % Bc) / 32;
                for (uint32_t x = (r * G) / 32; x <= MIN(n_rt - 1, ((r + 1) * G - 1) / 32); ++x) rt[b][x] |= 1u << ct;
            }
    int bad = 0; uint32_t nr = 0;
    for (uint32_t b = 0; b < nb; ++b) {
        uint32_t a = 0;
        for (uint32_t x = 0; x < n_rt; ++x) { if (tm[b][x] != rt[b][x]) bad = 1; a |= rt[b][x]; }
        if (a) { if (nr >= na || active[nr] != b) bad = 1; ++nr; }
    }
    if (na != (nr ? nr : 1)) bad = 1;
    printf("tile-mask n_kv %6u rows %3u Bc %4u  blocks %4u active %4u  %s\n", nek1, n_rows_q, Bc, nb, na, bad ? "MISMATCH" : "ok");
    if (bad) ++fails;
    free(m); free(scratch);
}
#endif

int main(void) {
    const uint32_t depths[] = { 8192, 16384, 30720, 32768, 32832, 40960, 49152, 56320, 65536, 81920, 92160, 92161 };
    const size_t hvx_scratch = 2 * 64 * 512;  // size_k_block * 2: 64 rows of DK 256 fp16, double-buffered
    for (unsigned i = 0; i < sizeof depths / sizeof depths[0]; ++i) {
        char nm[64];
        snprintf(nm, sizeof nm, "decode shared spread");
        run_case(nm, depths[i], 1, 0, 1, 64, hvx_scratch, 8, 0, 1);
        run_case("decode shared clustered", depths[i], 1, 0, 1, 64, hvx_scratch, 8, 1, 1);
        run_case("decode per-thread", depths[i], 1, 0, 1, 64, hvx_scratch, 1, 0, 0);
    }
    // prompt strips (W8A8 HMX: tile masks off), rows not fitting, odd scratch sizes
    run_case("prompt 32 rows Bc 2048", 56320, 40, 5, 32, 2048, 256 * 1024, 8, 0, 1);
    run_case("prompt 32 rows Bc 2048", 92160, 40, 3, 32, 2048, 256 * 1024, 8, 1, 1);
    run_case("prompt 32 rows tiny scr", 92160, 40, 0, 32, 2048, 4096 * 2, 8, 0, 1);
    run_case("prompt 7 rows Bc 64", 30000, 9, 2, 7, 64, 65536, 8, 0, 1);
    run_case("scratch = 1 block", 92160, 2, 0, 1, 2048, 4096, 8, 0, 1);
#ifndef OLD
    run_tile_case(8192, 32, 256, 8, 256 * 1024, 8);
    run_tile_case(30720, 64, 512, 8, 512 * 1024, 8);
    run_tile_case(4000, 16, 64, 4, 64 * 1024, 1);
    printf("%s (%d mismatches)\n", fails ? "FAILED" : "all ok", fails);
#endif
    return fails != 0;
}
