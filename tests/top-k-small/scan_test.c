// Host test of the NPU's top-k scan (top_k_scan in htp/argsort-ops.c, cut out at build time into scan.inc), on the path
// patch 0016 gives a one-row TOP_K of n <= 256, k <= 16 (qwen4exp's next-layer expert prediction: 16 of 256 router logits).
// The ids must be those of a stable sort, best first: for distinct values the order of the argsort it replaces, ties to
// the lower index, -inf after every finite value and NaN last. The row sits in a VTCM-like buffer of whole vectors whose
// tail past n is poisoned (a DMA of n floats leaves the rest as it was), and the output past k must stay untouched.
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define VLEN 128
#define MIN(a, b) ((a) < (b) ? (a) : (b))

// ---- HVX stand-ins (128-byte vectors, byte predicates) ----
typedef struct { uint8_t b[128]; } __attribute__((aligned(128))) HVX_Vector;
typedef struct { uint8_t b[128]; } HVX_VectorPred;
static HVX_Vector Q6_V_vsplat_R(int32_t x) { HVX_Vector v; for (int i = 0; i < 32; ++i) memcpy(&v.b[4*i], &x, 4); return v; }
static HVX_Vector hvx_vec_splat_f32(float f) { int32_t x; memcpy(&x, &f, 4); return Q6_V_vsplat_R(x); }
static HVX_Vector Q6_V_vzero(void) { HVX_Vector v; memset(&v, 0, sizeof v); return v; }
static HVX_Vector Q6_V_vor_VV(HVX_Vector a, HVX_Vector b) { for (int i = 0; i < 128; ++i) a.b[i] |= b.b[i]; return a; }
static HVX_Vector Q6_V_vand_QV(HVX_VectorPred q, HVX_Vector v) { for (int i = 0; i < 128; ++i) if (!q.b[i]) v.b[i] = 0; return v; }
static HVX_Vector Q6_V_vmux_QVV(HVX_VectorPred q, HVX_Vector a, HVX_Vector b) { for (int i = 0; i < 128; ++i) if (!q.b[i]) a.b[i] = b.b[i]; return a; }
static HVX_VectorPred Q6_Q_vsetq2_R(uint32_t n) { HVX_VectorPred q; uint32_t m = n & 127u; if (m == 0) m = 128; for (uint32_t i = 0; i < 128; ++i) q.b[i] = i < m; return q; }
static HVX_VectorPred Q6_Q_vcmp_gt_VsfVsf(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPred q;
    for (int i = 0; i < 32; ++i) { float x, y; memcpy(&x, &a.b[4*i], 4); memcpy(&y, &b.b[4*i], 4); memset(&q.b[4*i], x > y, 4); }
    return q;
}
static HVX_Vector Q6_V_vror_VR(HVX_Vector v, uint32_t n) { HVX_Vector r; for (int i = 0; i < 128; ++i) r.b[i] = v.b[(i + n) & 127]; return r; }
static int32_t Q6_R_vextract_VR(HVX_Vector v, uint32_t off) { int32_t x; memcpy(&x, &v.b[off & ~3u], 4); return x; }

enum { HTP_TYPE_F32 = 0, HTP_TYPE_F16 = 1 };
struct htp_tensor { uint32_t type; };

#include "scan.inc"

// ---- reference: stable, best first, -inf after the finite values, NaN last ----
static const float * ref_row;
static int cls(float x) { return isnan(x) ? 2 : (x == -INFINITY ? 1 : 0); }
static int ref_cmp(const void * pa, const void * pb) {
    const int32_t a = *(const int32_t *) pa, b = *(const int32_t *) pb;
    const float x = ref_row[a], y = ref_row[b];
    if (cls(x) != cls(y)) return cls(x) - cls(y);
    if (cls(x) == 0 && x != y) return x > y ? -1 : 1;
    return a - b;  // qsort is not stable: the index decides ties
}

static uint32_t rng = 12345u;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }
static float frnd(void) { return ((float) rnd() / (float) (1u << 24)) * 8.0f - 4.0f; }

enum { P_DISTINCT, P_LOGITS, P_TIES, P_FEW, P_INF, P_NAN, P_ZEROS, P_ASC, P_DESC, P_ALLNINF, P_N };
static const char * pname[P_N] = { "distinct", "logits", "ties", "few values", "infinities", "NaN", "signed zeros",
                                   "ascending", "descending", "all -inf/NaN" };

static void fill(float * v, uint32_t n, int p) {
    for (uint32_t i = 0; i < n; ++i) {
        switch (p) {
            case P_DISTINCT: v[i] = (float) i * 0.25f - 20.0f; break;
            case P_LOGITS:   v[i] = frnd() * frnd(); break;
            case P_TIES:     v[i] = (float) (rnd() % 8); break;
            case P_FEW:      v[i] = (rnd() % 4 == 0) ? 1.5f : -2.0f; break;
            case P_INF:      v[i] = (rnd() % 5 == 0) ? (rnd() & 1 ? INFINITY : -INFINITY) : frnd(); break;
            case P_NAN:      v[i] = (rnd() % 4 == 0) ? NAN : ((rnd() % 6 == 0) ? -INFINITY : frnd()); break;
            case P_ZEROS:    v[i] = (rnd() % 3 == 0) ? 0.0f : ((rnd() % 2) ? -0.0f : frnd()); break;
            case P_ASC:      v[i] = (float) i; break;
            case P_DESC:     v[i] = (float) (n - i); break;
            case P_ALLNINF:  v[i] = (rnd() % 3 == 0) ? NAN : -INFINITY; break;
        }
    }
    if (p == P_DISTINCT) {  // shuffled
        for (uint32_t i = n; i > 1; --i) { uint32_t j = rnd() % i; float t = v[i - 1]; v[i - 1] = v[j]; v[j] = t; }
    }
}

int main(void) {
    static HVX_Vector vbuf[256 / 32];
    static HVX_Vector ibuf[2];
    float * vals = (float *) vbuf;
    int32_t * idx = (int32_t *) ibuf;
    int32_t ref[256];
    long cases = 0, fails = 0, fails_p[P_N] = { 0 };
    const float poison[4] = { INFINITY, 1e30f, NAN, 3.0e38f };

    for (int p = 0; p < P_N; ++p) {
        for (uint32_t n = 1; n <= 256; ++n) {
            for (uint32_t k = 1; k <= 16 && k <= n; ++k) {
                for (int rep = 0; rep < (p == P_LOGITS || p == P_DISTINCT ? 3 : 1); ++rep) {
                    fill(vals, n, p);
                    for (uint32_t i = n; i < 256; ++i) vals[i] = poison[i & 3];
                    for (uint32_t i = 0; i < 32; ++i) idx[i] = -7;

                    top_k_scan(vals, n, k, NULL, idx);

                    for (uint32_t i = 0; i < n; ++i) ref[i] = (int32_t) i;
                    ref_row = vals;
                    qsort(ref, n, sizeof(int32_t), ref_cmp);
                    bool bad = false;
                    for (uint32_t j = 0; j < k; ++j) bad |= idx[j] != ref[j];
                    for (uint32_t j = k; j < 32; ++j) bad |= idx[j] != -7;
                    ++cases;
                    if (bad) {
                        if (fails_p[p] == 0) {
                            printf("MISMATCH %s n %u k %u:", pname[p], n, k);
                            for (uint32_t j = 0; j < k; ++j) printf(" %d/%d", idx[j], ref[j]);
                            printf("\n");
                        }
                        ++fails; ++fails_p[p];
                    }
                }
            }
        }
    }
    // the path's gate: one F32 or F16 row (0018) of at most 256, k at most 16 and below n
    struct htp_tensor f32 = { HTP_TYPE_F32 }, f16 = { HTP_TYPE_F16 };
    const bool gate_ok = top_k_small_ok(&f32, 1, 256, 16) && top_k_small_ok(&f32, 1, 17, 16) && !top_k_small_ok(&f32, 2, 256, 16) &&
        !top_k_small_ok(&f32, 1, 257, 16) && !top_k_small_ok(&f32, 1, 256, 17) && !top_k_small_ok(&f32, 1, 16, 16) &&
        top_k_small_ok(&f16, 1, 256, 16) && !top_k_small_ok(&f16, 2, 256, 16);
    for (int p = 0; p < P_N; ++p) printf("  %-14s %s\n", pname[p], fails_p[p] ? "FAIL" : "ok");
    printf("top_k_scan, one row of n <= 256, k <= 16: %ld cases, %ld mismatches; gate %s\n", cases, fails, gate_ok ? "ok" : "WRONG");
    return fails == 0 && gate_ok ? 0 : 1;
}
