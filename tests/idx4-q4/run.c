// The q4_0 row quantizers of htp/hvx-quant.h (hvx_quantize_row_q4_0_f32 / _f16, SET_ROWS into a q4_0 cache) on the
// CPU, against ggml's quantize_row_q4_0_ref, byte for byte. The functions' text is cut out of hvx-quant.h by build.sh;
// the intrinsics they use are emulated here, and the helpers they call from hvx-base.h etc. are stood in for by their
// IEEE meaning (on the NPU, hvx_vec_inverse_f32 is Newton-refined and the multiply goes through qf32: an ulp off, at
// most, which can move a value sitting exactly on a level's edge).
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint32_t HVX_Vector __attribute__((vector_size(128)));
typedef uint32_t HVX_UVector __attribute__((vector_size(128), aligned(4)));
typedef struct { HVX_Vector v[2]; } HVX_VectorPair;
typedef HVX_Vector HVX_VectorPred;
typedef float    EmuF __attribute__((vector_size(128)));
typedef int32_t  EmuI __attribute__((vector_size(128)));
typedef int16_t  EmuH __attribute__((vector_size(128)));
typedef uint8_t  EmuB __attribute__((vector_size(128)));
typedef _Float16 emu_f16;
#define __fp16 emu_f16
#define restrict __restrict

#define QK4_0 32
typedef struct { uint16_t d; uint8_t qs[QK4_0 / 2]; } block_q4_0;

#define EMU static inline HVX_Vector
// intrinsics
EMU Q6_V_vsplat_R(int32_t r) { return (HVX_Vector) {0} + (uint32_t) r; }
EMU Q6_V_vzero(void) { return (HVX_Vector) {0}; }
EMU Q6_V_vxor_VV(HVX_Vector a, HVX_Vector b) { return a ^ b; }
EMU Q6_V_vand_VV(HVX_Vector a, HVX_Vector b) { return a & b; }
EMU Q6_V_vor_VV(HVX_Vector a, HVX_Vector b) { return a | b; }
EMU Q6_V_vmux_QVV(HVX_VectorPred q, HVX_Vector a, HVX_Vector b) { return (a & q) | (b & ~q); }
EMU Q6_Q_vcmp_gt_VsfVsf(HVX_Vector a, HVX_Vector b) { return (HVX_Vector) ((EmuF) a > (EmuF) b); }
EMU Q6_Q_vcmp_eq_VwVw(HVX_Vector a, HVX_Vector b) { return (HVX_Vector) (a == b); }
EMU Q6_Vsf_vmin_VsfVsf(HVX_Vector a, HVX_Vector b) { HVX_Vector m = (HVX_Vector) ((EmuF) a < (EmuF) b); return (a & m) | (b & ~m); }
EMU Q6_Vsf_vmax_VsfVsf(HVX_Vector a, HVX_Vector b) { HVX_Vector m = (HVX_Vector) ((EmuF) a > (EmuF) b); return (a & m) | (b & ~m); }
EMU Q6_Vw_equals_Vsf(HVX_Vector a) { return (HVX_Vector) __builtin_convertvector((EmuF) a, EmuI); }
// rotate right by bytes: byte i of the result is byte i + r of the input
EMU Q6_V_vror_VR(HVX_Vector v, int r) {
    EmuB a = (EmuB) v, b;
    for (int i = 0; i < 128; i++) b[i] = a[(i + r) & 127];
    return (HVX_Vector) b;
}
EMU Q6_Vh_vasl_VhR(HVX_Vector v, int r) { return (HVX_Vector) ((EmuH) v << (int16_t) r); }
// saturating packs: the second operand fills the low half, the first the high half
EMU Q6_Vh_vpack_VwVw_sat(HVX_Vector u, HVX_Vector v) {
    EmuI a = (EmuI) u, b = (EmuI) v; EmuH h;
    for (int i = 0; i < 32; i++) {
        h[i]      = (int16_t) (b[i] < -32768 ? -32768 : b[i] > 32767 ? 32767 : b[i]);
        h[i + 32] = (int16_t) (a[i] < -32768 ? -32768 : a[i] > 32767 ? 32767 : a[i]);
    }
    return (HVX_Vector) h;
}
EMU Q6_Vub_vpack_VhVh_sat(HVX_Vector u, HVX_Vector v) {
    EmuH a = (EmuH) u, b = (EmuH) v; EmuB o;
    for (int i = 0; i < 64; i++) {
        o[i]      = (uint8_t) (b[i] < 0 ? 0 : b[i] > 255 ? 255 : b[i]);
        o[i + 64] = (uint8_t) (a[i] < 0 ? 0 : a[i] > 255 ? 255 : a[i]);
    }
    return (HVX_Vector) o;
}
static inline HVX_Vector Q6_V_lo_W(HVX_VectorPair p) { return p.v[0]; }
static inline HVX_Vector Q6_V_hi_W(HVX_VectorPair p) { return p.v[1]; }

// helpers, by their meaning
EMU hvx_vec_splat_f32(float f) { EmuF v; for (int i = 0; i < 32; i++) v[i] = f; return (HVX_Vector) v; }
EMU hvx_vec_reduce_max_f32(HVX_Vector in) {
    EmuF a = (EmuF) in; float m = a[0];
    for (int i = 1; i < 32; i++) m = a[i] > m ? a[i] : m;
    return hvx_vec_splat_f32(m);
}
EMU hvx_vec_mul_f32_f32(HVX_Vector a, HVX_Vector b) { return (HVX_Vector) ((EmuF) a * (EmuF) b); }
EMU hvx_vec_add_f32_f32(HVX_Vector a, HVX_Vector b) { return (HVX_Vector) ((EmuF) a + (EmuF) b); }
EMU hvx_vec_inverse_f32(HVX_Vector a) { return (HVX_Vector) (1.0f / (EmuF) a); }
EMU hvx_vec_floor_f32(HVX_Vector a) { EmuF v = (EmuF) a; for (int i = 0; i < 32; i++) v[i] = floorf(v[i]); return (HVX_Vector) v; }
// f16 lanes 0..31 from v0, 32..63 from v1
EMU hvx_vec_f32_to_f16(HVX_Vector v0, HVX_Vector v1) {
    EmuF a = (EmuF) v0, b = (EmuF) v1; emu_f16 h[64];
    for (int i = 0; i < 32; i++) { h[i] = (emu_f16) a[i]; h[i + 32] = (emu_f16) b[i]; }
    HVX_Vector o; memcpy(&o, h, 128); return o;
}
static inline HVX_VectorPair hvx_vec_f16_to_f32(HVX_Vector v) {
    emu_f16 h[64]; memcpy(h, &v, 128);
    EmuF lo, hi;
    for (int i = 0; i < 32; i++) { lo[i] = (float) h[i]; hi[i] = (float) h[i + 32]; }
    return (HVX_VectorPair) { { (HVX_Vector) lo, (HVX_Vector) hi } };
}
static inline void hvx_vec_store_u(void * p, uint32_t n, HVX_Vector v) { memcpy(p, &v, n); }

#include "q4_0.inc"

// ggml-quants.c, quantize_row_q4_0_ref
static void ref_q4_0(const float * x, block_q4_0 * y, int k) {
    const int qk = QK4_0, nb = k / qk;
    for (int i = 0; i < nb; i++) {
        float amax = 0.0f, max = 0.0f;
        for (int j = 0; j < qk; j++) {
            const float v = x[i*qk + j];
            if (amax < fabsf(v)) { amax = fabsf(v); max = v; }
        }
        const float d = max / -8, id = d ? 1.0f/d : 0.0f;
        emu_f16 dh = (emu_f16) d; memcpy(&y[i].d, &dh, 2);
        for (int j = 0; j < qk/2; ++j) {
            const float x0 = x[i*qk + 0    + j]*id;
            const float x1 = x[i*qk + qk/2 + j]*id;
            const uint8_t xi0 = (uint8_t) ((int8_t) (x0 + 8.5f) < 15 ? (int8_t) (x0 + 8.5f) : 15);
            const uint8_t xi1 = (uint8_t) ((int8_t) (x1 + 8.5f) < 15 ? (int8_t) (x1 + 8.5f) : 15);
            y[i].qs[j]  = xi0;
            y[i].qs[j] |= xi1 << 4;
        }
    }
}

static float frand(void) { return (float) rand() / RAND_MAX * 2.0f - 1.0f; }

int main(void) {
    srand(1);
    int fails = 0, runs = 0;
    // n: 1 block (tail only), 3 (tail), 4 (one x4 step), 7 (x4 + tail), 8 (the indexer's packed row at 256)
    const int ns[] = { 32, 96, 128, 224, 256 };
    for (int f16 = 0; f16 <= 1; f16++) {
        for (unsigned t = 0; t < sizeof(ns) / sizeof(ns[0]); t++) {
            for (int rep = 0; rep < 200; rep++) {
                const int n = ns[t], nb = n / QK4_0;
                // + 64 values: the f16 tail loads a whole vector, as on the NPU (the row sits in VTCM)
                float x[256 + 64];
                emu_f16 xh[256 + 64];
                for (int i = 0; i < n + 64; i++) {
                    float s = rep % 4 == 0 ? 1e-3f : rep % 4 == 1 ? 30.0f : 1.0f;
                    x[i] = frand() * s;
                }
                if (rep == 7) memset(x, 0, sizeof(float) * 32);       // an all-zero block
                if (rep == 9) for (int i = 0; i < n; i++) x[i] = -fabsf(x[i]); // all negative
                for (int i = 0; i < n + 64; i++) { xh[i] = (emu_f16) x[i]; if (f16) x[i] = (float) xh[i]; }

                block_q4_0 a[8], b[8];
                memset(a, 0xAA, sizeof(a)); memset(b, 0xAA, sizeof(b));
                if (f16) hvx_quantize_row_q4_0_f16(a, xh, n); else hvx_quantize_row_q4_0_f32(a, x, n);
                ref_q4_0(x, b, n);
                runs++;
                if (memcmp(a, b, sizeof(block_q4_0) * nb) != 0 || memcmp(a + nb, b + nb, sizeof(block_q4_0) * (8 - nb)) != 0) {
                    if (fails++ < 5) {
                        printf("FAIL %s n=%d rep=%d\n", f16 ? "f16" : "f32", n, rep);
                        for (int i = 0; i < nb; i++) {
                            printf(" blk %d d %04x/%04x qs", i, a[i].d, b[i].d);
                            for (int j = 0; j < 16; j++) printf(" %02x/%02x", a[i].qs[j], b[i].qs[j]);
                            printf("\n");
                        }
                    }
                }
            }
        }
    }
    printf("%s: %d of %d rows match quantize_row_q4_0_ref byte for byte\n", fails ? "FAILED" : "OK", runs - fails, runs);
    return fails != 0;
}
