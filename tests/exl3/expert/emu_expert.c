// exl3-expert.h on the CPU, HVX intrinsics emulated; HMX's multiply in plain float
#include <malloc.h>
#include <stdlib.h>
#include "emu_hooks.h"
#include "exl3-expert.h"
static struct exl3_scratch S;
static struct exl3_src SRC;
static const uint8_t * W3[3];
// prepared memory -> one token
static void setup(struct exl3_expert * e, int bits, int hb, const uint8_t * w, const float * scales) {
    exl3_kernels_for(bits, hb, &e->kern); e->words32 = exl3_words32(bits, hb); e->hidden = 2048; e->ff = 512;
    const size_t one = (size_t) 128 * 32 * exl3_tile_bytes(bits, hb);
    for (int i = 0; i < 3; i++) W3[i] = w + i * one;
    SRC.p = w; SRC.bytes = one / 16; e->src = &SRC;
    e->in[0] = (const HVX_Vector *) scales; e->out[0] = e->in[0] + 64; e->in[1] = e->out[0] + 16; e->out[1] = e->in[1] + 64; e->in[2] = e->out[1] + 16; e->out[2] = e->in[2] + 16;
    exl3_had_init(&S.had);
}
int emu_expert(int bits, int hb, const uint8_t * w, const float * scales, const float * x, int wide, float * y) {
    struct exl3_expert e; setup(&e, bits, hb, w, scales); S.wide = 0;
    exl3_expert_token(&e, &S, (const HVX_Vector *) x, wide, (HVX_Vector *) y); return S.wide;
}
void emu_multi(int bits, int hb, int rows, const uint8_t * w, const int32_t * xrep, int k, int tiles_k, int n_cg, int32_t * part) {
    struct exl3_kernels K; exl3_kernels_for(bits, hb, &K); int lg = rows == 2 ? 1 : rows == 4 ? 2 : 3; memset(part, 0, (size_t) n_cg * rows * 2048);
    for (int cg = 0; cg < n_cg; cg++) K.multi[lg]((const HVX_Vector *) (w + (size_t) cg * tiles_k * exl3_words32(bits, hb) * 128), xrep, k, tiles_k, (HVX_Vector *) part + cg * rows * 16);
}
static void mm(const HVX_Vector * W, const HVX_Vector * act, int k, int n, HVX_Vector * out) {  // tiles in, tiles out, * 0.125
    const __fp16 * a = (const __fp16 *) act, * b = (const __fp16 *) W; __fp16 * o = (__fp16 *) out;
    for (int ct = 0; ct < n / 32; ct++) for (int t = 0; t < 32; t++) for (int c = 0; c < 32; c++) {
        float s = 0; for (int i = 0; i < k; i++) s += (float) a[i / 32 * 1024 + t / 2 * 64 + 2 * (i % 32) + (t & 1)] * (float) b[(ct * (k / 32) + i / 32) * 1024 + (i % 32) / 2 * 64 + 2 * c + (i & 1)];
        o[ct * 1024 + t / 2 * 64 + 2 * c + (t & 1)] = (__fp16) (s * 0.125f);
    }
}
void emu_hmx(int bits, int hb, const uint8_t * w, const float * scales, const float * x, float * y) {  // 32 tokens
    struct exl3_expert e; setup(&e, bits, hb, w, scales); HVX_Vector * A = memalign(128, 64 * 2048), * O = memalign(128, 64 * 2048), * W = memalign(128, 2 << 20);
    static float sc[3][32] ; static HVX_Vector h[2][32][64], a[32][16];
    for (int m = 0; m < 3; m++) {
        const int k = m == 2 ? 512 : 2048, n = m == 2 ? 2048 : 512, tk = k / 16;
        for (int cg = 0; cg < n / 512; cg++) e.kern.hmx((const HVX_Vector *) (W3[m] + (size_t) cg * tk * e.words32 * 128), 0, tk, k / 32, W + (size_t) cg * 16 * (k / 32) * 16);
        for (int t = 0; t < 32; t += 2) { const HVX_Vector * p = m == 2 ? a[t] : (const HVX_Vector *) (x + t * 2048), * q = m == 2 ? a[t + 1] : p + 64; exl3_hmx_in(&S, p, q, e.in[m], k, t, A, &sc[m][t]); }
        mm(W, A, k, n, O);
        for (int t = 0; t < 32; t += 2) { HVX_Vector * d = h[m & 1][t], * d2 = h[m & 1][t + 1]; exl3_hmx_out(&S, O, t, e.out[m], n, &sc[m][t], d, d2); }
        if (m == 1) for (int t = 0; t < 32; t++) { HVX_Vector z[16]; for (int i = 0; i < 16; i++) z[i] = Q6_Vsf_vmpy_VsfVsf(exl3_silu(h[0][t][i]), h[1][t][i]); exl3_lanes_to_natural(z, a[t]); }
    }
    for (int t = 0; t < 32; t++) for (int cg = 0; cg < 4; cg++) exl3_lanes_to_natural(h[0][t] + cg * 16, (HVX_Vector *) (y + t * 2048) + cg * 16);
    free(A); free(O); free(W);
}
