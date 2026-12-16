// The HVX intrinsics the EXL3 kernels and ops use, for any CPU (clang/gcc vectors)
#pragma once
#include "hexagon_types.h"
#define EMU static inline __attribute__((always_inline)) HVX_Vector
EMU Q6_V_vsplat_R(int32_t r) { return (HVX_Vector) {0} + (uint32_t) r; }
EMU Q6_V_vzero(void) { return (HVX_Vector) {0}; }
EMU Q6_Vuw_vlsr_VuwR(HVX_Vector a, int32_t r) { return a >> (uint32_t) (r & 31); }
EMU Q6_Vuw_vrotr_VuwVuw(HVX_Vector a, HVX_Vector b) { return (a >> (b & 31)) | (a << ((32 - (b & 31)) & 31)); }
EMU Q6_Vh_vshuffe_VhVh(HVX_Vector u, HVX_Vector v) { return (v & 0xffffu) | (u << 16); }
EMU Q6_Vw_vmpyie_VwVuh(HVX_Vector u, HVX_Vector v) { return u * (v & 0xffffu); }
EMU Q6_Vw_vrmpyacc_VwVubRb(HVX_Vector x, HVX_Vector u, int32_t r) {
    for (int b = 0; b < 4; b++) x += ((u >> (8 * b)) & 255u) * (uint32_t) (int32_t) (int8_t) ((uint32_t) r >> (8 * b));
    return x;
}
// the ones exl3-expert.h adds
typedef float EmuF __attribute__((vector_size(128)));
typedef int32_t EmuI __attribute__((vector_size(128)));
typedef uint16_t EmuH __attribute__((vector_size(128)));
typedef uint8_t EmuB __attribute__((vector_size(128)));
EMU Q6_Vsf_vadd_VsfVsf(HVX_Vector a, HVX_Vector b) { return (HVX_Vector) ((EmuF) a + (EmuF) b); }
EMU Q6_Vsf_vsub_VsfVsf(HVX_Vector a, HVX_Vector b) { return (HVX_Vector) ((EmuF) a - (EmuF) b); }
EMU Q6_Vsf_vmpy_VsfVsf(HVX_Vector a, HVX_Vector b) { return (HVX_Vector) ((EmuF) a * (EmuF) b); }
EMU Q6_Vsf_equals_Vw(HVX_Vector a) { return (HVX_Vector) __builtin_convertvector((EmuI) a, EmuF); }
EMU Q6_Vw_equals_Vsf(HVX_Vector a) { return (HVX_Vector) __builtin_convertvector((EmuF) a, EmuI); }
EMU Q6_V_vxor_VV(HVX_Vector a, HVX_Vector b) { return a ^ b; }
EMU Q6_V_vand_VV(HVX_Vector a, HVX_Vector b) { return a & b; }
EMU Q6_V_vor_VV(HVX_Vector a, HVX_Vector b) { return a | b; }
EMU Q6_Vw_vadd_VwVw(HVX_Vector a, HVX_Vector b) { return a + b; }
EMU Q6_Vw_vsub_VwVw(HVX_Vector a, HVX_Vector b) { return a - b; }
EMU Q6_Vw_vasl_VwR(HVX_Vector a, int r) { return a << (uint32_t) r; }
EMU Q6_Vw_vasr_VwR(HVX_Vector a, int r) { return (HVX_Vector) ((EmuI) a >> r); }
EMU Q6_Vw_vmax_VwVw(HVX_Vector a, HVX_Vector b) { HVX_Vector m = (HVX_Vector) ((EmuI) a > (EmuI) b); return (a & m) | (b & ~m); }
EMU Q6_Q_vcmp_eq_VwVw(HVX_Vector a, HVX_Vector b) { return (HVX_Vector) (a == b); }
EMU Q6_V_vand_QR(HVX_VectorPred q, uint32_t r) { return q & r; }
EMU Q6_V_vdelta_VV(HVX_Vector u, HVX_Vector c) {
    EmuB a = (EmuB) u, k = (EmuB) c, b;
    for (int o = 64; o; o >>= 1) { for (int i = 0; i < 128; i++) b[i] = (k[i] & o) ? a[i ^ o] : a[i]; a = b; }
    return (HVX_Vector) a;
}
EMU Q6_Vuw_vrmpy_VubRub(HVX_Vector u, uint32_t r) {
    HVX_Vector x = {0};
    for (int b = 0; b < 4; b++) x += ((u >> (8 * b)) & 255u) * ((r >> (8 * b)) & 255u);
    return x;
}
EMU Q6_Vh_vsub_VhVh(HVX_Vector a, HVX_Vector b) { return (HVX_Vector) ((EmuH) a - (EmuH) b); }
EMU Q6_Vhf_equals_Vh(HVX_Vector a) { EmuH r; for (int i = 0; i < 64; i++) { emu_f16 f = (emu_f16) (int16_t) ((EmuH) a)[i]; uint16_t h; __builtin_memcpy(&h, &f, 2); r[i] = h; } return (HVX_Vector) r; }
EMU Q6_V_lo_W(HVX_VectorPair p) { return p.v[0]; }
EMU Q6_V_hi_W(HVX_VectorPair p) { return p.v[1]; }
static inline HVX_VectorPair Q6_W_vshuff_VVR(HVX_Vector hi, HVX_Vector lo, int r) {  // r = -4 only: words of lo and hi in turn
    HVX_VectorPair p; (void) r;
    for (int i = 0; i < 32; i++) { p.v[i >> 4][(2 * i) & 31] = lo[i]; p.v[i >> 4][(2 * i + 1) & 31] = hi[i]; }
    return p;
}
