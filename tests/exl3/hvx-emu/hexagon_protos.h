// The few HVX intrinsics exl3-fast.h uses, for any CPU (clang/gcc vectors)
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
