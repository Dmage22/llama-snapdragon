#include <math.h>
#include "hexagon_protos.h"
EMU exl3_silu(HVX_Vector v) { EmuF f = (EmuF) v; for (int i = 0; i < 32; i++) f[i] = f[i] / (1.0f + expf(-f[i])); return (HVX_Vector) f; }
EMU exl3_f32_to_f16_shuff(HVX_Vector a, HVX_Vector b) { __fp16 h[64]; for (int i = 0; i < 32; i++) { h[2*i] = (__fp16) ((EmuF) a)[i]; h[2*i+1] = (__fp16) ((EmuF) b)[i]; } HVX_Vector r; __builtin_memcpy(&r, h, 128); return r; }
static inline HVX_VectorPair exl3_f16_to_f32_shuff(HVX_Vector a) { __fp16 h[64]; EmuF x, y; __builtin_memcpy(h, &a, 128); for (int i = 0; i < 32; i++) { x[i] = h[2*i]; y[i] = h[2*i+1]; } HVX_VectorPair p = {{(HVX_Vector) x, (HVX_Vector) y}}; return p; }
struct exl3_src { const uint8_t * p; size_t bytes; };
static inline const uint8_t * exl3_next_block(struct exl3_src * s) { const uint8_t * p = s->p; s->p += s->bytes; return p; }
