#include <stdio.h>
#include <math.h>
#include "emu_expert.c"
// down's x' as the emulated run leaves it: nearest tie per token, and the output's change when that one value goes the other way
int main(int c, char ** v) { FILE * f = fopen(v[1], "rb"); uint32_t top[4], h[8]; (void) c; if (fread(top, 4, 4, f) != 4) return 1;
 for (uint32_t i = 0; i < top[2]; i++) { if (fread(h, 4, 8, f) != 8) return 1; uint8_t * w = memalign(128, h[5]); float * s = memalign(128, h[6]), * x = memalign(128, 262144), * y = memalign(128, 8192); if (!fread(w, 1, h[5], f) || !fread(s, 1, h[6], f) || !fread(x, 1, 262144, f)) return 1; fseek(f, 3 * 262144, SEEK_CUR);
  for (int t = 0; t < 32; t++) { emu_expert(h[0], h[1], w, s, x + t * 2048, 1, y); const float * d = (const float *) S.xh; float mx = 0; double n = 0, best = 1; for (int j = 0; j < 512; j++) { mx = fmaxf(mx, fabsf(d[j])); n += (double) d[j] * d[j]; } for (int j = 0; j < 512; j++) { double z = fabs((double) d[j] * 127 / mx); best = fmin(best, fabs(z - floor(z) - 0.5)); }
   if (best < 2e-5) printf("%u%s bits token %d: %.1e from a tie; one step = %.1e of the output\n", h[0], h[1] ? ".5" : "", t, best, mx / 127 / sqrt(n)); } free(w); free(s); free(x); free(y); } }
