// Makes the complete-expert vectors and checks exl3-expert.h (emulated) against ExLlamaV3's scalar functions.
//   mkexpert <out.bin> <expert dir>...
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <malloc.h>
#include <random>
#include <string>
#include <vector>
namespace at { struct Half { uint16_t x; struct B{}; static constexpr B from_bits(){return B();} constexpr Half():x(0){} constexpr Half(uint16_t v,B):x(v){} operator float() const { __fp16 f; memcpy(&f,&x,2); return f; } }; }
namespace c10 { using at::Half; }
#include "exllama_scalar.h"
#include "exl3-ref.h"
extern "C" { int emu_expert(int,int,const uint8_t*,const float*,const float*,int,float*); void emu_multi(int,int,int,const uint8_t*,const int32_t*,int,int,int,int32_t*); void emu_hmx(int,int,const uint8_t*,const float*,const float*,float*); }
template<class T> std::vector<T> rd(std::string p){FILE*f=fopen(p.c_str(),"rb");if(!f){perror(p.c_str());exit(1);}fseek(f,0,2);std::vector<T> v(ftell(f)/sizeof(T));rewind(f);if(fread(v.data(),sizeof(T),v.size(),f)!=v.size())exit(1);fclose(f);return v;}
struct Mat { std::vector<uint16_t> t; std::vector<at::Half> su, sv; MoeCpuMatrix m; };
static void run(const MoeCpuMatrix & M, const float * x, float * y, int m) {  // ExLlamaV3's steps, activations left in float
    std::vector<float> v((size_t) m * M.k);
    for (int r = 0; r < m; r++) for (int b = 0; b < M.k; b += 128) { float * d = &v[(size_t) r * M.k + b]; for (int i = 0; i < 128; i++) d[i] = x[(size_t) r * M.k + b + i] * half_to_float(M.suh[b + i]); hadamard_128_scalar(d); for (int i = 0; i < 128; i++) d[i] *= HAD_SCALE; }
    PreparedIn in{v.data()}; run_tiles_scalar(M, in, y, m, 0, M.n / 16);
    for (int r = 0; r < m; r++) for (int b = 0; b < M.n; b += 128) { float * d = y + (size_t) r * M.n + b; hadamard_128_scalar(d); for (int i = 0; i < 128; i++) d[i] *= HAD_SCALE * half_to_float(M.svh[b + i]); }
}
static double rel(const float * a, const float * b, int n) { double e = 0, s = 0; for (int i = 0; i < n; i++) { e += ((double) a[i] - b[i]) * ((double) a[i] - b[i]); s += (double) b[i] * b[i]; } return sqrt(e / s); }
int main(int c, char ** v) {
    const int T = 32, K = 2048, N = 512; FILE * o = fopen(v[1], "wb"); const uint32_t nc = c - 2, z = 0; fwrite("EXL3EXP1", 1, 8, o); fwrite(&nc, 4, 1, o); fwrite(&z, 4, 1, o); int bad = 0;
    float * x = (float *) memalign(128, T * K * 4); std::mt19937 g(7); std::normal_distribution<float> nd;
    for (int t = 0; t < T; t++) for (int i = 0; i < K; i++) x[t * K + i] = nd(g) * 0.5f;
    for (int t = T / 2; t < T; t++) { x[t * K + 137] += 60; x[t * K + 1201] -= 25; }  // a dominant component, as a hidden state has
    for (int a = 2; a < c; a++) {
        Mat m[3]; const char * nm[3] = {"gate", "up", "down"}; int bits = 0, hb = 0;
        for (int i = 0; i < 3; i++) { std::string d = std::string(v[a]) + "/" + nm[i] + "_proj."; m[i].t = rd<uint16_t>(d + "trellis.bin"); m[i].su = rd<at::Half>(d + "suh.bin"); m[i].sv = rd<at::Half>(d + "svh.bin"); const int k2 = m[i].t.size() * 16 / (K * N / 2); bits = k2 / 2; hb = k2 & 1; m[i].m = MoeCpuMatrix{m[i].t.data(), m[i].su.data(), m[i].sv.data(), nullptr, i == 2 ? N : K, i == 2 ? K : N, bits, hb, 0}; }
        const size_t one = m[0].t.size() * 2; uint8_t * w = (uint8_t *) memalign(128, 3 * one); float * sc = (float *) memalign(128, (3 * K + 3 * N) * 4), * s = sc;
        for (int i = 0; i < 3; i++) { const int k = m[i].m.k, n = m[i].m.n; exl3_repack32((uint8_t *) m[i].t.data(), bits, hb, k / 16, n / 16, w + i * one);
            for (int j = 0; j < k; j++) *s++ = half_to_float(m[i].su[j]) * HAD_SCALE;
            for (int cg = 0; cg < n / 512; cg++) for (int q = 0; q < 16; q++) for (int l = 0; l < 32; l++) *s++ = half_to_float(m[i].sv[(cg * 32 + l) * 16 + q]) * HAD_SCALE * mul1_k_inv(); }
        std::vector<float> G(T * N), U(T * N), A(T * N), Y(T * K); for (int t = 0; t < T; t += 4) { run(m[0].m, x + t * K, &G[t * N], 4); run(m[1].m, x + t * K, &U[t * N], 4); }
        for (int i = 0; i < T * N; i++) A[i] = G[i] / (1.0f + expf(-G[i])) * U[i];
        for (int t = 0; t < T; t += 4) run(m[2].m, &A[t * N], &Y[t * K], 4);
        float * y1 = (float *) memalign(128, T * K * 4), * y2 = (float *) memalign(128, T * K * 4), * y0 = (float *) memalign(128, T * K * 4), * yh = (float *) memalign(128, T * K * 4); int nw = 0, nws = 0;
        for (int t = 0; t < T; t++) { emu_expert(bits, hb, w, sc, x + t * K, 1, y1 + t * K); emu_expert(bits, hb, w, sc, x + t * K, 2, y2 + t * K); (t < T / 2 ? nw : nws) += emu_expert(bits, hb, w, sc, x + t * K, 0, y0 + t * K); }
        emu_hmx(bits, hb, w, sc, x, yh);
        printf("%s: %d%s bits\n", v[a], bits, hb ? ".5" : "");
        for (int p = 0; p < 2; p++) { const int f = p * T / 2 * K, n = T / 2 * K; const double e1 = rel(y1 + f, &Y[f], n), e2 = rel(y2 + f, &Y[f], n), e0 = rel(y0 + f, &Y[f], n), eh = rel(yh + f, &Y[f], n);
            printf("  %-18s error against ExLlamaV3: one int8 row %.5f, two rows %.5f, automatic %.5f (two rows for %d of %d matrices), HMX fp16 %.5f\n", p ? "spiky input" : "even input", e1, e2, e0, p ? nws : nw, T / 2 * 3, eh); bad += e2 > 2e-3 || eh > 4e-3 || e0 > 0.03; }
        // the kernel for several rows: exact
        for (int rows : {2, 4, 8}) for (int i = 0; i < 3; i += 2) { const int k = m[i].m.k, n = m[i].m.n; std::vector<int8_t> xi(rows * k); std::vector<int32_t> xr(rows * k), acc(n); for (int j = 0; j < rows * k; j++) { xi[j] = (int8_t) ((int) (g() % 255) - 127); xr[j] = (int32_t) ((uint8_t) xi[j] * 0x01010101u); }
            int32_t * part = (int32_t *) memalign(128, rows * n * 4); emu_multi(bits, hb, rows, w + i * one, xr.data(), k, k / 16, n / 512, part); exl3_pos tab[256]; exl3_pos_table(bits, hb, tab); int wr = 0;
            for (int r = 0; r < rows; r++) { exl3_gemv32_emul(w + i * one, bits, hb, k / 16, n / 16, tab, &xi[r * k], acc.data()); for (int j = 0; j < n; j++) wr += acc[j] != part[((j / 512) * rows * 16 + r * 16 + (j & 15)) * 32 + (j % 512) / 16]; }
            printf("  %d rows, %dx%d: %s\n", rows, k, n, wr ? "WRONG" : "exact"); bad += !!wr; free(part); }
        const uint32_t h[8] = {(uint32_t) bits, (uint32_t) hb, (uint32_t) K, (uint32_t) N, (uint32_t) T, (uint32_t) (3 * one), (3 * K + 3 * N) * 4, 0}; fwrite(h, 4, 8, o); fwrite(w, 1, 3 * one, o); fwrite(sc, 4, 3 * K + 3 * N, o); fwrite(x, 4, T * K, o); fwrite(Y.data(), 4, T * K, o); fwrite(y1, 4, T * K, o); fwrite(y2, 4, T * K, o); }
    fclose(o); printf("%d wrong\n", bad); return bad; }
