// Tests of patch 0001's Hexagon repack by slice range, off the phone: htp-repack.cpp builds alone on any arm64 or
// x86 Linux (it is the CPU side of the backend). For every tiled weight type: tiling experts one at a time by range,
// one expert as its own tensor (the pre-tiled side file) and the in-place repack of a bank must all give the bytes of
// tiling the whole bank at once, nothing written past the tiled size. Started from Review 25's probe
// (BuBuDuDu-Chat review-25/probes/llama-moe). Build: tests/run.sh, or
//   g++ -std=c++17 -O1 -pthread -I<tree>/ggml/include -I<tree>/ggml/src -I<tree>/ggml/src/ggml-hexagon \
//       <tree>/ggml/src/ggml-hexagon/htp-repack.cpp repack_test.cpp
#include "htp-repack.h"
#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

// ---- stubs for the ggml symbols htp-repack.cpp links to ----
struct tinfo { ggml_type type; const char * name; int blck; int bytes; };
static const tinfo TYPES[] = {
    { GGML_TYPE_Q4_0,    "Q4_0",    32,  18 }, { GGML_TYPE_IQ4_NL,  "IQ4_NL",  32,  18 },
    { GGML_TYPE_Q4_1,    "Q4_1",    32,  20 }, { GGML_TYPE_Q5_0,    "Q5_0",    32,  22 },
    { GGML_TYPE_Q5_1,    "Q5_1",    32,  24 }, { GGML_TYPE_Q8_0,    "Q8_0",    32,  34 },
    { GGML_TYPE_MXFP4,   "MXFP4",   32,  17 }, { GGML_TYPE_IQ2_XXS, "IQ2_XXS", 256, 66 },
    { GGML_TYPE_IQ4_XS,  "IQ4_XS",  256, 136 }, { GGML_TYPE_Q2_K,   "Q2_K",    256, 84 },
    { GGML_TYPE_Q3_K,    "Q3_K",    256, 110 }, { GGML_TYPE_Q4_K,   "Q4_K",    256, 144 },
    { GGML_TYPE_Q5_K,    "Q5_K",    256, 176 }, { GGML_TYPE_Q6_K,   "Q6_K",    256, 210 },
    // the types R25-llama-moe-4 found outside the range list: a write of one expert re-tiled the whole bank
    { GGML_TYPE_Q1_0,    "Q1_0",    128, 18 }, { GGML_TYPE_Q2_0,   "Q2_0",    64,  18 },
    { GGML_TYPE_NVFP4,   "NVFP4",   64,  36 }, { GGML_TYPE_F8_E4M3, "F8_E4M3", 1,   1 },
    { GGML_TYPE_F16,     "F16",     1,   2 },  { GGML_TYPE_BF16,    "BF16",    1,   2 },
    { GGML_TYPE_F32,     "F32",     1,   4 },
};
static const tinfo & info(ggml_type t) {
    for (const tinfo & i : TYPES) if (i.type == t) return i;
    fprintf(stderr, "type %d not in the test's table\n", (int) t); abort();
}
extern "C" {
size_t ggml_row_size(enum ggml_type type, int64_t ne) { return (size_t) ne / info(type).blck * info(type).bytes; }
size_t ggml_nbytes(const struct ggml_tensor * t) { return ggml_row_size(t->type, t->ne[0]) * t->ne[1] * t->ne[2] * t->ne[3]; }
float ggml_fp16_to_fp32(ggml_fp16_t h) { __fp16 v; memcpy(&v, &h, 2); return (float) v; }
ggml_bf16_t ggml_fp32_to_bf16(float f) { ggml_bf16_t r; uint32_t u; memcpy(&u, &f, 4); r.bits = (uint16_t) (u >> 16); return r; }
void ggml_abort(const char * file, int line, const char * fmt, ...) { fprintf(stderr, "ggml_abort %s:%d %s\n", file, line, fmt); abort(); }
}

static size_t round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }
// ggml-hexagon.cpp: htp_pretile_slice_size
static size_t tiled_slice(ggml_type type, int64_t ne0, int64_t ne1) {
    return htp_tiled_row_size(type, round_up(ne0, 32)) * round_up(ne1, 32);
}
static ggml_tensor make(ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, void * data) {
    ggml_tensor t = {};
    t.type = type; t.ne[0] = ne0; t.ne[1] = ne1; t.ne[2] = ne2; t.ne[3] = 1;
    t.nb[0] = 1; t.nb[1] = ggml_row_size(type, ne0); t.nb[2] = t.nb[1] * ne1; t.nb[3] = t.nb[2] * ne2;
    t.data = data;
    return t;
}

int main() {
    std::mt19937 rng(25);
    int bad = 0;
    for (const tinfo & ti : TYPES) {
        if (!htp_is_tiled_weight_type(ti.type)) { printf("%-8s is not a tiled type?\n", ti.name); bad++; continue; }
        if (!htp_repack_tiled_range_ok(ti.type)) { printf("FAIL %-8s takes no slice range: every expert written re-tiles the whole bank\n", ti.name); bad++; continue; }
        // two shapes: rows a multiple of 32 and not (padding rows), slice above 128 KiB so the repack uses threads
        for (int64_t ne1 : { 64, 40 }) {
            const int64_t ne0 = 2048, ne2 = 5;
            const size_t raw   = (size_t) ne1 * ggml_row_size(ti.type, ne0);
            const size_t tiled = tiled_slice(ti.type, ne0, ne1);
            const size_t guard = 4096;
            std::vector<uint8_t> src(raw * ne2);
            for (auto & b : src) b = (uint8_t) rng();
            // finite fp16 scales at the start of the blocks that keep one there (elsewhere harmless)
            if (ti.blck > 1) {
                for (size_t o = 0; o + 2 <= src.size(); o += ti.bytes) { __fp16 d = 0.001f + (rng() % 1000) * 0.0001f; memcpy(&src[o], &d, 2); }
            }

            // W: the whole bank at once (upstream's path)
            std::vector<uint8_t> W(tiled * ne2 + guard, 0x5A);
            ggml_tensor tw = make(ti.type, ne0, ne1, ne2, W.data());
            htp_repack_tensor_tiled(&tw, src.data(), src.size());
            bool guard_ok = true;
            for (size_t i = tiled * ne2; i < W.size(); ++i) guard_ok = guard_ok && W[i] == 0x5A;

            // S: one expert at a time by range, out of order, into a buffer that held other bytes
            std::vector<uint8_t> S(tiled * ne2 + guard, 0xA5);
            ggml_tensor ts = make(ti.type, ne0, ne1, ne2, S.data());
            for (int64_t i : { 3, 0, 4, 1, 2 }) htp_repack_tensor_tiled_range(&ts, src.data() + i * raw, i * raw, raw);
            for (size_t i = tiled * ne2; i < S.size(); ++i) guard_ok = guard_ok && S[i] == 0xA5;

            // P: ggml_backend_hexagon_pretile: a one-slice tensor per expert
            std::vector<uint8_t> P(tiled * ne2, 0xC3);
            for (int64_t i = 0; i < ne2; ++i) { ggml_tensor tp = make(ti.type, ne0, ne1, 1, P.data() + i * tiled); htp_repack_tensor_tiled(&tp, src.data() + i * raw, raw); }

            // I: the in-place repack of a bank (ggml_hexagon_tensor_repack), in a buffer of the larger layout
            std::vector<uint8_t> I(std::max(raw, tiled) * ne2, 0x3C);
            memcpy(I.data(), src.data(), src.size());
            ggml_tensor tin = make(ti.type, ne0, ne1, ne2, I.data());
            htp_repack_tensor_tiled_inplace(&tin);

            const bool s_ok = memcmp(W.data(), S.data(), tiled * ne2) == 0;
            const bool p_ok = memcmp(W.data(), P.data(), tiled * ne2) == 0;
            const bool i_ok = memcmp(W.data(), I.data(), tiled * ne2) == 0;
            const bool ok   = s_ok && p_ok && i_ok && guard_ok;
            printf("%s %-8s ne1=%-3lld raw %7zu tiled %7zu | range %s  pretile %s  in-place (%s) %s  guard %s\n",
                ok ? "ok  " : "FAIL", ti.name, (long long) ne1, raw, tiled, s_ok ? "same" : "DIFF", p_ok ? "same" : "DIFF",
                tiled >= raw ? "from the last" : "from the first", i_ok ? "same" : "DIFF", guard_ok ? "ok" : "OVERRUN");
            bad += !ok;
        }
    }
    printf(bad ? "FAIL: %d\n" : "per-slice tiling is byte-identical to whole-bank tiling for every tiled type\n", bad);
    return bad != 0;
}
