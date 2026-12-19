// The NPU's EXL3 operations (htp/exl3-ops.c), emulated, against ggml-cpu's reference: the experts' MUL_MAT_ID of a
// test model (mktest.py), then its dense MUL_MAT weights. run model.gguf [dense|experts]
extern "C" {
#include "emu_env.h"
#include "exl3-ops.h"
int exl3_matmul_id(struct htp_ops_context * octx, const struct htp_mmid_mapping * map);
int exl3_matmul(struct htp_ops_context * octx);
int emu_mode = 0; float emu_acc[32][32];
}
#undef restrict
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <cmath>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#ifdef _WIN32
#include <malloc.h>
static uint8_t * emu_alloc(size_t s) { return (uint8_t *) _aligned_malloc(s, 4096); }
static void emu_free(void * p) { _aligned_free(p); }
#else
#include <stdlib.h>
static uint8_t * emu_alloc(size_t s) { void * p = nullptr; return posix_memalign(&p, 4096, (s + 4095) & ~(size_t) 4095) ? nullptr : (uint8_t *) p; }  // Termux has no aligned_alloc
static void emu_free(void * p) { free(p); }
#endif
extern "C" void emu_mpy(const void * act, const void * w, int tiles) { const emu_f16 * a = (const emu_f16 *) act, * b = (const emu_f16 *) w;
    for (int i = 0; i < tiles * 32; i++) for (int t = 0; t < 32; t++) { const float x = a[i / 32 * 1024 + t / 2 * 64 + 2 * (i % 32) + (t & 1)]; const emu_f16 * v = b + i / 32 * 1024 + (i % 32) / 2 * 64 + (i & 1); for (int c = 0; c < 32; c++) emu_acc[t][c] += x * (float) v[2 * c]; } }
extern "C" void emu_store(void * out, const void * sc) { if (*(const uint32_t *) sc != 0x3000) { printf("wrong HMX scale\n"); abort(); } emu_f16 * o = (emu_f16 *) out; for (int t = 0; t < 32; t++) for (int c = 0; c < 32; c++) o[t / 2 * 64 + 2 * c + (t & 1)] = (emu_f16) (emu_acc[t][c] * 0.125f); }
struct wt { work_queue_func_t f; const htp_thread_t * th; unsigned n, i; void * d; };
extern "C" bool work_queue_run(work_queue_t q, work_queue_func_t f, void * data, unsigned n) { pthread_t t[8]; wt w[8];
    for (unsigned i = 0; i < n; i++) { w[i] = { f, &q->th[i], n, i, data }; pthread_create(&t[i], nullptr, [](void * p) -> void * { wt * w = (wt *) p; w->f(w->th, w->n, w->i, w->d); return nullptr; }, &w[i]); }
    for (unsigned i = 0; i < n; i++) pthread_join(t[i], nullptr); return true; }
extern "C" bool hmx_queue_push(hmx_queue_t q, hmx_queue_desc d) { q->d = d; if (q->n++) { printf("two HMX jobs\n"); abort(); } static htp_thread_t th; if (emu_mode == 1) d.func(&th, d.data); if (emu_mode == 2) pthread_create(&q->t, nullptr, [](void * p) -> void * { hmx_queue_desc * d = (hmx_queue_desc *) p; d->func(&th, d->data); return nullptr; }, &q->d); return true; }
extern "C" hmx_queue_desc hmx_queue_pop(hmx_queue_t q) { static htp_thread_t th; if (q->n-- != 1) { printf("pop of an empty HMX queue\n"); abort(); } if (emu_mode == 0) q->d.func(&th, q->d.data); if (emu_mode == 2) pthread_join(q->t, nullptr); return q->d; }

static const size_t VTCM_BUDGET = (8u << 20) - 128;  // the Fold 8's, less the guard
static emu_wq wq; static emu_hq hq;
// EMU_SPAD=<bytes>: the size of the DDR scratch (the NPU's is 512 KiB); 0 = none, then x' stays in VTCM
static size_t spad_size() { static const size_t n = getenv("EMU_SPAD") ? strtoull(getenv("EMU_SPAD"), nullptr, 10) : 512 * 1024; return n; }
static uint8_t * spad() { static uint8_t * p = spad_size() ? emu_alloc(spad_size()) : nullptr; if (p) memset(p, 0xff, spad_size()); return p; }
static htp_context make_ctx(size_t vtcm, unsigned seed) { for (int i = 0; i < 8; i++) { wq.th[i] = { (unsigned) i, &wq.q[i], nullptr }; wq.q[i].seed = i + seed; wq.q[i].max = 0; wq.q[i].push = wq.q[i].pop = 0; } htp_context hc = { &wq, &hq, emu_alloc(vtcm), vtcm, spad(), spad_size() }; memset(hc.vtcm_base, 0xff, vtcm); return hc; }
static void fill_tensor(htp_tensor & t, const ggml_tensor * g, const void * data, int type) { t = {}; t.data = (uint64_t) (uintptr_t) data; t.type = type; for (int i = 0; i < 4; i++) { t.ne[i] = g->ne[i]; t.nb[i] = g->nb[i]; } }
// errors of the op's rows against the reference's: over all, and the worst row
static void errors(const uint8_t * ya, bool f16, const float * yr, int64_t rows, int n, double * all, double * worst) { double e = 0, s = 0; *worst = 0;
    for (int64_t r = 0; r < rows; r++) { double er = 0, sr = 0; for (int i = 0; i < n; i++) { const double a = f16 ? (double) ((const emu_f16 *) ya)[r * n + i] : ((const float *) ya)[r * n + i], b = yr[r * n + i]; er += (a - b) * (a - b); sr += b * b; } e += er; s += sr; *worst = std::max(*worst, std::isnan(er) ? 1e9 : sr > 0 ? sqrt(er / sr) : er > 0 ? 1e9 : 0); }
    *all = s > 0 ? sqrt(e / s) : 0; }
static unsigned dma_check(int & bad) { unsigned mx = 0; for (auto & q : wq.q) { if (q.push != q.pop) { printf("DMA left over\n"); bad++; q.pop = q.push; } mx = std::max(mx, q.max); } return mx; }

int main(int argc, char ** argv) {
    ggml_context * gc = nullptr; gguf_context * g = gguf_init_from_file(argv[1], { false, &gc }); std::mt19937 rng(5); std::normal_distribution<float> nd; int bad = 0;
    const std::string what = argc > 2 ? argv[2] : "all";
    if (!g) { printf("can't read %s\n", argv[1]); return 1; }
    if (what != "dense") for (const char * name : { "blk.0.ffn_gate_exps.weight", "blk.0.ffn_gate_up_exps.weight", "blk.1.ffn_down_exps.weight" }) {  // whichever the model has
        ggml_tensor * W = ggml_get_tensor(gc, name); if (!W) continue; const int k = W->ne[0], n = W->ne[1], E = W->ne[2];
        for (int T : { 1, 2, 3, 33, 100 }) for (int nth : { 8, 6, 3, 1 }) for (int f16 = 0; f16 < 2; f16++) for (emu_mode = 0; emu_mode < 3; emu_mode++) {
            if (nth < 8 && (T == 1 || T == 100) && emu_mode) continue;
            const int U = 8, N1 = k == 512 ? U : 1; ggml_init_params p = { (size_t) 64 << 20, nullptr, false }; ggml_context * ctx = ggml_init(p);
            ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, N1, T), * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, U, T);
            for (int i = 0; i < k * N1 * T; i++) { float f = nd(rng) * 0.5f; if (i % (2 * k) == 137) f += 60; ((float *) x->data)[i] = f16 ? (float) (emu_f16) f : f; }
            std::vector<int> o(E); for (int i = 0; i < E; i++) o[i] = i;
            for (int t = 0; t < T; t++) for (int i = 0; i < U; i++) { const int span = t % 3 ? E - i : std::min(E - i, 9); std::swap(o[i], o[i + rng() % span]); ((int32_t *) ids->data)[t * U + i] = o[i]; }
            if (T > 2) ((int32_t *) ids->data)[U + 1] = -1;
            ggml_tensor * y = ggml_mul_mat_id(ctx, W, x, ids); ggml_cgraph * gf = ggml_new_graph(ctx); ggml_build_forward_expand(gf, y); ggml_graph_compute_with_ctx(ctx, gf, 6);
            const int es = f16 ? 2 : 4; uint8_t * xa = emu_alloc((size_t) k * N1 * T * es), * ya = emu_alloc((size_t) n * U * T * es); memset(ya, 0, (size_t) n * U * T * es);
            for (int i = 0; i < k * N1 * T; i++) { if (f16) ((emu_f16 *) xa)[i] = (emu_f16) ((float *) x->data)[i]; else ((float *) xa)[i] = ((float *) x->data)[i]; }
            htp_tensor tw, tx, ti, ty; fill_tensor(tw, W, W->data, W->type); fill_tensor(tx, x, xa, f16); tx.nb[1] = k * es; tx.nb[2] = tx.nb[1] * N1; fill_tensor(ti, ids, ids->data, 26); fill_tensor(ty, y, ya, f16); ty.nb[1] = n * es; ty.nb[2] = ty.nb[1] * U;
            const bool rows = N1 * T > 1; const auto lay = htp_exl3_vtcm_layout(k, n, htp_exl3_rate_k2(W->type), E, nth, rows);
            htp_context hc = make_ctx(lay.size, T); htp_ops_context oc = {}; oc.ctx = &hc; oc.n_hvx = nth; oc.src[0] = &tw; oc.src[1] = &tx; oc.src[2] = &ti; oc.dst = &ty; auto * kp = (htp_mm_kernel_params *) oc.kernel_params; kp->n_hvx = nth; kp->n_hmx = rows;
            htp_mmid_mapping m = {}; m.ids_data = (int32_t *) ids->data; std::vector<uint32_t> cnt(E); std::vector<mmid_row_mapping> mr;
            if (rows) { m.mapping_stride = T; mr.resize((size_t) E * T); for (int t = 0; t < T; t++) for (int i = 0; i < U; i++) { int e = m.ids_data[t * U + i]; if (e >= 0) mr[e * T + cnt[e]++] = { (uint32_t) i, (uint32_t) t }; } m.matrix_row_counts = cnt.data(); m.matrix_rows = mr.data(); }
            const int st = exl3_matmul_id(&oc, &m); double e, wr; errors(ya, f16, (const float *) y->data, (int64_t) U * T, n, &e, &wr); const unsigned mx = dma_check(bad); if (oc.ddr_spad_used) { printf("DDR scratch not given back\n"); bad++; }
            const bool ok = st == HTP_STATUS_OK && wr < 0.05 && lay.size <= VTCM_BUDGET; bad += !ok; if (!ok || (emu_mode == 0 && nth == 8)) printf("%-28s %3d tokens %d threads %s mode %d: status %d error %.5f worst %.5f, VTCM %.2f MB (%u groups a round), DMA depth %u %s\n", name, T, nth, f16 ? "f16" : "f32", emu_mode, st, e, wr, lay.size / 1048576.0, lay.n_cg_round, mx, ok ? "ok" : "WRONG");
            emu_free(xa); emu_free(ya); emu_free(hc.vtcm_base); ggml_free(ctx);
        }
    }
    if (what != "experts") for (const char * name : { "blk.0.ffn_gate_shexp.weight", "blk.0.ffn_up_shexp.weight", "blk.0.ffn_down_shexp.weight", "blk.0.ssm_out.weight", "blk.0.attn_qkv_gate.weight", "output.weight" }) {
        ggml_tensor * W = ggml_get_tensor(gc, name); if (!W) { printf("%s: not in the model, skipped\n", name); continue; } const int k = W->ne[0], n = W->ne[1], k2 = htp_exl3_rate_k2(W->type);
        for (int T : { 1, 2, 3, 33, 100 }) for (int n3 : { 1, 2 }) for (int nth : { 8, 4, 3, 1 }) for (int f16 = 0; f16 < 2; f16++) for (emu_mode = 0; emu_mode < 3; emu_mode++) {
            if (n3 == 2 && T != 1 && (T != 3 || emu_mode || f16)) continue;     // runs with batch dimensions
            if (nth == 4 && T > 2) continue;                                    // 4 threads: the one-row split's 4 and 2 slices
            if (nth < 8 && (T == 1 || T == 100) && emu_mode) continue;
            if (T == 100 && n > 4096 && (nth < 8 || emu_mode == 1)) continue;   // the large weights take long enough
            ggml_init_params p = { (size_t) 256 << 20, nullptr, false }; ggml_context * ctx = ggml_init(p);
            ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, T, n3);
            for (int i = 0; i < k * T * n3; i++) { float f = nd(rng) * 0.5f; if (i % (2 * k) == 137) f += 60; ((float *) x->data)[i] = f16 ? (float) (emu_f16) f : f; }
            ggml_tensor * y = ggml_mul_mat(ctx, W, x); ggml_cgraph * gf = ggml_new_graph(ctx); ggml_build_forward_expand(gf, y); ggml_graph_compute_with_ctx(ctx, gf, 6);
            const int es = f16 ? 2 : 4; const int64_t rows = (int64_t) T * n3; uint8_t * xa = emu_alloc((size_t) k * rows * es), * ya = emu_alloc((size_t) n * rows * es); memset(ya, 0, (size_t) n * rows * es);
            for (int64_t i = 0; i < k * rows; i++) { if (f16) ((emu_f16 *) xa)[i] = (emu_f16) ((float *) x->data)[i]; else ((float *) xa)[i] = ((float *) x->data)[i]; }
            htp_tensor tw, tx, ty; fill_tensor(tw, W, W->data, W->type); fill_tensor(tx, x, xa, f16); tx.nb[1] = k * es; tx.nb[2] = tx.nb[1] * T; tx.nb[3] = tx.nb[2] * n3; fill_tensor(ty, y, ya, f16); ty.nb[1] = n * es; ty.nb[2] = ty.nb[1] * T; ty.nb[3] = ty.nb[2] * n3;
            const bool hmx = rows > HTP_EXL3_DENSE_TOKENS; const uint32_t cgr = hmx ? htp_exl3_dense_cg_round(k, n, k2, nth, VTCM_BUDGET) : 0; const auto lay = htp_exl3_dense_layout(k, n, k2, nth, hmx, cgr);
            htp_context hc = make_ctx(lay.size, T + 7); htp_ops_context oc = {}; oc.ctx = &hc; oc.n_hvx = nth; oc.src[0] = &tw; oc.src[1] = &tx; oc.dst = &ty; auto * kp = (htp_mm_kernel_params *) oc.kernel_params; kp->n_hvx = nth; kp->n_hmx = hmx; kp->m_chunk = cgr;
            const int st = exl3_matmul(&oc); double e, wr; errors(ya, f16, (const float *) y->data, rows, n, &e, &wr); const unsigned mx = dma_check(bad); if (oc.ddr_spad_used) { printf("DDR scratch not given back\n"); bad++; }
            const bool ok = st == HTP_STATUS_OK && wr < 0.05 && (!hmx || cgr > 0); bad += !ok; if (!ok || (emu_mode == 0 && nth == 8)) printf("%-28s %3d rows x%d %d threads %s mode %d: status %d error %.5f worst %.5f, VTCM %.2f MB (%u groups a round), DMA depth %u %s\n", name, T, n3, nth, f16 ? "f16" : "f32", emu_mode, st, e, wr, lay.size / 1048576.0, cgr, mx, ok ? "ok" : "WRONG");
            fflush(stdout); emu_free(xa); emu_free(ya); emu_free(hc.vtcm_base); ggml_free(ctx);
        }
    }
    printf("%d wrong\n", bad); return bad != 0;
}
