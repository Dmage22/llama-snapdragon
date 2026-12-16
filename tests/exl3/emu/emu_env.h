// stand-ins for the NPU runtime: threads, DMA and the HMX queue, each as late or as early as it may happen
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include "hexagon_protos.h"
#include "htp-ops.h"
#define restrict __restrict
typedef uint64_t dma_addr_t;
typedef struct { dma_addr_t dst, src; } dma_data;
#define dma_make_data(d, s) ((dma_data) { (dma_addr_t) (d), (dma_addr_t) (s) })
extern int emu_mode;  // 0: at the pop, 1: at the push, 2: either
typedef struct { struct { dma_data d; size_t n; int done; } r[256]; unsigned push, pop, seed, max; } dma_queue;
static inline unsigned emu_rand(unsigned * s) { *s = *s * 1103515245u + 12345u; return (*s >> 16) & 0x7fff; }
static inline void emu_copy(dma_queue * q, unsigned i) { if (!q->r[i & 255].done) { memcpy((void *) (uintptr_t) q->r[i & 255].d.dst, (const void *) (uintptr_t) q->r[i & 255].d.src, q->r[i & 255].n); q->r[i & 255].done = 1; } }
static inline bool dma_queue_push(dma_queue * q, dma_data d, size_t ds, size_t ss, size_t row, size_t n) {
    if (q->push - q->pop >= 255) { printf("DMA queue full\n"); abort(); }
    (void) ds; (void) ss; unsigned i = q->push++; q->r[i & 255].d = d; q->r[i & 255].n = row * n; q->r[i & 255].done = 0; if (q->push - q->pop > q->max) q->max = q->push - q->pop;
    if (emu_mode == 1 || (emu_mode == 2 && emu_rand(&q->seed) % 2)) { if (emu_mode == 1) for (unsigned j = q->pop; j != q->push; j++) emu_copy(q, j); else emu_copy(q, i); }
    return true;
}
static inline dma_data dma_queue_pop(dma_queue * q) { if (q->pop == q->push) { printf("pop of an empty DMA queue\n"); abort(); } unsigned i = q->pop; emu_copy(q, i); q->pop++; return q->r[i & 255].d; }
static inline void dma_queue_flush(dma_queue * q) { while (q->pop != q->push) dma_queue_pop(q); }
struct htp_thread_trace { int x; };
typedef struct { unsigned tid; dma_queue * dma_q; struct htp_thread_trace * trace; } htp_thread_t;
#define htp_trace_event_start(t, e, i) ((void) (t))
#define htp_trace_event_stop(t, e, i) ((void) (t))
typedef void (*work_queue_func_t)(const htp_thread_t *, unsigned, unsigned, void *);
typedef struct { htp_thread_t th[8]; dma_queue q[8]; } emu_wq; typedef emu_wq * work_queue_t;
bool work_queue_run(work_queue_t q, work_queue_func_t f, void * data, unsigned n);
typedef void (*hmx_queue_func)(const htp_thread_t *, void *);
struct hmx_queue_desc { hmx_queue_func func; void * data; };
typedef struct { pthread_t t; struct hmx_queue_desc d; int n; } emu_hq; typedef emu_hq * hmx_queue_t;
static inline struct hmx_queue_desc hmx_queue_make_desc(hmx_queue_func f, void * d) { struct hmx_queue_desc r = { f, d }; return r; }
bool hmx_queue_push(hmx_queue_t q, struct hmx_queue_desc d); struct hmx_queue_desc hmx_queue_pop(hmx_queue_t q);
struct htp_context { work_queue_t hvx_queue; hmx_queue_t hmx_queue; uint8_t * vtcm_base; size_t vtcm_size; void * ddr_spad_base; size_t ddr_spad_size; };
struct htp_ops_context { struct htp_context * ctx; int32_t kernel_params[32]; const struct htp_tensor * src[8]; const struct htp_tensor * dst; uint32_t n_hvx; size_t ddr_spad_used; };
// the context's DDR scratch, as in htp-ctx.h
static inline void * htp_ddr_spad_alloc(struct htp_ops_context * o, size_t size) { const size_t a = (size + 127u) & ~(size_t) 127u; if (!o->ctx->ddr_spad_base || a > o->ctx->ddr_spad_size - o->ddr_spad_used) return NULL; void * p = (uint8_t *) o->ctx->ddr_spad_base + o->ddr_spad_used; o->ddr_spad_used += a; return p; }
static inline void htp_ddr_spad_restore(struct htp_ops_context * o, size_t mark) { o->ddr_spad_used = mark; }
// the fields exl3-ops.c reads, named as in matmul-ops.h
struct htp_mm_kernel_params { uint8_t kernel_type, flags, glu_op, norm_w_idx, n_hmx, n_hvx, n_act_hvx, n_prefetch, n_weights, scale_mask; uint16_t scale_mode; uint32_t m_chunk; };
struct mmid_row_mapping { uint32_t i1, i2; };
struct htp_mmid_mapping { const int32_t * ids_data; uint32_t * matrix_row_counts; struct mmid_row_mapping * matrix_rows; uint32_t mapping_stride, n_skipped; };
static inline size_t hex_smin(size_t a, size_t b) { return a < b ? a : b; }
static inline void hmx_init_column_scales(void * o, HVX_Vector v) { memset(o, 0, 256); memcpy(o, &v, 128); }
EMU hvx_vec_f32_to_f16_shuff(HVX_Vector a, HVX_Vector b) { emu_f16 h[64]; for (int i = 0; i < 32; i++) { h[2*i] = (emu_f16) ((EmuF) a)[i]; h[2*i+1] = (emu_f16) ((EmuF) b)[i]; } HVX_Vector r; memcpy(&r, h, 128); return r; }
EMU hvx_vec_f32_to_f16(HVX_Vector a, HVX_Vector b) { emu_f16 h[64]; for (int i = 0; i < 32; i++) { h[i] = (emu_f16) ((EmuF) a)[i]; h[32 + i] = (emu_f16) ((EmuF) b)[i]; } HVX_Vector r; memcpy(&r, h, 128); return r; }
static inline HVX_VectorPair hvx_vec_f16_to_f32_shuff(HVX_Vector a) { emu_f16 h[64]; EmuF x, y; memcpy(h, &a, 128); for (int i = 0; i < 32; i++) { x[i] = h[2*i]; y[i] = h[2*i+1]; } HVX_VectorPair p = {{(HVX_Vector) x, (HVX_Vector) y}}; return p; }
static inline HVX_VectorPair hvx_vec_f16_to_f32(HVX_Vector a) { emu_f16 h[64]; EmuF x, y; memcpy(h, &a, 128); for (int i = 0; i < 32; i++) { x[i] = h[i]; y[i] = h[32 + i]; } HVX_VectorPair p = {{(HVX_Vector) x, (HVX_Vector) y}}; return p; }
// HMX: one accumulator tile
extern float emu_acc[32][32]; void emu_mpy(const void * act, const void * w, int tiles); void emu_store(void * out, const void * scales);
