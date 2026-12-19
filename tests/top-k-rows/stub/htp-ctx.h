// stand-ins for what top-k-rows-ops.c needs from the NPU runtime: the op context, the tensor header, the multi-device
// partition, the DDR scratch, and the caches. Each buffer the kernel sees is a (real, shadow) pair: scalar loads and
// stores go to the shadow; hex_l2flush (clean + invalidate) writes an output's shadow back to memory and reloads an
// input's shadow from memory. So an input read without dropping its lines sees stale bytes, and an output not cleaned
// never reaches memory (the flash attention reads it by DMA).
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HTP_STATUS_OK           0
#define HTP_STATUS_INTERNAL_ERR 2

struct htp_tensor {
    uint64_t data;
    uint32_t size, flags, type;
    uint16_t bi, ti;
    uint32_t ne[4];
    uint32_t nb[4];
};

struct fastdiv_values { uint32_t m, l; };
struct htp_mdev_group { uint32_t count, idx; struct fastdiv_values count_div; };
typedef struct { int unused; } htp_thread_t;
typedef void (*work_queue_func_t)(const htp_thread_t * th, unsigned int n, unsigned int i, void *);
typedef struct { uint32_t n_threads; uint32_t n_runs, n_jobs; } * work_queue_t;
struct htp_context { struct htp_mdev_group mdev; void * ddr_spad_base; size_t ddr_spad_size; work_queue_t hvx_queue; };
struct htp_ops_context {
    struct htp_context * ctx;
    const struct htp_tensor * src[10];
    union {
        const struct htp_tensor * dst;
        const struct htp_tensor * dsts[4];
    };
    uint8_t kernel_params[128];
    uint32_t n_hvx;
    size_t ddr_spad_used;
};

// the worker threads, one job after another, the last first: a job that needs another's work done before it fails
static inline bool work_queue_run(work_queue_t q, work_queue_func_t func, void * data, unsigned int n) {
    if (n == 0 || n > q->n_threads) {
        printf("work_queue_run: %u jobs for %u threads\n", n, q->n_threads);
        abort();
    }
    q->n_runs++;
    q->n_jobs += n;
    htp_thread_t th = { 0 };
    for (unsigned int i = n; i-- > 0;) {
        func(&th, n, i, data);
    }
    return true;
}

struct htp_tensor_mdev_range { uint32_t start, count; };
static inline struct htp_tensor_mdev_range htp_tensor_mdev_partition(uint32_t n, uint32_t align, uint32_t idx, uint32_t count,
                                                                     const struct fastdiv_values * d) {
    (void) align; (void) d;
    const uint32_t per = (n + count - 1) / count, s = idx * per < n ? idx * per : n, e = s + per < n ? s + per : n;
    return (struct htp_tensor_mdev_range) { s, e - s };
}

static inline void * htp_ddr_spad_alloc(struct htp_ops_context * octx, size_t size) {
    const size_t aligned = (size + 127) & ~(size_t) 127;
    if (aligned > octx->ctx->ddr_spad_size - octx->ddr_spad_used) return NULL;
    void * p = (uint8_t *) octx->ctx->ddr_spad_base + octx->ddr_spad_used;
    octx->ddr_spad_used += aligned;
    return p;
}
static inline void htp_ddr_spad_restore(struct htp_ops_context * octx, size_t mark) { octx->ddr_spad_used = mark; }

// ---- the caches ----
#define EMU_PAIRS 8
typedef struct { uint8_t * real, * shadow; size_t size; bool out; void * alloc[2]; } emu_pair;
extern emu_pair emu_pairs[EMU_PAIRS];
extern int emu_n_pairs;

static inline void * emu_buffer(void ** real, size_t size, bool out) {
    emu_pair * p = &emu_pairs[emu_n_pairs++];
    // on whole lines, as the NPU's buffers: a run of cells is on one line or two by its address
    p->alloc[0] = malloc(size + 64); p->alloc[1] = malloc(size + 64);
    p->real   = (uint8_t *) (((uintptr_t) p->alloc[0] + 63) & ~(uintptr_t) 63);
    p->shadow = (uint8_t *) (((uintptr_t) p->alloc[1] + 63) & ~(uintptr_t) 63);
    p->size = size; p->out = out;
    memset(p->real, 0xEE, size); memset(p->shadow, 0xEE, size);  // the caches hold whatever was there before
    *real = p->real;
    return p->shadow;
}
static inline void hex_l2flush(void * addr, size_t size);
static inline void hex_l2drop_line(const void * addr) { hex_l2flush((void *) addr, 1); }
static inline void hex_l2sync(void) {}
static inline void hex_dcfetch_line(const void * addr) { (void) addr; }
static inline void hex_l2flush(void * addr, size_t size) {
    for (int i = 0; i < emu_n_pairs; ++i) {
        emu_pair * p = &emu_pairs[i];
        if ((uint8_t *) addr >= p->shadow && (uint8_t *) addr + size <= p->shadow + p->size) {
            // whole 64-byte lines, as the real one
            size_t s = (size_t) ((uint8_t *) addr - p->shadow) & ~(size_t) 63, e = ((size_t) ((uint8_t *) addr - p->shadow) + size + 63) & ~(size_t) 63;
            if (e > p->size) e = p->size;
            if (p->out) memcpy(p->real + s, p->shadow + s, e - s); else memcpy(p->shadow + s, p->real + s, e - s);
            return;
        }
    }
    printf("hex_l2flush outside the known buffers\n");
    abort();
}
