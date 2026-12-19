// stand-ins for what fa_push_rows_tile needs from the NPU runtime: a 2-D DMA queue whose transfers
// complete as late, as early, or as mixed as they may; the tensor header; one HVX intrinsic; and the
// NPU's caches, as far as they matter here. Scalar loads see a shadow copy of each buffer that is
// refreshed only by hex_l2flush (the line drop the kernels do before they load host-written memory);
// the DMA engine reads the memory itself. A kernel that reads a buffer without dropping its lines
// sees what the last graph left in the shadow.
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t dma_addr_t;
typedef struct { dma_addr_t dst, src; } dma_data;
#define dma_make_data(d, s) ((dma_data) { (dma_addr_t) (d), (dma_addr_t) (s) })

struct htp_tensor {
    uint64_t data;
    uint64_t nb[4];
    uint32_t ne[4];
};

extern int emu_mode;       // 0: at the pop, 1: at the push, 2: either
extern unsigned emu_copies;    // transfers the emulated engine carried out
extern unsigned emu_drops;     // cache lines the kernel dropped before loading
extern unsigned emu_underflow; // pops of an empty queue
extern unsigned emu_dropped;   // pushes into a full ring, which the ring drops

// ---- the caches: (real, shadow) pairs; the kernels are given the shadow's address ----
#define EMU_PAIRS 4
typedef struct { uint8_t * real, * shadow; size_t size; } emu_pair;
extern emu_pair emu_pairs[EMU_PAIRS];
extern int emu_n_pairs;

// a buffer of size bytes: what the host writes goes to *real, the kernel reads *shadow
static inline void emu_buffer(void ** real, void ** shadow, size_t size) {
    emu_pair * p = &emu_pairs[emu_n_pairs++];
    if (emu_n_pairs > EMU_PAIRS) { printf("too many buffer pairs\n"); abort(); }
    p->real = (uint8_t *) malloc(size);
    p->shadow = (uint8_t *) malloc(size);
    p->size = size;
    memset(p->shadow, 0xEE, size);  // the caches hold whatever was there before
    *real = p->real;
    *shadow = p->shadow;
}

static inline emu_pair * emu_pair_of(const void * addr, size_t size) {
    for (int i = 0; i < emu_n_pairs; ++i) {
        if ((const uint8_t *) addr >= emu_pairs[i].shadow && (const uint8_t *) addr + size <= emu_pairs[i].shadow + emu_pairs[i].size) {
            return &emu_pairs[i];
        }
    }
    return NULL;
}

// drop the cached lines of a range: the next scalar loads of it read the memory
static inline void hex_l2flush(void * addr, size_t size) {
    emu_pair * p = emu_pair_of(addr, size);
    if (!p) { printf("hex_l2flush outside the known buffers\n"); abort(); }
    const size_t off = (size_t) ((uint8_t *) addr - p->shadow);
    memcpy(p->shadow + off, p->real + off, size);
    emu_drops += (unsigned) ((size + 63) / 64);
}

// ---- the DMA queue ----
typedef struct { dma_data d; size_t ds, ss, row, n; int done; } emu_desc;
#define EMU_CAP 2048  // room for any ring the tests make
// the ring the kernels get (main.c's HTP_DMA_QUEUE_CAPACITY, passed by build.sh); 256 before it was a constant
#ifndef RING_CAP
#define RING_CAP 256
#endif
typedef struct { emu_desc r[EMU_CAP]; unsigned push, pop, seed; size_t cap; } dma_queue;

static inline unsigned emu_rand(unsigned * s) { *s = *s * 1103515245u + 12345u; return (*s >> 16) & 0x7fff; }

static inline void emu_copy(dma_queue * q, unsigned i) {
    emu_desc * e = &q->r[i & (EMU_CAP - 1)];
    if (e->done) return;
    for (size_t r = 0; r < e->n; r++) {
        uint8_t * dst = (uint8_t *) (uintptr_t) (e->d.dst + r * e->ds);
        const uint8_t * src = (const uint8_t *) (uintptr_t) (e->d.src + r * e->ss);
        emu_pair * p = emu_pair_of(src, e->row);  // the engine is not behind the caches
        if (p) src = p->real + (src - p->shadow);
        memcpy(dst, src, e->row);
    }
    e->done = 1;
    emu_copies += e->n > 0;
}

static inline uint32_t dma_queue_capacity(dma_queue * q) { return (uint32_t) q->cap; }
static inline uint32_t dma_queue_depth(dma_queue * q) { return q->push - q->pop; }

static inline bool dma_queue_push(dma_queue * q, dma_data d, size_t ds, size_t ss, size_t row, size_t n) {
    // the ring keeps one slot free (full when push + 1 == pop), so it holds cap - 1; dma_ring_push_* returns false
    // into a full ring and the kernels do not check, so the descriptor is lost
    if (q->push - q->pop >= q->cap - 1) { emu_dropped++; return false; }
    unsigned i = q->push++;
    q->r[i & (EMU_CAP - 1)] = (emu_desc) { d, ds, ss, row, n, 0 };
    if (emu_mode == 1 || (emu_mode == 2 && emu_rand(&q->seed) % 2)) {
        for (unsigned j = q->pop; j <= i; j++) emu_copy(q, j);
    }
    return true;
}

static inline dma_data dma_queue_pop(dma_queue * q) {
    if (q->pop == q->push) { emu_underflow++; return (dma_data) { 0, 0 }; }  // the kernel popped more than it queued
    emu_copy(q, q->pop);  // the engine finishes in order: everything before it too
    return q->r[q->pop++ & (EMU_CAP - 1)].d;
}

static inline void hvx_splat_u8_u(void * dst, uint8_t v, size_t n) { memset(dst, v, n); }
