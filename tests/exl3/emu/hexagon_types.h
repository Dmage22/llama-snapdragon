#pragma once
#include <stdint.h>
typedef uint32_t HVX_Vector __attribute__((vector_size(128)));
typedef uint32_t HVX_UVector __attribute__((vector_size(128), aligned(4)));
typedef struct { HVX_Vector v[2]; } HVX_VectorPair;
typedef HVX_Vector HVX_VectorPred;  // all ones or zero in each lane
#if defined(__aarch64__) || defined(__arm__)
typedef __fp16 emu_f16;
#else
typedef _Float16 emu_f16;  // gcc 12+ and clang 15+ on x86
#endif
