#pragma once
#include <stdint.h>
typedef uint32_t HVX_Vector __attribute__((vector_size(128)));
typedef uint32_t HVX_UVector __attribute__((vector_size(128), aligned(4)));
