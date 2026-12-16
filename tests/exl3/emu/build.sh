#!/bin/sh
# Builds the NPU's EXL3 operation (patch 0004, htp/exl3-ops.c) for the CPU, with the HVX intrinsics, the threads, the
# DMA and the HMX queue emulated, and a program that compares it with ggml-cpu's reference:
#   build.sh <patched llama.cpp tree> <its CPU build's folder with libggml*.so> <out folder>;  <out>/run model.gguf
# The transfers complete as late, as early, or as mixed as they may. SAN=-fsanitize=address checks the memory's bounds.
# The kernels' unroll pragmas are taken out: emulated and unrolled they need gigabytes to compile.
set -eu
H=$1/ggml/src/ggml-hexagon/htp here=$(cd "$(dirname "$0")" && pwd) lib=$(cd "$2" && pwd) out=$3
mkdir -p "$out/src"
cp "$H/exl3-ops.h" "$H/htp-ops.h" "$here"/*.h "$out/src/"
for h in hex-utils hmx-queue hmx-utils htp-ctx matmul-ops matmul-internal work-queue hvx-base HAP_farf; do
  echo '#include "emu_env.h"' > "$out/src/$h.h"
done
sed '/pragma clang loop unroll/d; s/__asm__ volatile("" ::: "memory");//' "$H/exl3-kernels.h" > "$out/src/exl3-kernels.h"
sed -e '/HMX_SET_BIAS/d; /syncht/d' -e 's/asm volatile(HMX_CLRACC_F16());/memset(emu_acc, 0, sizeof(emu_acc));/' \
  -e 's/asm volatile(HMX_LOAD_MPY_DEEP_F16.*"r"(act + d \* 16), "r"(\(.*\)));/(void) range; emu_mpy(act + d * 16, \1, (int) cnt);/' \
  -e 's/asm volatile(HMX_STORE_AFTER_F16.*/emu_store(out + c * 16, op->vtcm + op->at.hmx_scales);/' "$H/exl3-ops.c" > "$out/src/exl3-ops.c"
flags="${SAN:-} -g -march=armv8.2-a+fp16 -Wno-psabi -I$out/src -I$1/ggml/src -I$1/ggml/include"
clang -O1 -D__HVX_ARCH__=81 $flags -c "$out/src/exl3-ops.c" -o "$out/exl3-ops.o"
clang++ -std=c++17 -O2 $flags "$here/run.cpp" "$out/exl3-ops.o" -L"$lib" -lggml -lggml-base -lggml-cpu "-Wl,-rpath,$lib" -o "$out/run"
