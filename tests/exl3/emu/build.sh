#!/bin/sh
# Builds the NPU's EXL3 operations (patch 0004, htp/exl3-ops.c) for the CPU, with the HVX intrinsics, the threads, the
# DMA and the HMX queue emulated, and a program that compares them with ggml-cpu's reference:
#   build.sh <patched llama.cpp tree> <its CPU build folder> <out folder>;  <out>/run model.gguf
# The transfers complete as late, as early, or as mixed as they may. SAN=-fsanitize=address checks the memory's bounds.
# LIBS says how ggml is linked when the default (shared libraries in <build>/bin) doesn't fit, e.g. a static MinGW
# build: LIBS="<build>/ggml/src/ggml.a <build>/ggml/src/ggml-cpu.a <build>/ggml/src/ggml-base.a -fopenmp".
# The kernels' unroll pragmas are taken out: emulated and unrolled they need gigabytes to compile.
set -eu
H=$1/ggml/src/ggml-hexagon/htp here=$(cd "$(dirname "$0")" && pwd) build=$(cd "$2" && pwd) out=$3
CC=${CC:-$(command -v clang || command -v gcc)}
CXX=${CXX:-$(command -v clang++ || command -v g++)}
# x86 without AVX: GCC (MinGW at least) spills the emulated 128-byte vectors to a stack it aligns to 16 bytes only, and
# the aligned AVX stores fault; SSE's 16-byte vectors fit. Slower, right.
case "$(uname -m)" in aarch64|arm64) arch="-march=armv8.2-a+fp16";; *) arch="-march=native -mno-avx";; esac
mkdir -p "$out/src"
cp "$H/exl3-ops.h" "$H/htp-ops.h" "$here"/*.h "$out/src/"
for h in hex-utils hmx-queue hmx-utils htp-ctx matmul-ops matmul-internal work-queue hvx-base HAP_farf; do
  echo '#include "emu_env.h"' > "$out/src/$h.h"
done
sed '/pragma clang loop unroll/d; s/__asm__ volatile("" ::: "memory");//' "$H/exl3-kernels.h" > "$out/src/exl3-kernels.h"
sed -e '/HMX_SET_BIAS/d; /syncht/d' -e 's/asm volatile(HMX_CLRACC_F16());/memset(emu_acc, 0, sizeof(emu_acc));/' \
  -e 's/asm volatile(HMX_LOAD_MPY_DEEP_F16.*"r"(\([a-z]*\) + d \* 16), "r"(\(.*\)));/(void) range; emu_mpy(\1 + d * 16, \2, (int) cnt);/' \
  -e 's/asm volatile(HMX_STORE_AFTER_F16.*/emu_store(out + c * 16, scales);/' "$H/exl3-ops.c" > "$out/src/exl3-ops.c"
libs=${LIBS:--L$build/bin -lggml -lggml-base -lggml-cpu -Wl,-rpath,$build/bin}
flags="${SAN:-} -g $arch -Wno-psabi -I$out/src -I$1/ggml/src -I$1/ggml/include"
"$CC" -O1 -D__HVX_ARCH__=81 $flags -c "$out/src/exl3-ops.c" -o "$out/exl3-ops.o"
"$CXX" -std=c++17 -O2 $flags "$here/run.cpp" "$out/exl3-ops.o" $libs -o "$out/run"
