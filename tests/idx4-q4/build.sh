#!/bin/sh
# Builds and runs the q4_0 row quantizers of the Hexagon SET_ROWS (htp/hvx-quant.h) for the CPU:
#   build.sh <patched llama.cpp tree> <out folder>
# The functions' text is cut out of hvx-quant.h at build time, so the test runs the shipped code.
set -eu
H=$1/ggml/src/ggml-hexagon/htp here=$(cd "$(dirname "$0")" && pwd) out=$2
CC=${CC:-$(command -v gcc || command -v clang)}
mkdir -p "$out"
awk '/^\/\/ q4_0 as quantize_row_q4_0_ref/ { on = 1 } /^static inline void hvx_dequantize_row_flat_q8_0_f32/ { on = 0 } on' \
    "$H/hvx-quant.h" | tr -d '\r' > "$out/q4_0.inc"
grep -q "hvx_quantize_row_q4_0_f32" "$out/q4_0.inc"
grep -q "hvx_quantize_row_q4_0_f16" "$out/q4_0.inc"
"$CC" -O1 -std=gnu11 -Wall -Wextra -Wno-unused-parameter -I"$out" "$here/run.c" -o "$out/run" -lm
"$out/run"
