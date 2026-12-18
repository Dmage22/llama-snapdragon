#!/bin/sh
# Builds and runs the K/V row gather of the Hexagon flash attention (fa_push_rows_tile, fa_rows_list, fa_pop_tile in
# htp/flash-attn-ops.c) for the CPU against a plain reference gather:
#   build.sh <patched llama.cpp tree> <out folder>
# The functions' text is cut out of the op's source at build time, so the test runs the shipped code.
set -eu
H=$1/ggml/src/ggml-hexagon/htp here=$(cd "$(dirname "$0")" && pwd) out=$2
CC=${CC:-$(command -v clang || command -v gcc)}
mkdir -p "$out"
awk '/^\/\/ Push one tensor.s gathered rows for a rows-mode block/ { on = 1 } /^static inline __attribute__\(\(always_inline\)\) void flash_attn_ext_f16_thread_impl/ { on = 0 } on' \
    "$H/flash-attn-ops.c" > "$out/rows_helpers.inc"
grep -q "fa_push_rows_tile(dma_queue" "$out/rows_helpers.inc"
grep -q "fa_rows_list(const struct htp_tensor" "$out/rows_helpers.inc"
# the three functions only: nothing of the kernel that follows them
[ "$(grep -c '^static inline' "$out/rows_helpers.inc")" = 3 ]
grep -q "fa_pop_tile(dma_queue" "$out/rows_helpers.inc"
"$CC" -O1 -std=c11 -Wall -Wextra -Wno-unused-parameter -I"$here" -I"$out" "$here/run.c" -o "$out/run"
"$out/run"
