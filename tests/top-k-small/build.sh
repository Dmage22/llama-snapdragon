#!/bin/sh
# build.sh <patched llama.cpp tree> <out folder> (patch 0016): cuts the NPU's top-k scan (top_k_scan, with
# hvx_pred_i32_to_bits, top_k_bit_lut and top_k_small_ok) out of htp/argsort-ops.c and checks it, for one row of
# n <= 256 and k <= 16 (the path patch 0016 gives a one-row TOP_K), against a stable sort, best first: every n from 1 to
# 256, k 1-16, distinct values, ties, infinities, NaN, signed zeros, sorted runs, and a poisoned tail past n.
set -eu
here=$(cd "$(dirname "$0")" && pwd) T=$1 out=$2
mkdir -p "$out"
S="$T/ggml/src/ggml-hexagon/htp/argsort-ops.c"
# a block from the line that starts it to the first line that is "}" or "};" at column 0
cut() { tr -d '\r' < "$S" | awk -v pat="$1" '$0 ~ pat { on = 1 } on { print } on && /^}/ { on = 0 }'; }
{
  cut '^static const uint32_t top_k_bit_lut'
  cut '^static inline uint32_t hvx_pred_i32_to_bits'
  cut '^static void top_k_scan'
  tr -d '\r' < "$S" | grep '^#define TOP_K_SMALL_MAX_'
  cut '^static inline bool top_k_small_ok'
} > "$out/scan.inc"
for f in top_k_bit_lut hvx_pred_i32_to_bits top_k_scan TOP_K_SMALL_MAX_K top_k_small_ok; do
  grep -q "$f" "$out/scan.inc" || { echo "build.sh: $f not found in $S"; exit 1; }
done
CC=${CC:-$(command -v gcc || command -v clang)}
"$CC" -O1 -std=c11 -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -Wno-unknown-pragmas -I"$out" \
  "$here/scan_test.c" -o "$out/scan_test" -lm
"$out/scan_test"
