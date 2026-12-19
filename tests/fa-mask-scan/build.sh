#!/bin/sh
# build.sh <patched llama.cpp tree> <out folder> (patch 0012): cuts the flash attention's mask scan
# (fa_scan_mask_strip_hvx, fa_scan_active_blocks) out of htp/flash-attn-ops.c and checks its active-block lists and
# tile masks against a plain reference (scan_test.c), for k-pool masks over decode caches of 8K-92K cells, prompt
# strips and the tile-mask path. In a git tree that has 11c9547cc, the scan before 0012 is run too, for comparison:
# it marks every block active once a mask row outgrows the 64 KB scratch (past 32,768 cells).
set -eu
here=$(cd "$(dirname "$0")" && pwd) T=$1 out=$2
mkdir -p "$out/new"
cut() { awk '/^static __attribute__\(\(noinline\)\) void fa_scan_mask_strip_hvx\(/ { on = 1 } /^#if __HVX_ARCH__ >= 81/ { on = 0 } on' | tr -d '\r'; }
cut < "$T/ggml/src/ggml-hexagon/htp/flash-attn-ops.c" > "$out/new/scan.inc"
grep -q fa_scan_active_blocks "$out/new/scan.inc"
CC=${CC:-$(command -v clang || command -v gcc)}
F="-O1 -std=c11 -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -Wno-unknown-pragmas -Wno-sign-compare"
"$CC" $F -I"$out/new" "$here/scan_test.c" -o "$out/new/scan_test"
if git -C "$T" cat-file -e 11c9547cc 2>/dev/null; then
  mkdir -p "$out/old"
  git -C "$T" show 11c9547cc:ggml/src/ggml-hexagon/htp/flash-attn-ops.c | cut > "$out/old/scan.inc"
  "$CC" $F -DOLD -I"$out/old" "$here/scan_test.c" -o "$out/old/scan_test"
  echo "== before 0012 (11c9547cc)"; "$out/old/scan_test" | tail -3
fi
"$out/new/scan_test"
