#!/bin/sh
# Builds and runs the K/V row gather of the Hexagon flash attention (fa_push_rows_tile, fa_rows_list, fa_pop_tile in
# htp/flash-attn-ops.c) for the CPU:
#   build.sh <patched llama.cpp tree> <out folder>
# run.c: the gather against a plain reference gather. paths.c: each kernel path's K/V queue traffic (HVX, HMX pipelined,
# HMX sequential), with a list and without, and the sequential prefetch replayed as it was before lsd a3efe78 (which
# must fail). prompt.c: a prompt ubatch's lists through HMX's pipelined loop; decode.c: a decode token's at caches up to
# 96K cells, with the direct-copy share at a 256 ring and the shipped one. The functions' text is cut out of the op's
# source at build time, so the test runs the shipped code; the ring's size is read from main.c.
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
# the popper takes whether the tile came from a list since a3efe78
POP=
grep -q "fa_pop_tile(dma_queue \* dma_q, bool rows)" "$out/rows_helpers.inc" && POP=-DFA_POP_HAS_ROWS
# the kernels' ring: main.c's HTP_DMA_QUEUE_CAPACITY since patch 0010, 256 before
RING=$(sed -n 's/^#define HTP_DMA_QUEUE_CAPACITY *\([0-9]*\).*/\1/p' "$H/main.c")
RING=${RING:-256}
for t in run paths prompt decode; do
  "$CC" -O1 -std=c11 -Wall -Wextra -Wno-unused-parameter $POP -DRING_CAP=$RING -I"$here" -I"$out" "$here/$t.c" -o "$out/$t"
done
rc=0
"$out/run" || rc=1
"$out/paths" || rc=1
"$out/prompt" || rc=1
"$out/decode" || rc=1
if "$out/paths" legacy-seq > "$out/legacy-seq.txt"; then
  echo "FAILED: the pre-a3efe78 sequential prefetch was not caught"; rc=1
else
  echo "caught: $(tail -1 "$out/legacy-seq.txt")"
fi
exit $rc
