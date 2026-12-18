#!/bin/sh
# Phone checks of the Hexagon FA row lists (GGML_HEXAGON_FA_ROWS=1), run in Termux on the phone:
#   phone-checks.sh <folder with llama-perplexity and test-backend-ops> <model.gguf> <text file> <out folder>
# 1. test-backend-ops -o FLASH_ATTN_EXT: the rows cases (decode, two lists, prompt groups of 8, other sizes) and
#    8 same-shape cases back to back with different lists. The last group catches a list read through stale cache
#    lines only if the buffers come back at the same addresses: GGML_HEXAGON_VERBOSE=1 logs each set-tensor's data
#    pointer, the "r" tensors' addresses are grepped out to show whether they did.
# 2. Decode, NPU against CPU, token by token: -b 1 -ub 1 makes every token its own one-token graph (the shape that
#    reuses the same list buffer every token), -c 2560 scores tokens 1,280 to 2,559, all past the 2,051-cell
#    budget so the lists drop cells. The CPU base comes from the same binary with the NPU off (--device none);
#    the NPU run with rows on, then with rows off as the control. A stale list shows as a larger KLD and a lower
#    same-top than the control, from the second token on.
set -u
BIN=$1 M=$2 F=$3 OUT=$4
mkdir -p "$OUT"
FLAGS="-np 1 --no-kv-unified -fa on -ctk q8_0 -ctv q8_0 -c 2560 -b 1 -ub 1 --chunks 1"

echo "== 1. test-backend-ops, flash attention with row lists"
GGML_HEXAGON_FA_ROWS=1 GGML_HEXAGON_VERBOSE=1 "$BIN/test-backend-ops" -o FLASH_ATTN_EXT -p "kpool" > "$OUT/tbo-rows.log" 2>&1
echo "exit $?"
grep -E "kpool.*(OK|FAIL|not supported)" "$OUT/tbo-rows.log" | sed 's/^ *//' | cut -c1-160
echo "addresses of the lists (same address across the seed cases = the staleness case is exercised):"
grep -E "set-tensor r :" "$OUT/tbo-rows.log" | sed 's/.*data \(0x[0-9a-f]*\).*/\1/' | sort | uniq -c

echo "== 2a. CPU base"
"$BIN/llama-perplexity" -m "$M" -f "$F" $FLAGS --device none --kl-divergence-base "$OUT/cpu.kld" > "$OUT/base.log" 2>&1
echo "exit $?"
for rows in 1 0; do
  echo "== 2b. NPU, GGML_HEXAGON_FA_ROWS=$rows"
  GGML_HEXAGON_FA_ROWS=$rows "$BIN/llama-perplexity" -m "$M" -f "$F" $FLAGS --kl-divergence-base "$OUT/cpu.kld" --kl-divergence \
    > "$OUT/npu-rows$rows.log" 2>&1
  echo "exit $?"
  grep -E "Mean    KLD|Same top|Mean PPL\(Q\)|Flash Attention over K/V rows" "$OUT/npu-rows$rows.log" | head -6
done
rm -f "$OUT/cpu.kld"
