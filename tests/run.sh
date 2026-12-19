#!/bin/sh
# Runs the tests of the patches (see tests/README.md). Usage:
#   tests/run.sh <llama.cpp tree with the patches applied> [<folder with a CPU build's llama-server and test-llama-archs>]
# The MoE cache tests build alone (a C++17 compiler, Linux or Termux); the snapshot tests need the CPU build.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
L=$(cd "$1" && pwd)
BIN=${2:-}
out=$(mktemp -d "${TMPDIR:-/tmp}/llama-snapdragon-tests.XXXX")
CXX=${CXX:-$(command -v g++ || command -v clang++)}
fails=0

if [ -f "$here/moe/repack_test.cpp" ]; then
  echo "== MoE cache: repack by slice range"
  "$CXX" -std=c++17 -O1 -pthread -I"$L/ggml/include" -I"$L/ggml/src" -I"$L/ggml/src/ggml-hexagon" \
    "$L/ggml/src/ggml-hexagon/htp-repack.cpp" "$here/moe/repack_test.cpp" -o "$out/repack_test"
  "$out/repack_test" || fails=$((fails + 1))
fi

if [ -f "$here/moe/io_test.cpp" ]; then
  echo "== MoE cache: reader pieces, tiles header, tiles file"
  "$CXX" -std=c++17 -O1 -I"$L/src" "$here/moe/io_test.cpp" -o "$out/io_test"
  "$out/io_test" "$out" || fails=$((fails + 1))
fi

if [ -f "$here/moe/load_test.cpp" ]; then
  echo "== MoE cache: background loader of the large batches"
  "$CXX" -std=c++17 -O1 -g -pthread ${SANITIZE:-} -I"$L/src" "$here/moe/load_test.cpp" -o "$out/load_test"
  "$out/load_test" "$out" || fails=$((fails + 1))
fi

if [ -f "$here/moe/place_test.cpp" ]; then
  echo "== MoE cache: placement of the spare slots"
  "$CXX" -std=c++17 -O1 ${SANITIZE:-} -I"$L/src" "$here/moe/place_test.cpp" -o "$out/place_test"
  "$out/place_test" || fails=$((fails + 1))
fi

if [ -f "$here/moe/predict_test.cpp" ]; then
  echo "== MoE cache: the counts of the next-layer predictions (patch 0014)"
  "$CXX" -std=c++17 -O1 ${SANITIZE:-} -I"$L/src" "$here/moe/predict_test.cpp" -o "$out/predict_test"
  "$out/predict_test" || fails=$((fails + 1))
fi

if [ -f "$here/moe/prefetch_test.cpp" ]; then
  echo "== MoE cache: the expert prefetch and the slot reservations (patch 0015)"
  "$CXX" -std=c++17 -O1 -g -pthread ${SANITIZE:-} -I"$L/src" -I"$L/ggml/include" "$here/moe/prefetch_test.cpp" -o "$out/prefetch_test"
  "$out/prefetch_test" "$out" || fails=$((fails + 1))
fi

if [ -n "$BIN" ]; then
  echo "== llama-server: snapshots and checkpoints on storage"
  BIN=$(cd "$BIN" && pwd)
  # two tiny random hybrid (recurrent + attention) MoE models of the same shapes, other weights
  (cd "$out" && LD_LIBRARY_PATH="$BIN" "$BIN/test-llama-archs" -a qwen35moe -s 1 -o . >/dev/null && mv qwen35moe-moe.gguf a.gguf &&
    LD_LIBRARY_PATH="$BIN" "$BIN/test-llama-archs" -a qwen35moe -s 2 -o . >/dev/null && mv qwen35moe-moe.gguf b.gguf)
  python3 "$here/server/snapshots_test.py" "$BIN" "$out/a.gguf" "$out/b.gguf" "$out/server" || fails=$((fails + 1))
fi

if [ -f "$here/fa-rows/build.sh" ]; then
  echo "== NPU flash attention: the K/V row gather (patch 0005)"
  CC="${CC:-$(command -v gcc || command -v clang)}" sh "$here/fa-rows/build.sh" "$L" "$out/fa-rows" || fails=$((fails + 1))
fi

if [ -f "$here/idx4-q4/build.sh" ]; then
  echo "== NPU SET_ROWS into q4_0: the row quantizers (patch 0006)"
  CC="${CC:-$(command -v gcc || command -v clang)}" sh "$here/idx4-q4/build.sh" "$L" "$out/idx4-q4" || fails=$((fails + 1))
fi

if [ -f "$here/fa-mask-scan/build.sh" ]; then
  echo "== NPU flash attention: the mask scan's block skip (patch 0012)"
  CC="${CC:-$(command -v gcc || command -v clang)}" sh "$here/fa-mask-scan/build.sh" "$L" "$out/fa-mask-scan" || fails=$((fails + 1))
fi

if [ -f "$here/top-k-rows/build.sh" ]; then
  echo "== NPU K/V row lists of a decode step (patches 0011, 0017)"
  CC="${CC:-$(command -v gcc || command -v clang)}" sh "$here/top-k-rows/build.sh" "$L" "$out/top-k-rows" || fails=$((fails + 1))
fi

if [ -f "$here/top-k-small/build.sh" ]; then
  echo "== NPU top-k of one short row: the scan (patch 0016)"
  CC="${CC:-$(command -v gcc || command -v clang)}" sh "$here/top-k-small/build.sh" "$L" "$out/top-k-small" || fails=$((fails + 1))
fi

rm -rf "$out"

echo "$fails test programs failed"
exit "$fails"
