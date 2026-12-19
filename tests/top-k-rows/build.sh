#!/bin/sh
# Builds and runs op_top_k_rows (htp/top-k-rows-ops.c, patch 0011) for the CPU against the CPU op it replaces:
#   build.sh <patched llama.cpp tree> <out folder>
# The kernel source is compiled as shipped, with stand-ins for the NPU runtime and its caches (stub/).
set -eu
H=$1/ggml/src/ggml-hexagon/htp here=$(cd "$(dirname "$0")" && pwd) out=$2
CC=${CC:-$(command -v clang || command -v gcc)}
mkdir -p "$out/src"
# the kernel and its header only, so that its other includes resolve to the stand-ins
cp "$H/top-k-rows-ops.c" "$H/top-k-rows-ops.h" "$out/src/"
"$CC" -O1 -std=c11 -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -I"$here/stub" -I"$out/src" "$here/run.c" -o "$out/run" -lm
"$out/run"
