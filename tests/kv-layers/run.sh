#!/usr/bin/env bash
# run.sh: which half of the attention layers bears a 4-bit K/V? PC, CPU only (BuBuDuDu-Chat docs/PHONE-NPU.md has the results).
# Started by start.ps1 so that it outlives the session. Everything goes to $O; status.txt says where it is; the last line is
# "ALL DONE" or "FAILED: ...". Run again after a failure and it goes on from what is finished. No GPU, no network, nothing stopped.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
X=${X:-/c/Users/dnnle/exl3-npu}
MD=${MD:-/d/models/Qwen4-35B-A3B-EXL3-experts}
O=${O:-$X/test/kvlayers}
SRC=$X/wt-kvlayers; B=$X/build-kvlayers
T=${T:-16}
export PATH=/c/Users/dnnle/scoop/apps/mingw-winlibs/current/bin:/c/Users/dnnle/scoop/shims:$PATH
export CUDA_VISIBLE_DEVICES=
unset LLAMA_KV_LAYER_TYPES LLAMA_KLD_DUMP
mkdir -p "$O" || exit 1
say() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$O/status.txt"; }
die() { say "FAILED: $*"; exit 1; }
if ! mkdir "$O/lock" 2>/dev/null; then echo "already running, or a run was killed: remove $O/lock if not"; exit 1; fi
trap 'rmdir "$O/lock" 2>/dev/null' EXIT
[ -f "$O/status.txt" ] && mv "$O/status.txt" "$O/status-$(date +%m%d-%H%M%S).txt"
say "START"

# 1. what it needs
W=$X/data/wikitext/wikitext-2-raw/wiki.test.raw; [ -s "$W" ] || die "no $W"
M=
for f in "$MD"/*tdskel-q6k-orig-00001-of-00002.gguf "$MD"/*dense6-embx-00001-of-00002.gguf "$MD"/*dense6-embx-q8-00001-of-00002.gguf; do
  [ -s "$f" ] && [ -s "${f%-00001-of-00002.gguf}-00002-of-00002.gguf" ] && { M=$f; break; }
done
[ -n "$M" ] || die "no model with both parts in $MD"
say "model $(basename "$M")"
free=$(df -k "$O" | awk 'NR==2 {print int($4/1048576)}')
[ "$free" -ge 25 ] || die "only $free GB free for $O, 25 needed"
say "$free GB free"

# 2. the build: the rebased tree (0001-0019) + the test patch, configured as the newest CPU build here
if [ ! -f "$O/built.ok" ]; then
  if [ ! -d "$SRC" ]; then
    git -C "$X/llama.cpp" rev-parse -q --verify rebase-stack2 > /dev/null || die "no branch rebase-stack2 in $X/llama.cpp"
    git -C "$X/llama.cpp" -c core.autocrlf=false worktree add --detach "$SRC" rebase-stack2 > "$O/build.log" 2>&1 || die "worktree (build.log)"
    git -C "$SRC" -c core.autocrlf=false apply --whitespace=nowarn "$HERE/kv-layer-types.patch" >> "$O/build.log" 2>&1 || die "patch (build.log)"
  fi
  grep -q LLAMA_KV_LAYER_TYPES "$SRC/src/llama-kv-cache.cpp" || die "the patch is not in $SRC"
  C=$(ls -t "$X"/build*/CMakeCache.txt "$X"/*/build*/CMakeCache.txt 2>/dev/null | while read -r c; do
        grep -qi 'mingw' "$c" && ! grep -q '^GGML_CUDA:BOOL=ON' "$c" && ! grep -qi 'kvlayers' "$c" && { echo "$c"; break; }; done)
  [ -n "$C" ] || die "no earlier MinGW CPU build to copy the settings of"
  say "settings from $C"
  val() { grep -m1 "^$1:" "$C" | cut -d= -f2- | tr -d '\r'; }
  CM=$(val CMAKE_COMMAND); [ -n "$CM" ] && CM=$(cygpath -u "$CM" 2>/dev/null || echo "$CM"); [ -x "$CM" ] || CM=$(command -v cmake) || die "no cmake"
  args=()
  while IFS= read -r l; do args+=("-D$l"); done < <(tr -d '\r' < "$C" | grep -E '^(GGML|LLAMA)_[A-Z0-9_]+:(BOOL|STRING)=.|^BUILD_SHARED_LIBS:BOOL=' | grep -v -E '^LLAMA_BUILD_(TESTS|UI|WEBUI)|COMMIT|BUILD_NUMBER|_VERSION')
  for k in CMAKE_C_COMPILER CMAKE_CXX_COMPILER CMAKE_MAKE_PROGRAM; do v=$(val $k); [ -n "$v" ] && args+=("-D$k=$v"); done
  for k in CMAKE_C_FLAGS CMAKE_EXE_LINKER_FLAGS CMAKE_SHARED_LINKER_FLAGS; do v=$(val $k); [ -n "$v" ] && args+=("-D$k=$v"); done
  # cpp-httplib needs CreateFile2 (Windows 8 or later), and nothing in the source tree says which Windows
  xf=$(val CMAKE_CXX_FLAGS); case $xf in *_WIN32_WINNT*) ;; *) xf="$xf -D_WIN32_WINNT=0x0A00";; esac; args+=("-DCMAKE_CXX_FLAGS=$xf")
  say "C++ flags: $xf"
  "$CM" -S "$(cygpath -m "$SRC" 2>/dev/null || echo "$SRC")" -B "$(cygpath -m "$B" 2>/dev/null || echo "$B")" -G "$(val CMAKE_GENERATOR)" "${args[@]}" \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF >> "$O/build.log" 2>&1 || die "configure (build.log)"
  say "building"
  "$CM" --build "$(cygpath -m "$B" 2>/dev/null || echo "$B")" --target llama-perplexity -j "$T" >> "$O/build.log" 2>&1 || die "build (build.log)"
  touch "$O/built.ok"; say "built"
fi
P=$(ls "$B"/bin/llama-perplexity.exe "$B"/bin/llama-perplexity 2>/dev/null | head -1); [ -n "$P" ] || die "no llama-perplexity in $B/bin"
if [ "$("$P" --help 2>&1 | grep -c -e '--cache-type-k-idx')" = 0 ]; then "$P" --help > "$O/help.log" 2>&1; die "llama-perplexity does not start, or has no -ctki (help.log)"; fi

# 3. one run: <name> <context> <chunks> <base file> <K/V of all layers> <per-layer types or ->
one() {
  local n=$1 c=$2 ch=$3 base=$4 kv=$5 lt=$6 t0; [ -f "$O/$n.ok" ] && { say "$n: done before"; return 0; }
  t0=$(date +%s); say "$n: running"
  local a=(-m "$M" -c "$c" --chunks "$ch" -fa on -t "$T" -ngl 0 -ctk "$kv" -ctv "$kv" --kl-divergence-base "$base")
  if [ "$kv" = f16 ]; then a+=(-f "$W" -ctki f16); else a+=(--kl-divergence -ctki q4_0); fi
  ( [ "$lt" != - ] && export LLAMA_KV_LAYER_TYPES="$lt"; [ "$kv" != f16 ] && export LLAMA_KLD_DUMP="$O/$n.f32"
    "$P" "${a[@]}" ) > "$O/$n.log" 2>&1 || die "$n ended with an error ($n.log)"
  if [ "$kv" = f16 ]; then grep -aq 'Final estimate' "$O/$n.log" || die "$n: no result ($n.log)"
  else grep -aq 'Mean *KLD' "$O/$n.log" && [ -s "$O/$n.f32" ] || die "$n: no result ($n.log)"; fi
  if [ "$lt" != - ]; then [ "$(grep -a -c 'KVLAYER' "$O/$n.log")" -ge 10 ] || die "$n: the per-layer types were not used ($n.log)"; fi
  touch "$O/$n.ok"; say "$n: ok, $(( $(date +%s) - t0 )) s"
}
kld() { grep -a -m1 'Mean *KLD' "$O/$1.log" | sed 's/.*KLD[^0-9-]*//' | awk '{print $1}'; }

# 4. a short check first: 4-bit set per layer must give exactly what 4-bit set for all gives, and differ from 8-bit
one check-base 2560 1 "$O/check.bin" f16 -
one check-q8   2560 1 "$O/check.bin" q8_0 -
one check-q4   2560 1 "$O/check.bin" q4_0 -
one check-env  2560 1 "$O/check.bin" q8_0 0-99:q4_0/q4_0
say "check: mean KLD q8 $(kld check-q8), q4 $(kld check-q4), q4 set per layer $(kld check-env)"
cmp -s "$O/check-q4.f32" "$O/check-env.f32" && say "check: per-layer 4-bit is identical to 4-bit for all" || {
  cmp -s "$O/check-q8.f32" "$O/check-env.f32" && die "the per-layer types change nothing"; say "check: NOTE per-layer 4-bit is close to, not identical to, 4-bit for all"; }
say "CHECK PASSED, the six long runs start"

# 5. the six runs, 4 x 16K tokens
one base      16384 4 "$O/base.bin" f16 -
one q8        16384 4 "$O/base.bin" q8_0 -
one first4    16384 4 "$O/base.bin" q8_0 3-19:q4_0/q4_0
one last4     16384 4 "$O/base.bin" q8_0 23-39:q4_0/q4_0
one k4        16384 4 "$O/base.bin" q8_0 0-99:q4_0/q8_0
one v4        16384 4 "$O/base.bin" q8_0 0-99:q8_0/q4_0

# 6. the numbers
PY=; for p in python python3 py; do "$p" -c 'import struct' > /dev/null 2>&1 && { PY=$p; break; }; done
[ -n "$PY" ] || die "no python for the summary; the runs themselves are complete"
{ echo "model $(basename "$M"), 4 x 16384 tokens of wikitext-2, base f16/f16, indexer q4_0, -t $T"
  for n in base q8 first4 last4 k4 v4; do echo "$n: $(grep -a -E 'Final estimate|Mean *PPL\(Q\) |Mean PPL\(Q\)[^/]*:|Same top p' "$O/$n.log" | tr -s ' ' | tr '\n\r' '| ')"; done
  (cd "$O" && "$PY" -I "$(cygpath -m "$HERE" 2>/dev/null || echo "$HERE")/summary.py" 4 q8 first4 last4 k4 v4)
  for n in first4 last4 k4 v4; do echo "$n: $(grep -a -o 'KVLAYER.*' "$O/$n.log" | sort -u | tr -s ' ' | tr '\n\r' '; ')"; done
} > "$O/RESULT.txt" 2>&1 || die "summary (RESULT.txt); the runs themselves are complete"
say "ALL DONE"
