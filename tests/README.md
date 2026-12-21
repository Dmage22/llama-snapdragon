# Tests of the patches

The patches in `patches/` change code that mostly runs only on the phone (the Hexagon NPU), but these
parts build and run anywhere:

- `moe/repack_test.cpp` (patch 0001): the Hexagon backend's CPU-side repack. For every tiled weight
  type, tiling experts one at a time by slice range, one expert as its own tensor (what the pre-tiled
  side file holds) and the in-place repack of a bank must give the bytes of tiling the whole bank at
  once, with nothing written past it. `htp-repack.cpp` builds alone, with a few ggml functions stubbed.
- `moe/io_test.cpp` (patch 0001): the MoE cache reader's helpers in `src/llama-moe-cache-io.h`: the
  direct-I/O pieces end at expert boundaries, the pre-tiled side file's header holds every entry, and
  a build of it checks and reserves its room, replaces a stale file and has its temporary file to
  itself.
- `moe/load_test.cpp` (patch 0001): the background loader of the prompts' layers
  (`src/llama-moe-cache-load.h`): the right bytes for layer after layer in two halves, unneeded reads
  dropped, nothing written after a cancel or the next start, and the fallback for a failed read. Clean
  under the address and thread sanitizers (`SANITIZE=-fsanitize=thread`; not on Termux, where the thread
  sanitizer crashes).
- `moe/place_test.cpp` (patch 0001): where the banks of the spare slots go (`src/llama-moe-cache-place.h`):
  against every placement of random blocks, and the phone's own sizes.
- `moe/predict_test.cpp` (patch 0014): the counts of `LLAMA_MOE_PREDICT` (`src/llama-moe-predict.h`): recall@8/12/16
  and miss-recall of a known prediction rank by rank, a prediction shorter than 16, the totals and the printed line, and
  random ones (a perfect prediction recalls all, recall grows with k). The graph side and the reads in `copy()` run
  only with the cache on a device: checked on the phone.
- `moe/prefetch_test.cpp` (patch 0015): the expert prefetch (`src/llama-moe-cache-prefetch.h`) and the slot
  reservations of the lru (`src/llama-moe-cache-lru.h`), driven as `copy()` drives them, with every slot the
  "device" reads checked byte for byte. The read threads: need() runs a job not started first, drop_pending() does
  not wait for a running read, failed reads with and without the fallback. The reservations: guesses selected
  (one waited for), read and not selected (a cold entry, first in line), still being read (pending until it ends,
  never handed out; cached when read whole, released when half of it was dropped or the expert was cached meanwhile),
  a run of wrong guesses recycling the same 3 slots, the current selection's slots never reserved, the spare group
  and drain(). A stress of 2 x 1,500 tokens with random picks, guesses, read times, failures and drains checks the
  invariants after every step, and with no guesses the lru plans bit for bit as before (`moe/lru_ref.h`, the lru of
  before the patch). Clean under the address, undefined and thread sanitizers (Raspberry Pi 5).
- `server/snapshots_test.py` (patch 0002): llama-server's snapshots and checkpoints on storage
  (`LLAMA_SERVER_SNAPSHOT_DIR`), against a CPU build of the patched llama-server and two tiny random
  hybrid MoE models (`test-llama-archs -a qwen35moe -o`, 8 MB each: recurrent layers, so checkpoints
  are made as with the phone's Qwen4) run with the phone's flags (`--cache-ram 0 --no-kv-unified`).
  Each case starts its own server on a fresh folder.

What none of them covers: anything on the NPU itself (the tiled writes, `set_tensor_pretiled`, the
device copy), the reader's threads and direct I/O against a real model, and the tiles file build.
Those are checked on the phone.

## Running them

The tree is upstream llama.cpp at the commit in `.github/workflows/build.yml` with both patches
applied in order:

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 50283ac0e2d0eb3ff3b7b12cbf24cb46ffad9abb
git apply ../llama-snapdragon/patches/0001-npu-moe-cache-and-random-mmap.patch
git apply ../llama-snapdragon/patches/0002-server-storage-snapshots.patch
```

The MoE cache tests alone (seconds, any Linux or Termux with a C++17 compiler):

```sh
sh ../llama-snapdragon/tests/run.sh .
```

With the snapshot tests too, after a CPU build (about 20 minutes on a Raspberry Pi 5):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=ON -DLLAMA_OPENSSL=OFF
cmake --build build --target llama-server test-llama-archs
sh ../llama-snapdragon/tests/run.sh . build/bin
```
- `ple-conv/ple_conv.c` (patch 0003): the PLE convolution in the old form and the new, against a plain loop.
  Build it against a llama.cpp build's `ggml-cpu` and `ggml-base` (or `ggml` with `-DHTP` to run on the NPU);
  `ple_conv [tokens] [sequences] [repeats]` prints the errors and times.
  `PLE_WEIGHTS=<dir>` takes the model's `ple_conv1d.bin` and `ple_norm_conv.bin` (raw tensors) instead of random ones.
- `exl3/` (patch 0004): `mktest.py` makes a small model (the one expert of `exl3-test`'s data, rolled to give others;
  with `--dense owner/name@branch`, layer 0's dense matrices and a slice of the output head of a Hugging Face EXL3
  model too) to convert with `convert_exl3_weights.py`; `mkref.py` (needs torch and exllamav3) writes ExLlamaV3's
  own outputs for the dense tensors. `llama-exl3-check -m exl3.gguf -x ref.bin` (the experts) and
  `-w <name> -x dense-ref/<name>.bin` then compare ggml's CPU reference, and the NPU if there is one, with them.
  `emu/build.sh` builds the NPU's operations for the CPU (x86 or arm64) with their threads, DMA and matrix unit
  emulated; `run exl3.gguf [experts|dense]` compares them with the reference under every order the transfers may
  complete in (`EMU_SPAD=0`: without the DDR scratch, so that the one-row paths fall back to VTCM). Since patch 0013
  it takes the shared expert's gate and up too, whose one-row units are cut into 2-8 slices whose sums meet in VTCM. It found the one mix-up of the expert pipeline's buffers before the code ever ran on a phone, and two
  of the dense path's: a ring item read after its slot had been recycled, and an output staging area reused while a
  DMA still read it. Convert the test model twice, plainly (gate and up as one `ffn_gate_up_exps`) and with
  `--separate-gate-up`: `run` takes whichever expert tensors a model has, and `llama-exl3-check -m fused.gguf -p
  separate.gguf` must find the two equal (difference 0).
- `fa-rows/build.sh` (patch 0005): the Hexagon flash attention's K/V row gather (`fa_push_rows_tile`,
  `fa_rows_list`, `fa_pop_tile`, cut out of `htp/flash-attn-ops.c` at build time) against a reference gather,
  on an emulated DMA queue that completes early, late or mixed and a model of the NPU's caches (scalar loads see
  what was last read until `hex_l2flush`): every list shape, row layout, head, ring fill. Removing the line drop
  fails 720 of the 735 cases. `paths.c` replays each kernel path's K/V queue traffic (HVX, HMX pipelined, HMX
  sequential; with a list and without) through the same helpers: every pop must hand back its block's tile and
  rows, and the queue must drain without being popped dry. The source before a3efe78 fails all 456 cases that
  pop a tile without a list; the sequential prefetch replayed as it was then fails the 180 list cases that
  prefetch, which `build.sh` requires. `prompt.c` replays a prompt ubatch through HMX's pipelined loop at the
  phone's sizes (Bc 768-2,048, lists of 18,432 built like qwen4exp's grouped ones, caches of 2,048-30,720 cells),
  on a ring that holds capacity - 1 and drops a push into a full ring, as the real one does: every pop its tile,
  nothing dropped. The source before patch 0008 fails 27 of its 960 cases. `decode.c` does the same for a decode
  token (a 2,304-entry list, Bc 768) at caches of 8K-96K cells with scattered or clustered picks, and prints the
  share of tiles copied in place and the ring's deepest fill at a 256 ring and the shipped one. The ring's size is
  read from `main.c` (`HTP_DMA_QUEUE_CAPACITY`, patch 0010; 256 before) and every test uses it.
- `idx4-q4/build.sh` (patch 0006): the NPU's q4_0 row quantizers (`hvx_quantize_row_q4_0_f32` / `_f16`, cut out
  of `htp/hvx-quant.h` at build time) with the intrinsics they use emulated, against ggml's `quantize_row_q4_0_ref`:
  2,000 rows (1, 3, 4, 7 and 8 blocks; f32 and f16; small, large, all-negative and all-zero blocks) must match
  byte for byte. A one-byte slip of the nibble packing fails 1,998 of them, and taking the positive value on a
  tie of +a and -a fails 10 (f16 rows, where ties happen).
- `fa-mask-scan/build.sh` (patch 0012): the masked flash attention's block skip (`fa_scan_mask_strip_hvx`,
  `fa_scan_active_blocks`, cut out of `htp/flash-attn-ops.c`) against a plain reference: the active blocks and tile
  masks for k-pool masks (2,051 live cells in groups of 4) over decode caches of 8K-92K cells with the HVX decode's
  64 KB scratch, prompt strips, and the HMX tile-mask path. In a git tree with 11c9547cc it also runs the scan
  before 0012, which reports every block active past 32,768 cells.
- `top-k-rows/build.sh` (patches 0011, 0017; needs 0017's kernel): the NPU's K/V row lists of a decode step
  (`op_top_k_rows`, `htp/top-k-rows-ops.c`, compiled as shipped with stand-ins for the runtime in `stub/`) against
  the CPU op it replaces (`ggml_compute_forward_top_k_rows`, n_group 1, transcribed): every entry of the I32 list
  and the F16 mask, each alone and both from one call (the fused pair, either first), with dead and out-of-range
  picks, the padded block's n_kv sentinel, tails out of range, strided score rows, several rows, one device or
  three, 1-7 worker threads (the jobs run one after another, the last first), blocks picked twice (the sort), more
  blocks than the bitmap takes, lists that end inside the picks' entries, up to -c 92160; 582 cases, plus the job
  counts and a scratch for two jobs. The caches are modelled on line-aligned buffers: an input read without dropping
  its lines sees stale bytes, an output not cleaned never reaches memory. 18 of 23 mutations fail it (leaving out
  the drop of the picks, the extra cells, the scores, either line of a block, the cleaning of either output, the
  duplicate check, the list's cut, the tail ...); the 5 that pass change only speed or redundant work.
- `top-k-small/build.sh` (patch 0016): the scan a one-row TOP_K of n <= 256, k <= 16 now runs on the NPU (`top_k_scan`
  with its helpers and the path's gate `top_k_small_ok`, cut out of `htp/argsort-ops.c`, the intrinsics emulated)
  against a stable sort, best first: every n from 1 to 256, k 1-16, distinct values, random logits, ties, infinities,
  NaN, signed zeros, ascending and descending rows, rows of only -inf and NaN, 55,664 cases, the row's tail past n
  poisoned and the output past k checked untouched. Ties go to the lower index, -inf after the finite values, NaN
  last. Inserting ties ahead of their equals fails 11,626 cases, dropping the tail mask 51,219, and skipping the
  scalar re-check against the running k-th 24,676.
- `fa-rows/phone-checks.sh` (patch 0005, on the phone): test-backend-ops' row-list cases, and decode token by
  token against the CPU (`-b 1 -ub 1 -c 2560`, KLD over 1,280 tokens past the cell budget), rows on and off.
  The test-backend-ops cases include lists through HMX's sequential loop (2 blocks; a mask per head) and the
  same shapes without a list (`rows=0`).
