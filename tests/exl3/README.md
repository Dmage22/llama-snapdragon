# EXL3 decode test on the NPU (patch 0003)

Can the Hexagon decode ExLlamaV3's EXL3 weights fast enough to be worth a loader? EXL3
(turboderp-org/exllamav3, MIT) is a trellis-coded format with better quality at 2–3.5 bits than the
GGUF quants the NPU accepts, so an expert of Qwen4-35B-A3B would shrink from 1.75 MiB (IQ4_XS gate/up,
Q4_K down) to 1.14 MiB at 3.17 bpw or 0.95 MiB at 2.65 bpw: more experts in the cache, less to read
from storage. The catch is the decoding: every weight is a 16-bit window of a packed bit ring times a
constant, with the value in the byte sum of the product (the `mul1` codebook, ExLlamaV3 ≥ 1.6.9). This
measures that work on the NPU before anything is built around it.

What is here:

- `hf_locate.py`, `hf_fetch.py`: find and fetch layer 0 expert 0 of
  `turboderp/Qwen4-35B-A3B-exl3` (branch `3.17bpw_h4_ng8`) by byte range, about 1.2 MB; no model
  download.
- `gen_vectors.py` (PC with ExLlamaV3 and CUDA): decodes those three matrices and random tiles at every
  rate 1–8 (and 1.5, 2.5, 3.5) with a NumPy port of ExLlamaV3's decoder, runs ExLlamaV3's own GPU
  `reconstruct` on the same data and checks both agree bit for bit; then writes `exl3-vectors.bin` with
  the packed tiles, a random int8 activation vector, the expected integer byte sums of every weight and
  the exact integer GEMV `acc[n] = sum_k x[k] * sum[k][n]`.
- `exl3_check.c` (any C compiler): against the vectors, checks the reference code the NPU kernels are
  built on, `ggml/src/ggml-hexagon/htp/exl3-ref.h`: the scalar decoder, the lane-parallel layout the HVX
  kernels read (32 column tiles side by side, so that one vector load is word w of 32 tiles and the
  per-position word indices and shifts are scalars) and plain-C emulations of the two HVX kernels.
- Patch 0003 adds to the DSP library a FastRPC method of its own, `htp_iface_exl3_test` (outside the
  op queue; `exl3-test.c`): mode 0 decodes every weight with HVX, mode 1 is the fused decode + int8
  GEMV (one `vrmpy` multiplies the four product bytes by x and adds them, so byte sum and dot product
  are one instruction), mode 2 is the scalar reference on the DSP for comparison; 1–8 threads, timed
  with the DSP's timer and cycle counter. The Android tool `exl3-npu-test` opens the DSP like the
  backend does, runs every case and mode, compares every value with the vectors and prints
  microseconds per run, G weights/s and the DSP clock it saw. Nothing in the inference path changes.

- The unrolled kernel (`htp/exl3-fast.h`, rates 2-5 bits; modes 3 and 4 of the tool): one shift, one
  `vmpyie` and one `vrmpyacc` per 32 weights, every index and shift a compile-time constant. Mode 3 is
  mode 1's work with it; mode 4 runs 24 copies of the matrix from DDR, as a layer's experts are, where
  modes 0-3 read one matrix that stays in the L2 cache. `exl3_fastcheck.c` runs the same kernel source
  on any CPU (`hvx-emu/` stands in for the HVX intrinsics) against the vectors:
  `clang -O1 -I hvx-emu -I <llama.cpp>/ggml/src/ggml-hexagon/htp exl3_fastcheck.c -o f && ./f exl3-vectors.bin`.

## Running

PC, once (needs the tabbyAPI venv or any Python with `exllamav3` ≥ 1.7 and CUDA):

```sh
python hf_locate.py 3.17bpw_h4_ng8 expert0.json
python hf_fetch.py expert0.json expert0
python gen_vectors.py expert0 exl3-vectors.bin
cc -O2 -Wall -Werror -I <llama.cpp>/ggml/src/ggml-hexagon/htp exl3_check.c -o exl3_check && ./exl3_check exl3-vectors.bin
```

`tests/run.sh` runs `exl3_check` too when `EXL3_VECTORS=<path>` is set.

Phone (Termux), with a build of this branch installed as in the top-level README and the vectors
file next to it:

```sh
LD_LIBRARY_PATH=$B/lib ADSP_LIBRARY_PATH=$B/lib $B/bin/exl3-npu-test exl3-vectors.bin -o exl3-results.tsv --cpu
```

Options: `-c <case>`, `-m 0,1,2` (modes, also 3 and 4), `-t 1,4` (DSP threads), `-n 24` (copies in mode 4), `-r <repeats>`, `-p 0` (leave the
DSP clocks alone instead of the backend's burst vote), `--cpu` (time the scalar decoder on the phone's
CPU too).

## Reading the numbers

The decision figure is mode 1 (fused GEMV) in G weights/s. One token of Qwen4-35B-A3B runs 8 experts ×
40 layers × 3 matrices ≈ 1.0 G weights. The backend's own expert matmul takes 12.6 ms for them on the
Fold 8, and the smaller experts would save an estimated ~35 ms of storage reads, so the fused GEMV
pays from about 21 G weights/s (48 ms). Mode 0 shows the raw decode rate, mode 2 how much HVX buys over the scalar unit. The
MHz column is the thread's cycles over the DSP timer, that is the clock the test actually got.

Status: PC checks pass for all 14 cases (3 real matrices, 11 random rates). Phone (Galaxy Z Fold 8,
2026-12-15): all values correct, fused GEMV 2.5 G weights/s on one thread, 12.6 on six; the numbers and
what they mean are in `docs/galaxy-z-fold8.md`. Known small things: `exl3-npu-test.cpp` has an unused
variable `tb` (a warning in the build log); the fused GEMV's work units (column groups × kt slices)
don't always divide over the threads (down_proj on 6 threads).
