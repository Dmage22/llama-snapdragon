# Results: Galaxy Z Fold 8

These notes come from Termux on a Galaxy Z Fold 8 (`SM-F971U`), measured 2026-10-27 to 2026-10-30.
The phone has a Snapdragon 8 Elite Gen 5 (`SM8850`), an Adreno 840 GPU, and a Hexagon NPU (HTP
arch **v81**). It runs Samsung's Android 16 firmware and is **not rooted**.

The model was NVIDIA Nemotron-3.5-Bolt-E4B, a Gemma-4-E4B finetune (`gemma4` architecture), in
**Q4_0**: `prithivMLmods/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF`,
`NVIDIA-Nemotron-3.5-Bolt-E4B.Q4_0.gguf`, 5,185,934,336 bytes.

## NPU (`HTP0`): works

Samsung's firmware accepts unsigned DSP code: there was no `createUnsignedPD` refusal, and the
output is correct with HMX on. The setup is in the [README](../README.md): the build's own `lib/`
holds the copied vendor libraries, and `/vendor/lib64` is never on the path.

`llama-bench`, pp512 / tg128, 3 reps, `-dev HTP0 -ngl 99`, llama.cpp @ 7ac5727d, toolchain v0.8:

| `GGML_HEXAGON_POWER_MODE` | pp512 t/s | tg128 t/s |
|---|---|---|
| **burst** | **1354.4 ± 13.2** | **19.57 ± 0.04** |
| sustained_high_performance | 1150.2 ± 3.6 | 16.05 ± 0.21 |
| balanced | 974.6 ± 5.7 | 13.32 ± 0.10 |

For comparison, Qualcomm's GenieX demo app runs the same Q4_0 at 12–13 t/s on this phone.

`llama-server` (burst, `-c 4096 --jinja`):

- It loads in about 7 s and streams at 18.6 t/s.
- The prompt cache works: a second turn of the same conversation reads only its new tokens.
- Peak RSS (VmHWM) was 2.11 GB, but the real cost is larger: MemAvailable drops by about 5–6 GB
  during the load. About 2.76 GB of weights sit in the NPU's buffers, which no process's RSS counts.
  Another 2.73 GB stay on the CPU side as memory-mapped per-layer embeddings, which the system can
  drop and read again.

KV cache:

- f16 costs 16 KB per token: 1,024 MB at 64K, 512 MB at 32K. That works out because only 4 of the
  model's 42 layers keep a full-length cache.
- `-ctk q8_0 -ctv q8_0 -fa on` works and runs at the same speed as f16, using about 544 MB at 64K.
- q5_0 and q4_0 KV abort at load, because the Hexagon backend can't run SET_ROWS into those types.
- The model's trained context is 64K (`gemma4.context_length` 65536).

**Memory is the real limit.** About 5.3 GB was available with nothing else running, so with this
model loaded and another heavy process beside it, Android's low-memory killer took Termux.

### Quants with NPU kernels

`libggml-htp-v81.so` (read from GenieX's build, which uses the same upstream kernels) has kernels for
**Q4_0, Q4_1, Q8_0, IQ4_NL, MXFP4, Q5_K, Q6_K, Q3_K, Q2_K**, plus f16 and f32. It has none for
**Q4_K, Q5_0/Q5_1, IQ3_XXS or any IQ2**. So unsloth's `UD-Q*_K_XL` files, which are mostly Q4_K, fit
the NPU badly. Requantize to Q4_0, or use IQ4_NL or MXFP4.

## GPU (`GPUOpenCL`): doesn't work here

`ggml_opencl: platform IDs not available`, so `GPUOpenCL` never shows up as a device. Android 16's
linker namespace won't let Termux load `/vendor/lib64/libOpenCL.so` (with `LD_PRELOAD` it fails as
`not accessible for the namespace`). Copying the vendor libraries into Termux crashed with a
segfault, and the `libOpenCL.so` this README copies into `lib/` still finds no platform. On Android 15 the same approach worked
([discussion #23736](https://github.com/ggml-org/llama.cpp/discussions/23736)).

Vulkan (a separate build with `-DGGML_VULKAN=ON`) runs, but gemma4 output on Adreno is garbage, even
with `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1`. Setting `GGML_VK_DISABLE_F16=1` crashes the loader.

## CPU

- 19.8 t/s pp512 on 6 threads with this build and the same model. The CPU also runs hot and draws a
  lot of power; the NPU is the backend worth using.
- Termux's own `llama-cpp` package (0.7.0) targets the baseline ARM architecture: its
  `libggml-cpu.so` has no `sdot`/`smmla` instructions. On a Q3_K_XL model it was 4–5× slower than a
  source build with `-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+i8mm+bf16+fp16`.
  `-mcpu=native` reports "generic" on this SoC, so you have to name the architecture yourself.
- Samsung keeps Termux on 4 cores (the `moderate` cpuset) while it's in the background and gives it
  all 8 while it's on screen. 6 threads generated faster than 8.

## EXL3 decode on the NPU (2026-12-15, patch 0003, release `exl3-npu-test`)

Could ExLlamaV3's EXL3 format (QTIP-style trellis, `mul1` codebook) replace the GGUF experts of the
streamed MoE model? Its experts are smaller (Qwen4-35B-A3B: 1.14 MiB at 3.17 bpw, 0.95 at 2.65,
against 1.75 MiB IQ4_XS/Q4_K), but every weight has to be decoded: a 16-bit window of a bit ring times a
constant, the value in the product's byte sum. `exl3-npu-test` (`tests/exl3/README.md`) measured that
on this phone, in a FastRPC call of its own, with the backend's burst power vote. Every value was
correct: 14 cases (layer 0 expert 0 of `turboderp/Qwen4-35B-A3B-exl3` at 3.17 bpw, and random tiles at
every rate 1–8, 1.5, 2.5, 3.5), three modes, 1/2/4/6 threads, 0 failures. The DSP reported 10
hardware threads, 8 HVX units, 8 MiB VTCM, and ran at 2.06–2.11 GHz on one thread, 1.8–2.0 on six.

One 2048 × 512 expert matrix (1,048,576 weights, 384 KiB packed), G weights/s:

| mode | 1 thread | 2 | 4 | 6 |
|---|---|---|---|---|
| HVX decode to byte sums | 3.37 (311 µs) | 6.65 | 12.6 | 17.1 (61 µs) |
| HVX decode fused with int8 GEMV | 2.50 (419 µs) | 4.90 | 9.05 | 12.6 (83 µs) |
| scalar C on the DSP | 0.10 (10.1 ms) | 0.20 | 0.35 | 0.48 |
| scalar C on one CPU core | 0.12 (8.5 ms) | | | |

The rate makes no difference (the same work per weight at 1 and 8 bits). The `down_proj` matrix
(512 × 2048) ran the fused GEMV at 9.2 G/s on 6 threads: its 8 work units don't divide over 6 threads.

What it means for the streamed model: a token runs 8 experts × 40 layers × 3 matrices ≈ 1.0 G weights,
so this first kernel would spend about 90 ms per token on 6 threads decoding and multiplying. (This
page first said 48 layers and 108 ms.) The backend's own expert matmul, measured the same day with
its op profiler (`GGML_HEXAGON_PROFILE=1 … -v`) in llama-server, takes **12.6 ms per token**: gate+up
(IQ4_XS, one fused op a layer) 191 µs, 88 G weights/s; down (Q4_K) 124 µs, 68 G weights/s; 8 threads.
Gate+up waits for memory most of the time (its threads compute 25 % of it, at ~47 GB/s).

Smaller experts also save storage reads: an estimated ~35 ms per token at 3.17 bpw, from the cache's
measured hit rates. So the fused kernel breaks even near 48 ms per token, about 2× faster than this
version, before the format's Hadamard transforms and scales, which this test leaves out. The kernel
is a first version: 0.83 cycles per weight on one thread where the instruction count allows roughly
0.2 (it reads two vectors and does five vector ops per 32 weights, with table lookups, a branch and one
accumulator chain per column in between). Unrolling the positions, hoisting the shared word loads and
keeping several accumulators in flight are the next steps if the format is pursued. Q3_K experts
(3.44 bpw), which the backend already runs, promise a similar saving without a new kernel, at some quality.

### The unrolled kernel (2026-12-15, release `exl3-npu-test2`)

`htp/exl3-fast.h` does the same work with one shift, one `vmpyie` and one `vrmpyacc` per 32 weights, every index
and shift a compile-time constant (~480 packets per 8,192 weights). All values correct: the three real
matrices and the rates 2, 2.5, 3, 3.5, 4, 5. The same 2048 × 512 matrix at 3 bits, G weights/s:

| | 1 thread | 4 | 6 | 8 |
|---|---|---|---|---|
| first kernel, one matrix in L2 | 2.45 | 9.5 | 12.6 | 14.9 |
| **unrolled, one matrix in L2** | **12.9** | 43.7 | 57.3 | 65.1 |
| **unrolled, 24 matrices (9.2 MB), prefetched** | **18.4** | 65.3 | 87.0 | **96.4** |

(One matrix takes 16 µs on 8 threads, so starting them weighs on that row.) `down_proj`, 24 matrices:
17.8 on one thread, 93.6 on six, 88.4 on eight. So a token's 1.0 G expert weights take **~10.7 ms** at 3 bits,
where the backend's own expert matmul takes 12.6 ms for IQ4_XS/Q4_K. Not measured: 3.5 and 4 bits from memory (more
to read; in L2 they run as fast as 3 bits), more data than the SoC's shared cache could hold, the
Hadamard transforms, and several tokens at once (prompts).

### Complete experts and batches (2026-12-15, release `exl3-npu-test4`)

`htp/exl3-expert.h`: gate, up, SiLU and down with ExLlamaV3's scales and 128-point Hadamard transforms, checked on a
CPU against ExLlamaV3's own scalar functions (`tests/exl3/expert/README.md`) and on the NPU against the CPU, for
layer 0 expert 0 of three quants of `turboderp/Qwen4-35B-A3B-exl3`. Copies of it fill memory as a token's experts do.

| an expert's whole work, ms a token (320 experts, 8 threads) | 3 bits (3.17 bpw) | 3.5 (3.65) | 4 (4.17) |
|---|---|---|---|
| x in one int8 row, weights through DMA | **7.3** | **8.3** | **7.3-8.9** |
| x in two int8 rows (15 bits) | 11.6-12.7 | 11.7 | 11.2-12.4 |
| one row, weights through l2fetch | 13.7-13.9 | 19.6-19.8 | 14.6-16.1 |
| one row, DMA, 64 experts a run (72-96 MB) | 7.4 | 8.3 | 7.4 |
| 8 rows at once, the kernel alone | 6.2-6.3 | 6.1-6.3 | 5.8-5.9 |
| **32 tokens, weights unpacked to HMX tiles** | **0.82** | **0.84** | **0.88-0.90** |

- Today's expert matmul takes 12.6 ms a token (IQ4_XS gate + up, Q4_K down; from the op profile in the server, so
  with the op queue's overhead, which this test does not have).
- **The weights have to come through DMA into VTCM**, as the backend's do. With l2fetch threads 5-8 add little.
  The 96 G weights/s above were measured on 9 MB and l2fetch, partly from the SoC's cache; from DDR that
  path gives 48-73. DMA gives 126-144 for the kernel alone.
- Error against ExLlamaV3 in float: one int8 row 1.2-1.6 %, two rows 0.01 %, HMX fp16 0.05 %. The quantization itself
  is 11-12 % at 3.65 bpw. ExLlamaV3 takes two rows when over 1/16 of x would round to zero; the
  synthetic x here never asked for it. How often the model's own activations do is not known.
- The NPU and the CPU agree to 5e-7, but for one token at 4 bits with one value 8e-6 from a rounding tie: they round it
  differently, 9e-4 of that output.
- A batch of 32 tokens: unpacking 26-31 us an expert, transforms 46-49, HMX 10. The stages run one after the
  other here. Real batches spread unevenly over the experts, and an expert with few tokens costs as much to unpack.

## Not measured

Power and temperature: `/sys/class/power_supply/battery` is permission-denied from Termux on this
firmware.
