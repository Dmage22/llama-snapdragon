# Patches (branch `streaming`)

Applied in order to llama.cpp `50283ac0` by the build workflow; the result is published as the
`streaming-build` pre-release, whose tag is moved to the commit each run builds (the `latest` release
stays plain upstream). The earlier `streaming` pre-release had the branch's name, and its tag never
moved from the branch's first commit: `git checkout streaming` took the tag. Tests: `tests/`.

- `0001-npu-moe-cache-and-random-mmap.patch`: run a MoE model larger than the phone's RAM with its
  experts streamed from storage into a cache on the Hexagon NPU.
  - Hexagon: llama.cpp's MoE cache (`--moe-cache-mib`) hands the expert matmul a view of its bank,
    which the backend refused to tile, and the NPU has no kernel for untiled expert matmuls, so the
    cache switched itself off. A leading view of a weight now tiles with its root and passes the matmul type gate (which refused all quantized views), its memory range spans the root's tiled size; writes into a tiled
    weight re-tile the expert slices they touch (partial writes merged), reads of tiled views go
    through the root, and a device copy of one goes through get/set (a whole tiled weight still copies on
    the DSP, as upstream). Every tiled type's repack takes slice ranges (the K-quants, IQ4_XS, Q2_0 and NVFP4 gained it), so a
    write of one expert re-tiles that expert only, and the runtime repack of a 3D weight goes slice by slice
    (one expert of scratch instead of a copy of the whole bank; from the last slice, or from the first for
    F32, whose tiled F16 slices are the smaller).
  - MoE cache reader: on Android the direct-I/O reads are staged in a plain CPU buffer; O_DIRECT into the
    NPU's FastRPC dma-buf host buffer fails on every read. Its pieces end at expert boundaries when
    the destination is tiled: a piece ending inside an expert made the backend merge that expert through an
    unpack and repack, which isn't exact for IQ4_XS (fp16 sub-block scales) or the K-quants. Its slots
    (2 MiB) are then made large enough for one whole expert, raw or pre-tiled, so that an expert larger
    than 2 MiB is not cut either (the same 64 MiB of slots per device, fewer of them).
  - mmap: on Android the model files are mapped for random access (no `FADV_SEQUENTIAL`, no
    whole-file `WILLNEED`): readahead read ~10 GB per token for ~0.5 GB used. Only the lazy tensors
    (the n-gram table's row lookups) get `MADV_RANDOM`; experts keep normal readahead, since prompt
    batches compute them on the CPU from the file and read each whole (page by page, a batch took
    ~40 s). `LLAMA_MMAP_RANDOM=0` restores the old behaviour.
  - Pre-tiled experts: every expert the cache misses was re-tiled into the NPU's layout on the CPU, on
    the uploading thread while the NPU waited. `LLAMA_MOE_CACHE_TILES=<file>` reads them already tiled
    from a side file instead, a direct read and a copy (it turns the direct-I/O reader on even when the
    memory heuristic would leave it off; with `LLAMA_MOE_CACHE_DIRECT_IO=0`, or no reader, the log says
    the file is not used); `LLAMA_MOE_CACHE_TILES_BUILD=1` writes the file
    once when it is missing or stale (each expert read raw with direct I/O, tiled by the backend's own
    repack, 4 KiB-aligned per expert). Before a build the stale file is removed, the free space is
    checked (the file and 2 GiB to spare) and reserved with `fallocate`, so a shortage costs nothing,
    at this load or the next; one build at a time (its `.tmp` is locked), and a killed build's `.tmp`
    is removed at the next load. The file is checked at every load: its header (format in
    `src/llama-moe-cache-io.h`; format 2 since Review 25, so a file written before is rewritten once) must
    match the model's expert tensors and the backend's layout version, and the first expert of each tensor must
    equal what the backend makes of it now; otherwise the experts are tiled on upload as before. The
    backend side is six `get_proc_address` functions (`ggml_backend_pretile_version`,
    `ggml_backend_pretile`, `ggml_backend_tiled_slice_size`, `ggml_backend_set_tensor_pretiled`,
    `ggml_backend_tiled_slice_data`, `ggml_backend_lend_buffer`).
  - Prompts on the NPU: batches of more than 32 tokens computed their experts on the CPU. With the
    pre-tiled file they run on the NPU: the bank holds whole layers for them, two when the cache has the
    slots, and threads of their own read the next layer into one half while the NPU computes the other
    (`src/llama-moe-cache-load.h`; experts that the batch turns out not to select are skipped). The cached
    experts are lost, so the first tokens written after such a batch read theirs from storage again.
    The log says at load whether it is on, or why not; `LLAMA_MOE_CACHE_LARGE=0` turns it off.
  - More cache while writing, in memory that is already there: the compute buffer is sized for a prompt's
    batch (1.3 GiB at `-ub 1024`) and a token's graph uses little of it. The last layers get a cache of
    their own in the rest for batches of up to 32 tokens; a prompt overwrites it and it starts empty
    after. The idea is ggml-org/llama.cpp#33473 by gaugarg-nv (CUDA, the banks as tensors of the graphs);
    here the backend lays a second, weights buffer over each chunk of the compute buffer, so the experts
    stay pre-tiled weights. A small graph's plan is checked against the part left for it; if it needs
    more, or the buffer is reallocated, the extra cache is dropped. `LLAMA_MOE_CACHE_SPARE=0` turns it
    off; the load log says how many slots it adds.
    The compute buffer alone can be too small: it takes the experts of a layer (257 slots, 450 MiB on
    Qwen4-35B-A3B), and llama-server's has 363 MiB in all, since it keeps logits for one token a slot and
    not for the whole batch as llama-completion does. `LLAMA_MOE_CACHE_SPARE_MIB` (default 0) allows a
    buffer of its own, up to that size, for what does not fit. Of all the placements of the banks it
    takes the one that needs the least of it (`src/llama-moe-cache-place.h`): 176 gives 259 slots for
    162.5 MiB there. The log (`-lv 4` in the server) says how
    much of the compute buffer the small batches use.
    Upstream's warmup of the cache at start (#35301, `LLAMA_MOE_CACHE_WARMUP`) is skipped with the large
    batches: the spare group's plan at the end of the same reserve and the first prompt both empty what it
    would read (~690 MiB of whole layers on the phone).

- `0002-server-storage-snapshots.patch`: llama-server for a device short of RAM. With
  `LLAMA_SERVER_SNAPSHOT_DIR=<dir>`, the context checkpoints go to storage and the conversations are
  kept there, so one outlives the server's idle sleep (`--sleep-idle-seconds` drops every state), a
  stop, or Android killing it for memory.
  - Checkpoints: each one's target state (~63 MB for Qwen4-35B-A3B's recurrent layers) is written to
    `<dir>/ckpt/` as it is made and freed from memory; only its positions stay. It is read back when a
    prompt rolls back to it; if its file is gone or short, the prompt is read again (upstream aborts,
    for a checkpoint in memory can't fail). Same checkpoint rules as upstream (every `--checkpoint-min-step` tokens,
    the last user message, near the prompt's end). `common_prompt_checkpoint` gains an optional
    `file_tgt` that `load_tgt` reads from; the `/slots` save writes such checkpoints out in full.
  - Snapshots: the slot's tokens and llama state (`llama_state_seq_save_file`) plus an index of its
    tokens and the checkpoint files it uses (shared, not copied; a checkpoint file goes when nothing
    holds it, and at startup when no index names it). Written when a slot goes idle with
    `LLAMA_SERVER_SNAPSHOT_TOKENS` new tokens since its last snapshot (default 8192) or holding a
    conversation that has none yet (its opening); as soon as a task has read `LLAMA_SERVER_SNAPSHOT_MIN`
    prompt tokens or more, before it generates (a crash or kill during the answer does not cost that
    read again); before the server sleeps or stops, with any new tokens; and before another
    conversation takes the slot over. Slots under
    `LLAMA_SERVER_SNAPSHOT_MIN` tokens (default 4096) are not written, nor an empty one;
    `LLAMA_SERVER_SNAPSHOT_MAX` are kept (default 4), the least recently used go first. A value of
    these three that is not a whole number >= 0 keeps the default, with a warning. Not made for lora
    adapters or a draft model.
  - A new task starts from the snapshot that saves it the most prompt processing when that beats what
    the slot holds by more than 256 tokens: all of a snapshot whose tokens are the prompt's prefix,
    otherwise (a state that cannot be rolled back) its last checkpoint inside the shared prefix, so a
    new session reuses another's opening through the checkpoint at its first user message. Only
    snapshots that fit the slot's context are chosen (one written at a larger context waits for it),
    and the slot's own conversation, saved before the switch, never evicts the one about to be
    loaded. A snapshot that fails to load is deleted only when its state file is not the size
    written; a whole one is kept for a later run, and the next best is tried.
  - A snapshot replaces the earlier one of the same conversation: the tokens it shares with it reach
    all but the last answer (at most max(4096, 10 %) tokens short; a chat template may drop the
    reasoning from the history). Writes go to `.tmp` names, are flushed to storage (`fsync`) and
    renamed, the index last, before the earlier snapshot is removed.
  - Each index names the model its state was computed with: the model files' names, sizes and
    modification times and what llama.cpp loaded from them. At startup, an index of another model, a
    state file not of the size written, or a checkpoint name that is not a file in `ckpt/` drops
    the snapshot; a model file replaced while the server sleeps drops them all at the wake. (Index
    format 3: the snapshots of builds before it are dropped once, at the first start.)
  - The slot save and restore tasks now share `slot_save_file`/`slot_load_file` with the snapshots.
- `0003-ple-conv-rows.patch`: Qwen4's per-layer embedding ends in a small depthwise convolution (4 taps,
  dilation 3, 8,192 channels). Backends without a dilated `CONV_2D_DW` (Hexagon has it for one memory layout
  only) got im2col + `mul_mat`, which Hexagon runs as 8,192 products of 4 weights, one after another on one
  thread: 6.8 ms of a token's ~159 on the Fold 8. The fallback is now one `mul` per tap over whole rows, and
  their sum: the same result (`tests/ple-conv/ple_conv.c`; and with
  `GGML_HEXAGON_OPLOWER=0` the whole model's predictions are the same before and after).

- `0004-exl3-weights.patch`: the weights in EXL3, ExLlamaV3's format
  ([turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3), MIT, by turboderp), on the NPU: the
  experts, which are nearly all that is read from storage while writing, and the dense matrices (the attention and
  SSM projections, the shared experts, the output head), which are what stays in RAM. EXL3 keeps more quality in
  fewer bits than the GGUF quantizations.
  - `convert_exl3_weights.py` (Python's standard library only) puts the EXL3 matrices of an ExLlamaV3 model into a
    GGUF of the same model and copies everything else; both from a folder or straight from Hugging Face, where it
    downloads just what it uses, and it goes on where it was interrupted. A GGUF tensor that llama.cpp's converter
    fused from several matrices (`attn_qkv_gate` = [qkv | z]) becomes one tensor whose column groups carry their own
    input scales; where that converter reorders the heads of the linear attention (V heads grouped by K head), the
    same reorder is applied here, whole 128-blocks at a time, which EXL3's blockwise Hadamard transforms allow.
    The experts' gate and up are written the same way as one tensor, `ffn_gate_up_exps` = [gate | up], which
    llama.cpp runs as one matmul: an expert streamed from storage is then two reads instead of three, and the reads
    are what bounds the writing speed (`--separate-gate-up` keeps them apart). `--experts-only` leaves the dense
    matrices as they are; `--dry-run` prints the mapping.
  - ggml: the types `EXL3_3`, `EXL3_3H`, `EXL3_4` ... `EXL3_8` (3 to 8 bits, `ggml/src/ggml-exl3.h`): a slice is
    the interleaved trellis, then for each column group of 512 outputs its input scales and its output scales;
    k from 512 to 4096 in multiples of 128, n a multiple of 512. `MUL_MAT_ID` (the experts) and `MUL_MAT` (the dense
    matrices). The CPU has a plain reference (`ggml-cpu/exl3.c`): 2e-6 from ExLlamaV3's own forward on the experts,
    1e-3 from its fp16 reconstruction of the dense matrices (the rounding is its).
  - Hexagon (v79 and up): `htp/exl3-ops.c`. Experts with one token are decoded while they are multiplied (HVX, x in
    one or two int8 rows as in ExLlamaV3), those with more are decoded into HMX tiles once for up to 32 tokens, a
    round of column groups (2 MiB of tiles) at a time; a column group with input scales of its own (the up half of a
    fused expert) gets its own transform of the input in either path. The int8 rows
    lie in the context's DDR scratch, not in VTCM: the kernel reads them with scalar loads, which bypass the caches there. A
    dense matrix with one or two rows goes the HVX way, a (row, column group) a unit; with more rows, rounds of up to
    four column groups that share their input scales are decoded into HMX tiles once and multiplied by the rows in
    chunks of 32.
  - MoE cache: the file holds these experts as the NPU reads them, each at a multiple of 4 KiB, so they need no tiles
    file (`LLAMA_MOE_CACHE_TILES`): uploads and prompts on the NPU read the model file itself.
  - `llama-exl3-check -m model.gguf` compares the device with the CPU's reference on a model's own experts;
    `-w <name>` or `-w dense` on its dense matrices; `-x` against ExLlamaV3's outputs (`tests/exl3/mkref.py` writes
    them); `-p plain.gguf` against the same tensor of a plain quantization of the model (or of the same EXL3 weights
    converted with `--separate-gate-up`, which a fused model must match exactly).
  - Converter options `--exl3-dense` (a second ExLlamaV3 source for the attention/SSM and shared-expert matrices,
    with the experts and head staying from `--exl3`, so a model can mix rates per matrix) and `--exl3-embeddings`
    (the token embeddings written in ExLlamaV3's own row format instead of a GGUF type: the source's trellis bytes
    verbatim as the new type `GGML_TYPE_EXL3_ROW6` — one 256-wide group per block, fp16 scale + 96 ring words —
    CPU-only, `GGML_OP_GET_ROWS` only, the Hexagon whitelist rejects it; the shared ±1 signs ride along as a
    separate F32 `token_embd.signs` tensor that the model graph applies after every GET_ROWS).

- `0005-npu-fa-rows.patch`: flash attention over K/V row lists on the NPU. Qwen4's k-pool (QSA) layers attend
  to a list of picked cache rows (`ggml_flash_attn_ext_rows`, `src[5]`), which the Hexagon backend refused, so
  llama-context fell back to dense masked attention over the whole cache every token (12-15 % slower writing
  past 30K). Behind `GGML_HEXAGON_FA_ROWS=1` (default 0: unchanged until the phone has proven it).
  - The kernels (HMX f16 and w8a8, HVX f16, HVX split-kv) iterate the list instead of the cache cells. Each
    block's list entries are scanned when the block is issued; each run of adjacent cache rows (the picks are
    runs of 4) is one DMA into the tile at the entries' positions, padding slots are zeroed, and a zero-size
    sentinel follows: `fa_pop_tile` pops the runs up to it, so the compute stages see the tile the contiguous
    path gives. When the ring has no room for a block's runs, the rows are copied in place instead.
  - The list is a CPU op's output copied into an HTP buffer for every graph and read with scalar loads: its
    cache lines are dropped first (`hex_l2flush`, as `htp_tensor_read` does), or a graph could attend to the
    previous token's rows. One list per q slice; lists or caches mapped above 32 bits are refused.
  - The solver accepts `src[5]` (I32) behind the switch, sizes the blocks from the list length, and refuses
    lists together with the indexed bias.
  - test-backend-ops: `test_flash_attn_ext_rows` (the k-pool shapes, F16 and Q8_0, and 8 same-shape cases
    back to back with different lists; two perf shapes), plus lists through HMX's sequential loop (short
    lists; a mask per head, `mh`) and the same shapes without a list (`rows=0`), which drive the contiguous
    path a3efe78 fixed.
- `0006-indexer-cache-q4_0.patch`: Qwen4's indexer key cache at 4 bits on the NPU.
  - `-ctki` / `--cache-type-k-idx` (llama-server too): the indexer's key cache gets a type of its own;
    without it the cache follows `-ctk`, as before. From kv-nvfp4 3ab918b49, passed at each
    dsa / dsa_iswa / hybrid_idx construction (upstream moved `create_memory` into the model classes).
  - Hexagon: SET_ROWS into q4_0, the one piece missing (GET_ROWS and the lightning indexer already read q4_0;
    a q4_0 cache aborted at load). `hvx_quantize_row_q4_0_f32` / `_f16` quantize as `quantize_row_q4_0_ref`,
    in f32 (f16 scaling, as q8_0 does, would put about one value in 80 a level away), byte for byte in
    `tests/idx4-q4`. q4_0 rather than nvfp4 or iq4_nl: one scale per 32 values, no codebook search, and the
    reads were there.
  - test-backend-ops: `SET_ROWS_KPOOL`, the cache as qwen4exp writes it (packed rows, the pooled half through a
    strided view, both halves gathered) for f16, q8_0 and q4_0, d = 64, 128, 160.
- `0007-perplexity-kld-dump.patch`: `LLAMA_KLD_DUMP=<file>` makes llama-perplexity's `--kl-divergence` write
  the per-token KLD (raw f32, chunk by chunk, positions n_ctx/2 to n_ctx - 2), to split a run by position.
  Off unless set.
- `0008-npu-fa-rows-ring-room.patch`: the row-list attention crashed prompts (`dspqueue_read failed: 0x2e`) from
  the first ubatch whose lists drop cells. `fa_push_rows_tile` sent a list's runs by DMA whenever they fit, which can
  fill the DMA ring to its last slot (it holds capacity - 1); the V tile's sentinel or the mask queued next was then
  dropped and the pops ran past their tile. A prompt's list is in block order: one run while every block is picked,
  tens to hundreds per key block (Bc 1,280-2,048) once the unpicked blocks leave gaps. Runs now go by DMA only when
  they leave 64 slots free (`FA_ROWS_RING_RESERVE`), else the rows are copied in place.
  - test-backend-ops: `test_flash_attn_ext_rows` with lists built as qwen4exp's (`grouped=1`), a 1,024-token
    ubatch (q [256, 8, 16, 128], lists [18432, 128]) at kv 3072 and 30720; a perf case at 30720.
- `0009-qwen4exp-rows-decode-only.patch`: K/V row lists only for ubatches of up to 8 tokens a sequence (decode,
  drafts: one list per token); prompts take the n_kv-wide mask again. One list per 8 tokens made each group gather its
  own K/V rows, 5-7 times what the mask's flash attention reads at a deep cache: prompts ran 3.2x slower on the NPU,
  while decode is 9 % faster with rows. The prompt graph and compute buffer are the rows-off ones, so the MoE cache's
  spare is too. With several sequences the spare and borrow also reserve the one-sequence small graph (masked where
  the all-sequence one takes rows) and keep the larger. `GGML_HEXAGON_FA_ROWS` stays the switch.
- `0010-npu-dma-ring-1024.patch`: each thread's DMA ring holds 1,024 descriptors (`HTP_DMA_QUEUE_CAPACITY` in
  `main.c`, 256 before). A decode tile of a row list (Bc 768) has up to 192 runs, and with the other tiles in flight
  a 256 ring left too little room past 0008's reserve: 64-75 % of decode tiles were copied in place with scattered
  picks, 3-36 % with clustered ones (`tests/fa-rows/decode.c`). At 1,024 none are; the deepest fill is 766. It costs
  768 x 40 bytes (v79) or 48 (v81) more DDR per thread, under 0.25 MB for 6 threads.
  - test-backend-ops: rows decode, the q4_0 indexer (23,040 pooled keys) and the prompt's top-k mask at a 90K
    cache (-c 92160).
- `0011-npu-top-k-rows.patch`: the decode step's K/V row lists (the internal op `ggml_internal_top_k_rows` with
  one row a list, which every rows graph is since 0009) are built on the NPU (`HTP_OP_TOP_K_ROWS`,
  `htp/top-k-rows-ops.c`). As a CPU op they cost each QSA layer two NPU -> CPU -> NPU round trips a token (the list
  and its mask): ~13-17 ms a token outside the NPU, so rows lost at 30K despite 3.9 vs 13.75 ms of attention.
  Scalar code on one thread: the picks sorted into block order, the live picks' cells, the tail, -1 / -inf for the
  rest. The scattered score and block lines are dropped under one barrier and prefetched together; the output is
  cleaned for the flash attention's DMA. The grouped lists of several rows stay on the CPU.
  - test-backend-ops: the decode lists at -c 92160, one sequence and four (`-o ggml_internal_top_k_rows`).
- `0012-npu-fa-mask-scan-chunks.patch`: a masked decode (rows off) runs the HVX flash attention over 64-cell blocks,
  skipping those the mask leaves all -inf. The skip list came from `fa_scan_active_blocks`, which DMAs the whole
  mask row into a 64 KB VTCM scratch and marked every block active when the row did not fit: past 32,768 cells the
  k-pool mask's ~2K live cells saved nothing (~173 of 480 blocks computed at 30K, all 880 at 55K: 13.75 -> 69.8 ms
  a token on the phone, the same 5.08x). Past 65,536 cells the 1,024-block limit sent the op to the CPU.
  - The scan reads a longer row in column chunks of whole blocks (tile masks still need the whole row and fall
    back as before); below the limit it is unchanged. Its block flags move from the stack to the DDR scratch.
  - `FA_MAX_KV_BLOCKS` 1,024 -> 2,048 (131,072 cells of HVX blocks); the DDR scratch structs grow to ~57 KB (HVX)
    and ~268 KB (HMX) of 512 KB, under static asserts.
  - test-backend-ops: rows=0 cases with n_res < kv draw the k-pool picks into the cache-wide mask; masked decode
    at 30,720, 56,320 and 92,160 cells (`-o FLASH_ATTN_EXT -p n_res=2736`, eval and perf).
- `0013-npu-exl3-dense-split.patch`: a dense EXL3 matrix of one or two rows (the HVX path) was cut only into
  (row, column group of 512 outputs) units, so a shared expert's gate or up (2048 x 512, one group) ran on one of
  eight threads (~150 us each, 40 + 40 a token) and ssm_out (4096 x 2048) on four (~316 us, 30 a token). With fewer
  units than threads, each group's blocks (128 of k) are now cut into slices (`htp_exl3_dense_split`: a divisor of
  the group's blocks, at most the threads and 32 units, the most even load): 8 for gate/up, 2 for ssm_out and
  down at one row. Each slice leaves its int32 sums in a 128 KB VTCM area and bumps an atomic count for its group;
  the last one adds them up and finishes the group, so the output is bit for bit the same (emulator: 350 outputs,
  0 bytes differ from the kernel before). Estimated ~14 ms a token at one row. attn_qkv_gate (24 groups) and the
  output head already keep all threads busy; the HMX path (3+ rows) and the experts are unchanged.
- `0014-npu-moe-predict.patch`: measures the prefetch design's predictor P2 on the phone, log only (`LLAMA_MOE_PREDICT=1`,
  default off: off is the graph and cache of before). In a one-token ubatch each MoE layer N also runs layer N+1's ffn
  hyper-connection mixer on its own post-attention residual, then router N+1 and a top 16 (on the PC: recall@8 74.4 %,
  miss-recall@8 63.7 %). The nodes go in ahead of layer N's lookup, so they join the split that ends with router N: no
  split is added. Every op has the type and shape of one the real layer N+1 runs (the fused `hc_pre` when it is on), so
  all stay on the NPU. The top 16 is a graph output; `llama_moe_cache::register_predict` hands it over, the next
  `build_lookup` ties it to the selected experts that `copy(N)` reads, and `copy(N)` reads both in its one synchronize.
  `copy(N+1)` counts it against layer N+1's picks and the misses of its `plan`: recall@8/12/16 and miss-recall, printed
  with the cache's stats at exit (`moe predict: ... tokens, recall@8/12/16 .../.../... %, miss-recall ...`;
  `LLAMA_MOE_PREDICT_LOG=1` adds a line a layer). No reads, no slot changes: the text is the same on and off. Estimated
  ~100-150 us of NPU a layer, 4-6 ms a token, which the phone's op profile is to measure. The counts are in
  `src/llama-moe-predict.h` (header only).
  - Host test `tests/moe/predict_test.cpp`. PC: greedy text identical on and off, 5,411 -> 5,957 decode nodes (+14 a
    layer, prompts unchanged), and the 1,131 predictions of 29 tokens equal the measurement's CPU P2 (kind 2) exactly.
- `0015-npu-moe-prefetch.patch`: reads ahead the experts that 0014 predicts (`LLAMA_MOE_CACHE_PREFETCH=1`, default off:
  off is the cache of before; on turns `LLAMA_MOE_PREDICT` on). In a one-token ubatch, after `copy(N)`'s plan and
  demand reads, up to `LLAMA_MOE_PREFETCH_BUDGET` (3) of the first `LLAMA_MOE_PREFETCH_K` (8) experts predicted for
  layer N+1 that are neither cached nor reserved get a reserved slot and their reads (one per tensor, from the model
  file as the large batches read them) go to `LLAMA_MOE_PREFETCH_THREADS` (4) threads that write the bank while the NPU
  computes layer N. `copy(N+1)` first commits what ended, then, before its plan, waits for the guesses it selects (hits
  then), drops those not started, keeps a read guess as a cold entry and leaves one being read pending until it ends.
  - A reserved slot is pending (`moe_cache_lru`, now in `src/llama-moe-cache-lru.h`): taken by `victim()` right after
    `plan(N)`, so never a slot that layer N's split reads; at the cold end of class 0 without a use, so wrong guesses
    recycle the same cold slots; no slot map points at it, and nothing takes it, until all of its reads are done
    (`commit`) or it is released (a part dropped or failed, or the expert cached meanwhile: never half written).
  - Every path that empties the slots or lends their memory drains the reads first (drop the queued, wait for the
    running, release every reserved slot): a large batch, `spare_clear/off/on`, `reset_group/layers`,
    `borrow_invalidate`, each new graph (a guess its layer did not select may still be read after the last layer) and
    the end. The threads and the reservations are in `src/llama-moe-cache-prefetch.h` (`llama_moe_prefetcher`,
    `moe_cache_prefetch`), apart from llama.
  - Stats at exit: `prefetch: <n> one-token steps, hit rate, misses a step; experts read ahead a step: used, wasted,
    dropped unread (still being read at their layer); late a step, waited s, s on the host, MiB read`.
  - Host test `tests/moe/prefetch_test.cpp` (clean under ASan/UBSan/TSan). The C++ lru + reservations replayed over the
    measurement's dumps (P2, k 8, B 3, W 2.56 timed as `prefetch-sim.py`): code 52.86 demand misses a token vs the
    simulator's 52.83, chat 33.61 vs 33.60, doc 36.52 vs 36.50; used and wasted within 0.02 a token. PC: greedy text
    identical off and on (the cache needs the NPU: on the PC only the predictions run).
- `0016-npu-moe-predict-cost.patch`: cuts the NPU time of 0014's prediction nodes (~150 us a layer, ~6 ms a token on the
  phone: down_inject matmul 47, hc_ffn_up 31, ARGSORT 29, router 24, five small ops ~5 each).
  - The top 16 is `ggml_top_k`, not `ggml_argsort_top_k`. The Hexagon TOP_K of one F32 row of at most 256 with k <= 16
    runs `top_k_scan` (there already for long rows: the values that beat the running k-th, then a scalar insert) on the
    calling thread between a sync DMA in and out (`top_k_small_row` in `htp/argsort-ops.c`). The ARGSORT of 256 cost ~30 us
    where the smallest ops take ~5: its bitonic network is ~19 KB of straight-line code (Hexagon v75 build with LLVM: 2,252
    packets, no spills, a few us of work), fetched cold by an op run once a layer, plus a worker thread's start. The scan
    is ~1.6 KB. Estimated ~6-8 us: ~22 us a layer, ~0.85 ms a token. Same ids for distinct values, best first; ties to the
    lower index, -inf after the finite values, NaN last. The CPU's top_k swaps its first two (no cache there; the counts
    are of sets).
  - With one token the prediction scales its 256 lo rows alone (it needs no inject rows): the NPU's SCALE+UNARY fusion
    then takes the scale into the SILU, which the 260-row scale's shape kept apart. One op less a layer, ~5 us, ~0.2 ms a
    token. Same values.
  - `LLAMA_MOE_PREDICT_LAYERS` (`1-18,20-39`; unset: all) picks the layers predicted. Leave-one-out replays of the PC dumps
    (`prefetch-sim.py`'s model, P2 k 8 B 3) found every layer worth more than its ~0.12 ms: the least, layer 19, loses
    0.11 ms a token at W 1.5 and 0.24 at W 2.56, the mean 0.52 / 0.76. So all stay the default.
  - The stats line says when the prefetch was on (`moe predict (prefetch on: misses counted after the read-ahead): ...`): a
    predicted miss read in time counts as a hit, so miss-recall reads low then.
  - Not done (estimates): the router as a Q8_0 copy for the prediction (0.5 MiB instead of 2: ~12-15 us a layer, ~0.5 ms a
    token, +21 MiB); the predictor's and layer N's down_inject as one NX matmul (same input only with the gammas folded into
    the weights: one op's start, ~5 us). The real routers' ARGSORT (40 a token, 1.2 ms) would take the same TOP_K path.
  - Host test `tests/top-k-small/` (the scan cut out of `argsort-ops.c`, 55,664 cases); test-backend-ops: `-o TOP_K` with
    `order=1` cases (best first, one row of 17-256 and 3x2 rows; ties), perf cases of ARGSORT and TOP_K of 256. PC: greedy
    text identical with the predictions off, on, and with layer 19 skipped; decode nodes 5,957 -> 5,918 (5,905 without 19).
- `0017-npu-top-k-rows-speed.patch`: the decode step's row lists (0011) cost ~125 us a call on the phone, 20 calls a token
  (a list and its mask per QSA layer x 10) = 2.5 ms. From the code: the output loop took a software division and modulo
  by n_blk for each of the 2,304 entries (Hexagon has no integer divide) plus a score load and compare per entry, the
  shell sort of the 512 picks ~3,000 passes of its outer loop, and ~1,000 scattered score and block lines were dropped
  and fetched, on one thread. The mask call redid all of it for the same picks.
  - One op for the pair: qwen4exp builds the I32 list and the F16 mask from the same inputs (the mask comes first in the
    graph); `HTP_FUSE_TOP_K_ROWS_PAIR` (htp-fusion.cpp) fuses two adjacent `HTP_OP_TOP_K_ROWS` with the same sources and
    kernel params but the type into one that writes both (dsts[0] and dsts[1]): 10 calls a token.
  - The kernel cuts each row's picks into chunks of at least 80, one per worker job (6 for 512 picks): each job builds a
    bitmap of the row's picks (a pick past n_pick or negative is counted, not set), scans it up to its chunk (popcount
    skips whole words) and so has its picks in block order without a sort, drops and prefetches its live picks' score
    and block lines, then writes its entries pick by pick (no division); the last chunk writes the tail and the padding.
    The shell sort stays for a block picked twice or more than 512K blocks. Each job cleans its own entries.
    `GGML_HEXAGON_TKR_THREADS=<n>` caps the jobs (default all the threads); `GGML_HEXAGON_OPFUSION=2097150` (every
    fusion but this one) splits the pair again, both for A/B on the phone.
  - Estimated ~10-15 us a fused call (both lists), ~0.1-0.15 ms a token instead of 2.5 ms; the op profile is to confirm.
  - Host test `tests/top-k-rows`: 582 cases, both outputs alone and fused (either first), 1-7 threads (the jobs run one
    after another, the last first), blocks picked twice, more blocks than the bitmap, lists that end inside the picks'
    entries, the job counts and a scratch for two jobs; the cache model's buffers are line aligned. 23 mutations: 18
    caught, the 5 left change only speed or redundant work. test-backend-ops: the pair at -c 92160 (one sequence and
    four), 8192 x 4 rows and two small shapes (one with blocks picked twice), both orders (`-o ggml_internal_top_k_rows`).
- `0018-npu-top-k-small-f16.patch`: 0016's one-row TOP_K scan required an F32 row, but the prediction's router output
  is F16 on the NPU (the phone's profile: `TOP_K ... 256:1 -> 16:1 | f16 -> i32`), so its 39 top-ks a token took the
  generic path (~40 us each, +0.8 ms a token against the argsort). An F16 row is now DMA'd as 2-byte values and
  widened in place to F32 (`sort_unpack_f16_to_f32_inplace`, the generic path's own helper, which already handled
  these rows correctly) in the values area, which the layout sizes in floats whatever the type; the path also checks
  that the widened row's whole vectors fit before the indices. Host test `top-k-small`: the gate takes F16 rows.
- `0019-moe-spare-no-realloc.patch`: at -ub 1536 / 2048 with -c 92160 the HTP compute buffer was reallocated in the
  middle of a long prompt (~30K cells) and shrank (706.27 -> 309.06 MiB, 1120.60 -> 411.89), and the spare group
  (expert slots in the compute buffer's idle tail) was off for the rest of the run (decode hit rate 80.2 % vs 82.8 %).
  - Cause (reproduced on the PC with 512 MiB chunks, `GGML_ALLOC_MAX_CHUNK_MIB=512`): the reserve's prompt graph at
    n_kv = n_ctx has the QSA indexer's TOP_K_MASK output `indexer_sel` [n_kv, n_ubatch] F16 (270 MiB at 1536, 360 at
    2048, 180 at 1024) as its largest tensor; it does not fit what is left of chunk 0 and gets a chunk of its own, so
    chunk 0 holds only the rest. At runtime the mask is [n_kv now, n_ubatch]: it fits beside the rest in one chunk that
    grows with n_kv, and once it passes the reserve's chunk 0 gallocr freed the whole buffer and allocated the new plan
    alone (one chunk). CPU, -ub 2048: the ubatch at 30720 (n_kv 32768, the mask at 364..492 MiB of one chunk) turned the
    488+424+360 MiB buffer into one of 492, then 506, then 464+144. -ub 1024 is one chunk (it can only grow). The
    phone's HTP buffer holds only the NPU's tensors, so its chunk 0 is smaller and the crossing comes earlier.
  - ggml-alloc: (1) a plan fills the buffer's chunks as allocated (every chunk but the last limited to its size), only
    the last can grow; (2) a reallocation keeps every chunk at least its size (as the shared path did); (3) the
    allocator keeps the plan of the largest graph of each shape (ops and names of nodes, leafs and sources; up to 8
    shapes; a plan is replaced only by one that covers it: same buffers, every tensor at least as large), and a fresh
    plan that would grow a buffer takes a kept plan of its shape that covers it and fits. In practice the kept plan is
    the reserve's at n_ctx, which covers every prompt ubatch of n_ubatch tokens or fewer at any n_kv. (1) alone still
    reallocated once at ~65K at -ub 1536 (369.6+310.5 MiB needed against 406.1+270.0). The reallocation logs its
    chunks at INFO (`reallocating the HTP0 buffer of a+b MiB for a graph of N nodes that needs c+d MiB`).
  - llama-context: if a graph still turns the spare group off (`no longer uses the compute buffer`), the next ubatch of
    up to spare_n_tokens tokens puts it back (`the MoE cache uses the compute buffer again`, then spare_on's lines):
    synchronize, the n_small reserve(s) on a full memory context, spare_on on the current buffer (prefetch drained, slots
    emptied as at startup), with the plans of the small graphs that did not fit as minimums.
  - Sizes: the reserve is unchanged (the first plan is on an empty buffer), so the HTP compute buffer stays at its
    reserve-time size for the whole run: 706.27 MiB at 1536, 1120.60 at 2048 (the phone's numbers; the CPU's 512 MiB
    plans are 676.07, 1271.99 and 451.74 at 1024), instead of shrinking to 309 / 412 and dropping the spare group.
  - Host tests (`tests/test-alloc.cpp`, upstream's): test_reallocation expects 44 (chunk 0 kept), new
    test_reallocation_fits_chunks and test_reallocation_keeps_plan (a mutation that disables the kept plan fails it);
    41 pass. PC (CPU, 512 MiB chunks, -c 92160, server flags as the phone's, 8 tokens greedy): -ub 2048 40K before 4
    reallocations, after none, same text; -ub 1536 80K after none (the chunk limits alone: one, at ~65K), same text. Phone: `test/realloc/phone/realloc-check.sh`.
- `0020-kv-file-sync-prefetch.patch`: upstream's `--kv-offload-dir` (#34174) keeps the QSA layers' K/V in a mapped file; on
  the phone, writing with it lost time to the file's pages (BuBuDuDu `docs/phone-npu-results/pc/kvoff-analysis.md`:
  60K, 44-50 ms a token of CPU gather over the first 50 tokens after the prompt, then 8-11; 30K with a 1300 MiB expert
  cache 10-30 ms steady). Both switches are off by default.
  - `LLAMA_KV_FILE_SYNC=1`: after a decode of more than 32 tokens (a prompt chunk), synchronize and `msync(MS_SYNC)` the
    file, so the prompt's dirty pages are on storage before writing starts (no writeback under the expert reads, no
    store waiting on a page under writeback). Logged at DEBUG per sync, the total at exit.
  - `LLAMA_KV_FILE_PREFETCH=1`: a CPU custom op on the row list before each decode gather (same CPU split) counts the
    listed rows' pages that are not in the page cache (`mincore` over the layer's K and V); `=2` also asks for all of
    them at once (`MADV_WILLNEED` per run of missing pages), so they load in parallel instead of one fault at a time.
    The counts are logged at exit (`K/V file prefetch: N gathers, P pages a gather, M of them not in memory`).
