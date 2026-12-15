# Patches (branch `streaming`)

Applied in order to llama.cpp `0da2b846` by the build workflow; the result is published as the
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

- `0003-exl3-npu-decode-test.patch`: a measurement, not a feature. Adds `htp_iface_exl3_test` to the DSP
  library (a FastRPC method outside the op queue, `htp/exl3-test.c`, `htp/exl3-ref.h`, `htp/exl3-test.h`)
  and the Android tool `exl3-npu-test`: decodes ExLlamaV3's EXL3 trellis weights (`mul1` codebook) on the
  NPU with HVX, alone and fused with an int8 GEMV, checks every value against vectors made on a PC by
  ExLlamaV3's own kernel and times it. Answers whether EXL3's smaller experts (1.14 MiB at 3.17 bpw
  against 1.75 MiB IQ4_XS) could be worth a loader. Nothing in the inference path changes. See
  `tests/exl3/README.md`.
