# Patches (branch `streaming`)

Applied in order to llama.cpp `261cd49c` by the build workflow; the result is published as the
`streaming` pre-release (the `latest` release stays plain upstream).

- `0001-npu-moe-cache-and-random-mmap.patch`: run a MoE model larger than the phone's RAM with its
  experts streamed from storage into a cache on the Hexagon NPU.
  - Hexagon: llama.cpp's MoE cache (`--moe-cache-mib`) hands the expert matmul a view of its bank,
    which the backend refused to tile, and the NPU has no kernel for untiled expert matmuls, so the
    cache switched itself off. A leading view of a weight now tiles with its root and passes the matmul type gate (which refused all quantized views), its memory range spans the root's tiled size; writes into a tiled
    weight re-tile the expert slices they touch (partial writes merged), reads and device copies of
    tiled views go through the root. The K-quant/IQ4_XS repack takes slice ranges, and the runtime repack of a 3D weight goes slice by slice
    (one expert of scratch instead of a copy of the whole bank).
  - MoE cache reader: on Android the direct-I/O reads are staged in a plain CPU buffer; O_DIRECT into the
    NPU's FastRPC dma-buf host buffer fails on every read. Its 2 MiB pieces end at expert boundaries when
    the destination is tiled: a piece ending inside an expert made the backend merge that expert through an
    unpack and repack, which isn't exact for IQ4_XS (fp16 sub-block scales) or the K-quants.
  - mmap: on Android the model files are mapped for random access (no `FADV_SEQUENTIAL`, no
    whole-file `WILLNEED`): readahead read ~10 GB per token for ~0.5 GB used. Only the lazy tensors
    (the n-gram table's row lookups) get `MADV_RANDOM`; experts keep normal readahead, since prompt
    batches compute them on the CPU from the file and read each whole (page by page, a batch took
    ~40 s). `LLAMA_MMAP_RANDOM=0` restores the old behaviour.
  - Pre-tiled experts: every expert the cache misses was re-tiled into the NPU's layout on the CPU, on
    the uploading thread while the NPU waited. `LLAMA_MOE_CACHE_TILES=<file>` reads them already tiled
    from a side file instead, a direct read and a copy; `LLAMA_MOE_CACHE_TILES_BUILD=1` writes the file
    once when it is missing or stale (each expert read raw with direct I/O, tiled by the backend's own
    repack, 4 KiB-aligned per expert). The file is checked at every load: its header must match the
    model's expert tensors and the backend's layout version, and the first expert of each tensor must
    equal what the backend makes of it now; otherwise the experts are tiled on upload as before. The
    backend side is four `get_proc_address` functions (`ggml_backend_pretile_version`,
    `ggml_backend_pretile`, `ggml_backend_tiled_slice_size`, `ggml_backend_set_tensor_pretiled`).

- `0002-server-storage-snapshots.patch`: llama-server keeps its conversations on storage, so one
  outlives the server's idle sleep (`--sleep-idle-seconds` drops every state), a restart, or Android
  killing it for memory. `LLAMA_SERVER_SNAPSHOT_DIR=<dir>` turns it on.
  - A slot is written (the `/slots` save format: state, context checkpoints, draft state, plus a small
    index file of its tokens and checkpoint positions) when it goes idle with
    `LLAMA_SERVER_SNAPSHOT_TOKENS` new tokens since its last snapshot (default 16384), or holding a
    conversation that has none yet (its opening); before the server sleeps, with any new tokens; and
    before another conversation takes the slot over. Slots under `LLAMA_SERVER_SNAPSHOT_MIN` tokens
    (default 4096) are not written. `LLAMA_SERVER_SNAPSHOT_MAX` files are kept (default 4), the least
    recently used go first.
  - A new task starts from the snapshot that saves it the most prompt processing when that beats what
    the slot holds by more than 256 tokens: all of a snapshot whose tokens are the prompt's prefix,
    otherwise (a state that cannot be rolled back) its last checkpoint inside the shared prefix. So a
    new session reuses another's opening through the checkpoint at its first user message.
  - A snapshot replaces the earlier one of the same conversation: the tokens it shares with it reach
    all but the last answer (at most max(4096, 10%) tokens short, a chat template may drop the
    reasoning from the history). Writes go to `.tmp` names and are renamed, the index last; a slot file
    without its index is a partial write and is removed at startup.
  - The slot save and restore tasks now share `slot_save_file`/`slot_load_file` with the snapshots.
