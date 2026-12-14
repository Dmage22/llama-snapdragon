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
    NPU's FastRPC dma-buf host buffer fails on every read.
  - mmap: on Android the model files are mapped for random access (no `FADV_SEQUENTIAL`, no
    whole-file `WILLNEED`): readahead read ~10 GB per token for ~0.5 GB used. Only the lazy tensors
    (the n-gram table's row lookups) get `MADV_RANDOM`; experts keep normal readahead, since prompt
    batches compute them on the CPU from the file and read each whole (page by page, a batch took
    ~40 s). `LLAMA_MMAP_RANDOM=0` restores the old behaviour.
