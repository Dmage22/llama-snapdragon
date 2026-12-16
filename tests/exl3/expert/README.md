# A whole EXL3 expert, checked against ExLlamaV3

`exl3-expert.h` (patch 0003) runs a complete expert on the NPU: the scales and Hadamard transforms around the
trellis kernel, SiLU, the kernel for 2, 4 or 8 rows at once, and the weights unpacked into HMX tiles for batches.
The format and the maths are turboderp's (turboderp-org/exllamav3, MIT); `extract.py` cuts ExLlamaV3's own scalar
functions out of its sources word for word, and these programs compare with them. All on a CPU, no NPU needed:

    # ref/: exllamav3/exllamav3_ext/cpu/moe_mul1_{common.h,scalar.cpp,prep.cpp} and moe_mul1.h
    python3 -I extract.py ref exllama_scalar.h && sed -i 's/#pragma unroll//' exllama_scalar.h
    python3 -I fetch_orig.py orig                       # the original Qwen weights of layer 0, expert 0
    python3 -I ../hf_locate.py 3.65bpw_h5_ng8 l.json && python3 -I ../hf_fetch.py l.json ex-3.65
    clang++ -O2 -std=c++17 -I. convention.cpp -o convention && ./convention ex-3.65 orig

    # H = the patched tree's ggml/src/ggml-hexagon/htp. The emulation needs no unrolling, and unrolled it takes
    # gigabytes of memory to compile:
    mkdir flat; for f in exl3-ref.h exl3-fast.h exl3-expert.h; do grep -v "pragma clang loop unroll" $H/$f > flat/$f; done
    clang -O1 -I../hvx-emu -Iflat -I. -c emu_expert.c
    clang++ -O2 -std=c++17 -I. -I$H mkexpert.cpp emu_expert.o -o mkexpert
    ./mkexpert exl3-experts.bin ex-3.17 ex-3.65 ex-4.17

`mkexpert` also writes the file the NPU test reads: `exl3-npu-test exl3-experts.bin -m 5,6,7`.

Results (layer 0, expert 0 of turboderp/Qwen4-35B-A3B-exl3), relative error:

| | 3.17 bpw (3 bits) | 3.65 bpw (3.5) | 4.17 bpw (4) |
|---|---|---|---|
| `convention`: weights against the original Qwen ones, gate / up / down | 0.168 / 0.169 / 0.151 | 0.120 / 0.121 / 0.107 | 0.085 / 0.085 / 0.076 |
| expert output against ExLlamaV3, x in one int8 row (even / spiky input) | 0.012 / 0.016 | 0.012 / 0.015 | 0.012 / 0.015 |
| x in two int8 rows | 0.0001 | 0.0001 | 0.0001 |
| HMX fp16 | 0.0005 | 0.0005 | 0.0005 |
| the kernel for 2, 4, 8 rows | exact | exact | exact |
