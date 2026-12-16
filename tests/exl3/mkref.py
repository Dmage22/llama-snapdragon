#!/usr/bin/env python3
"""ExLlamaV3's own results for the dense EXL3 matrices of a test model (mktest.py --dense), to check ggml's decoding
against: for each GGUF tensor, random inputs and y = x W with W reconstructed by ExLlamaV3 (on a GPU). Needs torch and
exllamav3 (TabbyAPI's environment has both).

  mkref.py <outdir of mktest.py> [--tokens 7] [--device cuda:0]

Writes <outdir>/dense-ref/<gguf name>.bin: "EXL3REF2", u32 k, u32 n, u32 T, x[T][k] f32, y[T][n] f32. The head reorder
of llama.cpp's converter is applied here too, so the file compares against the converted tensor as it is.
"""
import argparse
import json
import os
import struct
import sys

import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.quant.exl3_lib.quantize import preapply_had_l_, preapply_had_r_

DENSE = [  # as in mktest.py; (gguf name, modules, out reorder of each module, in reorder)
    ("blk.0.attn_qkv_gate.weight", ["layers.0.linear_attn.in_proj_qkv", "layers.0.linear_attn.in_proj_z"], ["v_rows", "rows"], None),
    ("blk.0.ssm_out.weight", ["layers.0.linear_attn.out_proj"], [None], "rows"),
    ("blk.0.ffn_gate_shexp.weight", ["layers.0.mlp.shared_expert.gate_proj"], [None], None),
    ("blk.0.ffn_up_shexp.weight", ["layers.0.mlp.shared_expert.up_proj"], [None], None),
    ("blk.0.ffn_down_shexp.weight", ["layers.0.mlp.shared_expert.down_proj"], [None], None),
    ("output.weight", ["lm_head"], [None], None),
]
N_K_HEADS, N_V_HEADS, HEAD = 16, 32, 128  # Qwen4-35B-A3B's linear attention


def head_reorder(n):
    """new index -> old index, llama.cpp's V-head reorder"""
    per = N_V_HEADS // N_K_HEADS
    out = [0] * n
    for i in range(N_K_HEADS):
        for j in range(per):
            for d in range(HEAD):
                out[(j * N_K_HEADS + i) * HEAD + d] = (i * per + j) * HEAD + d
    return out


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        data = f.read()
    dt = {"F16": torch.float16, "I16": torch.int16, "I32": torch.int32}
    out = {}
    for k, v in hdr.items():
        a, b = v["data_offsets"]
        out[k] = torch.frombuffer(bytearray(data[a:b]), dtype=dt[v["dtype"]]).reshape(v["shape"]) if b > a else torch.zeros(v["shape"], dtype=dt[v["dtype"]])
    return out


def weight(st, mod, device):
    """W (k, n) in fp32 of an EXL3 module, as ExLlamaV3 reconstructs it (LinearEXL3.get_weight_tensor)"""
    prefix = "" if mod == "lm_head" else "model.language_model."
    trellis = st[prefix + mod + ".trellis"].to(device)
    suh = st[prefix + mod + ".suh"].to(device)
    svh = st[prefix + mod + ".svh"].to(device)
    k, n = trellis.shape[0] * 16, trellis.shape[1] * 16
    bits = trellis.shape[2] / 16
    w = torch.empty((k, n), dtype=torch.half, device=device)
    ext.reconstruct(w, trellis, float(bits) if not float(bits).is_integer() else int(bits), False, True)
    w = preapply_had_l_(w, 128)
    w *= suh.unsqueeze(1)
    w = preapply_had_r_(w, 128)
    w *= svh.unsqueeze(0)
    return w.float()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir")
    ap.add_argument("--tokens", type=int, default=7)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    st = load_safetensors(os.path.join(args.outdir, "st", "model-dense.safetensors"))
    os.makedirs(os.path.join(args.outdir, "dense-ref"), exist_ok=True)
    torch.manual_seed(11)
    for name, mods, out_re, in_re in DENSE:
        parts = []
        for mod, re_kind in zip(mods, out_re):
            prefix = "" if mod == "lm_head" else "model.language_model."
            if prefix + mod + ".trellis" not in st:
                parts = None
                break
            w = weight(st, mod, args.device)
            if re_kind == "rows":
                w = w[:, head_reorder(w.shape[1])]
            elif re_kind == "v_rows":
                k_dim = HEAD * N_K_HEADS
                idx = list(range(2 * k_dim)) + [2 * k_dim + i for i in head_reorder(w.shape[1] - 2 * k_dim)]
                w = w[:, idx]
            parts.append(w)
        if parts is None:
            print("%s: not in the test model" % name)
            continue
        w = torch.cat(parts, dim=1)
        if in_re == "rows":
            w = w[head_reorder(w.shape[0]), :]
        k, n = w.shape
        x = torch.randn(args.tokens, k, device=args.device) * 0.5
        x[::2, 137] += 60  # a dominant component, as a hidden state has
        y = x @ w
        with open(os.path.join(args.outdir, "dense-ref", name + ".bin"), "wb") as f:
            f.write(b"EXL3REF2" + struct.pack("<III", k, n, args.tokens) + x.cpu().numpy().astype("<f4").tobytes() + y.cpu().numpy().astype("<f4").tobytes())
        print("%-32s %5d x %-6d %d tokens, |y| %.3f" % (name, k, n, args.tokens, y.norm().item() / args.tokens ** 0.5))


if __name__ == "__main__":
    main()
