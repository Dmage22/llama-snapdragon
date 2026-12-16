#!/usr/bin/env python3
"""A small EXL3 "model" to test the loader with: 2 layers of N experts made from the one real expert of exl3-test's data
(rolled to give others), and, with --dense, layer 0's real dense matrices of a Hugging Face EXL3 model plus a slice of
its output head; as local safetensors, with a GGUF of plain tensors of the same names to convert, and ExLlamaV3's
outputs for expert 0 (ref.bin, from exl3-vectors.bin). Needs only the standard library; mkref.py adds the dense
references with ExLlamaV3 itself.

  mktest.py <expert dir> <exl3-vectors.bin> <rate k2> <outdir> [--dense owner/name@branch] [--head-cols N]
"""
import argparse
import json
import os
import re
import struct
import sys
import urllib.request

NE = 20
UA = {"User-Agent": "convert-exl3-weights/1.0"}
# layer 0's dense modules and the GGUF tensors they make (shapes: inputs, outputs, as in the GGUF)
DENSE = [
    ("blk.0.attn_qkv_gate.weight", ["layers.0.linear_attn.in_proj_qkv", "layers.0.linear_attn.in_proj_z"]),
    ("blk.0.ssm_out.weight", ["layers.0.linear_attn.out_proj"]),
    ("blk.0.ffn_gate_shexp.weight", ["layers.0.mlp.shared_expert.gate_proj"]),
    ("blk.0.ffn_up_shexp.weight", ["layers.0.mlp.shared_expert.up_proj"]),
    ("blk.0.ffn_down_shexp.weight", ["layers.0.mlp.shared_expert.down_proj"]),
    ("output.weight", ["lm_head"]),
]


def get(url, first=None, n=None):
    h = dict(UA)
    if n is not None:
        h["Range"] = "bytes=%d-%d" % (first, first + n - 1)
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
        return r.read()


def get_big(url, first, n):
    out = bytearray()
    while len(out) < n:
        out += get(url, first + len(out), min(64 << 20, n - len(out)))
    return bytes(out)


def write_safetensors(path, tensors):
    """tensors: {name: (dtype, shape, bytes)}"""
    hdr, blobs, at = {}, [], 0
    for name, (dt, sh, data) in tensors.items():
        hdr[name] = {"dtype": dt, "shape": sh, "data_offsets": [at, at + len(data)]}
        blobs.append(data)
        at += len(data)
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for b in blobs:
            f.write(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("expert_dir")
    ap.add_argument("vectors")
    ap.add_argument("k2", type=int)
    ap.add_argument("out")
    ap.add_argument("--dense", help="owner/name@branch of an EXL3 model whose layer 0 dense matrices and head to take")
    ap.add_argument("--head-cols", type=int, default=16384, help="outputs of the head to keep (a multiple of 512)")
    args = ap.parse_args()
    ex, vec, k2, out = args.expert_dir, args.vectors, args.k2, args.out
    os.makedirs(out + "/st", exist_ok=True)
    rd = lambda n: open("%s/%s.bin" % (ex, n), "rb").read()

    def roll(b, n):
        n %= len(b)
        return b[n:] + b[:n]

    for layer in range(2):
        tensors = {}
        for e in sorted(range(NE), key=str):
            for p, k, n in (("down_proj", 512, 2048), ("gate_proj", 2048, 512), ("up_proj", 2048, 512)):
                s = e + layer * NE
                base = "model.language_model.layers.%d.mlp.experts.%d.%s." % (layer, e, p)
                tensors[base + "mul1"] = ("I32", [], rd(p + ".mul1"))
                tensors[base + "suh"] = ("F16", [k], roll(rd(p + ".suh"), 2 * 37 * s))
                tensors[base + "svh"] = ("F16", [n], roll(rd(p + ".svh"), 2 * 41 * s))
                tensors[base + "trellis"] = ("I16", [k // 16, n // 16, 8 * k2], roll(rd(p + ".trellis"), 6 * 1013 * s))
        write_safetensors("%s/st/model-%05d.safetensors" % (out, layer), tensors)

    dense_shapes = {}  # gguf name -> (k, n)
    if args.dense:
        repo, br = args.dense.split("@")
        files = sorted(f["path"] for f in json.loads(get("https://huggingface.co/api/models/%s/tree/%s" % (repo, br))) if f["path"].endswith(".safetensors"))
        where = {}
        for f in files:
            url = "https://huggingface.co/%s/resolve/%s/%s" % (repo, br, f)
            n = struct.unpack("<Q", get(url, 0, 8))[0]
            for key, v in json.loads(get(url, 8, n)).items():
                where[re.sub(r"^model\.language_model\.", "", key)] = (url, 8 + n, v)
        tensors = {}
        for gname, mods in DENSE:
            k = n_sum = 0
            for mod in mods:
                pieces = {}
                for what in ("trellis", "suh", "svh", "mul1"):
                    url, base, v = where[mod + "." + what]
                    a, b = v["data_offsets"]
                    print("  %s.%s %s %s, %.1f MB" % (mod, what, v["dtype"], v["shape"], (b - a) / 1e6), flush=True)
                    pieces[what] = (v["dtype"], list(v["shape"]), get_big(url, base + a, b - a))
                kt, nt, bits8 = pieces["trellis"][1]
                if mod == "lm_head" and args.head_cols < nt * 16:  # the first columns only: every row of tiles is cut
                    keep = args.head_cols // 16
                    row = nt * bits8 * 2
                    data = pieces["trellis"][2]
                    pieces["trellis"] = ("I16", [kt, keep, bits8], b"".join(data[i * row:i * row + keep * bits8 * 2] for i in range(kt)))
                    pieces["svh"] = ("F16", [args.head_cols], pieces["svh"][2][:args.head_cols * 2])
                    nt = keep
                prefix = "" if mod == "lm_head" else "model.language_model."
                for what, piece in pieces.items():
                    tensors[prefix + mod + "." + what] = piece
                k = kt * 16
                n_sum += nt * 16
            dense_shapes[gname] = (k, n_sum)
        write_safetensors("%s/st/model-dense.safetensors" % out, tensors)

    # the plain GGUF: the names and shapes the converter looks for, with the hparams that set the head reorder
    S = lambda s: struct.pack("<Q", len(s)) + s.encode()
    ts, data = [], b""
    plain = [("a.weight", (64, 3), 0, 768)]
    plain += [("blk.%d.ffn_%s_exps.weight" % (l, p), (*s, NE), 8, s[0] * s[1] * NE // 32 * 34) for l in range(2) for p, s in (("gate", (2048, 512)), ("up", (2048, 512)), ("down", (512, 2048)))]
    plain += [(name, (k, n), 1, k * n * 2) for name, (k, n) in dense_shapes.items()]
    plain += [("z.weight", (33,), 0, 132)]
    for name, ne, ty, size in plain:
        ts.append((name, ne, ty, len(data)))
        d = (name.encode() * (size // len(name) + 1))[:size] if ty == 0 else bytes(size)
        data += d + bytes(-len(d) % 32)
    kv = [S("general.architecture") + struct.pack("<I", 8) + S("qwen4exp"), S("t.arr") + struct.pack("<IIQ", 9, 8, 2) + S("x") + S("yy"), S("t.n") + struct.pack("<II", 4, 7)]
    for key, val in (("ssm.group_count", 16), ("ssm.time_step_rank", 32), ("ssm.state_size", 128), ("embedding_length", 2048)):
        kv.append(S("qwen4exp." + key) + struct.pack("<II", 4, val))
    hd = struct.pack("<4sIQQ", b"GGUF", 3, len(ts), len(kv)) + b"".join(kv)
    for n, ne, ty, o in ts:
        hd += S(n) + struct.pack("<I%dQIQ" % len(ne), len(ne), *ne, ty, o)
    open(out + "/plain.gguf", "wb").write(hd + bytes(-len(hd) % 32) + data)

    # ExLlamaV3's outputs for expert 0 of this rate, from exl3-test's expert vectors (EXL3EXP1; its decode vectors,
    # EXL3VEC1, hold no outputs, so with those there is no ref.bin and the dense references of mkref.py stand in)
    with open(vec, "rb") as f:
        magic = f.read(8)
        if magic != b"EXL3EXP1":
            print("%s is %s, not EXL3EXP1: no ref.bin" % (vec, magic))
        else:
            nc, _ = struct.unpack("<II", f.read(8))
            for _ in range(nc):
                bits, hb, K, N, T, wb, sb, _ = struct.unpack("<8I", f.read(32))
                f.seek(wb + sb, 1)
                x = f.read(T * K * 4)
                y = f.read(T * K * 4)
                f.seek(2 * T * K * 4, 1)
                if 2 * bits + hb == k2:
                    open(out + "/ref.bin", "wb").write(b"EXL3REF1" + struct.pack("<II", T, K) + x + y)
    print("wrote %s: st/, plain.gguf%s" % (out, ", ref.bin" if os.path.exists(out + "/ref.bin") else ""))


if __name__ == "__main__":
    main()
