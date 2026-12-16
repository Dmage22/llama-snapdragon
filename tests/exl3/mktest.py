"""A small EXL3 "model" (2 layers, N experts) from the one real expert per quant, as local safetensors + a GGUF with
plain experts to convert, and ExLlamaV3's outputs for expert 0. mktest.py <ex dir> <exl3-experts.bin> <rate k2> <outdir>"""
import json, os, struct, sys
ex, vec, k2, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
NE = 20
os.makedirs(out + "/st", exist_ok=True)
rd = lambda n: open("%s/%s.bin" % (ex, n), "rb").read()
def roll(b, n):
    n %= len(b); return b[n:] + b[:n]
for layer in range(2):
    hdr, blobs, at = {}, [], 0
    for e in sorted(range(NE), key=str):
        for p, k, n in (("down_proj", 512, 2048), ("gate_proj", 2048, 512), ("up_proj", 2048, 512)):
            s = e + layer * NE
            for what, data, dt, sh in (("mul1", rd(p + ".mul1"), "I32", [1]), ("suh", roll(rd(p + ".suh"), 2 * 37 * s), "F16", [k]),
                                       ("svh", roll(rd(p + ".svh"), 2 * 41 * s), "F16", [n]), ("trellis", roll(rd(p + ".trellis"), 6 * 1013 * s), "I16", [k // 16, n // 16, 8 * k2])):
                hdr["model.language_model.layers.%d.mlp.experts.%d.%s.%s" % (layer, e, p, what)] = {"dtype": dt, "shape": sh, "data_offsets": [at, at + len(data)]}
                blobs.append(data); at += len(data)
    h = json.dumps(hdr).encode()
    open("%s/st/model-%05d.safetensors" % (out, layer), "wb").write(struct.pack("<Q", len(h)) + h + b"".join(blobs))
S = lambda s: struct.pack("<Q", len(s)) + s.encode()
ts, data = [], b""
for name, ne, ty, size in [("a.weight", (64, 3), 0, 768)] + [("blk.%d.ffn_%s_exps.weight" % (l, p), (*s, NE), 8, s[0] * s[1] * NE // 32 * 34) for l in range(2) for p, s in (("gate", (2048, 512)), ("up", (2048, 512)), ("down", (512, 2048)))] + [("z.weight", (33,), 0, 132)]:
    ts.append((name, ne, ty, len(data))); d = (name.encode() * (size // len(name) + 1))[:size] if not "exps" in name else bytes(size); data += d + bytes(-len(d) % 32)
hd = struct.pack("<4sIQQ", b"GGUF", 3, len(ts), 3) + S("general.architecture") + struct.pack("<I", 8) + S("llama") + S("t.arr") + struct.pack("<IIQ", 9, 8, 2) + S("x") + S("yy") + S("t.n") + struct.pack("<II", 4, 7)
for n, ne, ty, o in ts: hd += S(n) + struct.pack("<I%dQIQ" % len(ne), len(ne), *ne, ty, o)
open(out + "/plain.gguf", "wb").write(hd + bytes(-len(hd) % 32) + data)
f = open(vec, "rb"); assert f.read(8) == b"EXL3EXP1"; nc, _ = struct.unpack("<II", f.read(8))
for _ in range(nc):
    bits, hb, K, N, T, wb, sb, _ = struct.unpack("<8I", f.read(32)); f.seek(wb + sb, 1); x = f.read(T * K * 4); y = f.read(T * K * 4); f.seek(2 * T * K * 4, 1)
    if 2 * bits + hb == k2: open(out + "/ref.bin", "wb").write(b"EXL3REF1" + struct.pack("<II", T, K) + x + y)
