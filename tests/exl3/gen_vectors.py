"""Make the EXL3 decode test vectors on the PC, checked against ExLlamaV3's own GPU kernel.

For each case (the three real expert matrices fetched by hf_fetch.py, plus random tiles at every rate
ExLlamaV3 supports) the script:
  1. decodes the packed trellis with a NumPy port of ExLlamaV3's scalar decoder into the integer
     codebook sums (0..1020; the weight is (sum - 510) * k_inv),
  2. runs ExLlamaV3's CUDA `reconstruct` on the same data, inverts its fp16 output back to the sums
     and checks the two agree bit for bit (and that the fp16 can be reproduced from the sums exactly),
  3. makes a random int8 activation vector x and the exact integer GEMV acc[n] = sum_k x[k] * sums[k][n],
and writes everything to one vector file the C checker (PC) and the phone tool read.

Usage: gen_vectors.py <expert-dir from hf_fetch.py> <out.bin>
"""
import json, os, struct, sys
import numpy as np
import torch
from exllamav3.ext import exllamav3_ext as ext

MULT = 0x83DCD12D
K_INV = float(np.array([0x1EEE], dtype=np.uint16).view(np.float16)[0])   # 0.00677...
K_BIAS = float(np.array([0xC931], dtype=np.uint16).view(np.float16)[0])  # -10.39...


def tc_perm():
    p = np.zeros(256, dtype=np.int32)
    for t in range(32):
        r0 = (t % 4) * 2; r1 = r0 + 1; r2 = r0 + 8; r3 = r0 + 9
        c0 = t // 4; c1 = c0 + 8
        p[t * 8 + 0] = r0 * 16 + c0; p[t * 8 + 1] = r1 * 16 + c0
        p[t * 8 + 2] = r2 * 16 + c0; p[t * 8 + 3] = r3 * 16 + c0
        p[t * 8 + 4] = r0 * 16 + c1; p[t * 8 + 5] = r1 * 16 + c1
        p[t * 8 + 6] = r2 * 16 + c1; p[t * 8 + 7] = r3 * 16 + c1
    return p


PERM = tc_perm()


def rate_k2(bits, hb):
    return 2 * bits + (1 if hb else 0)


def state_end(bits, hb, t):
    return (((t + 1) * rate_k2(bits, hb)) >> 1) + 128 * rate_k2(bits, hb)


def decode_sums_np(packed_i16, bits, hb):
    """packed_i16: int16 [tiles_k, tiles_n, 8*rate_k2]. Returns uint16 sums [tiles_k*16, tiles_n*16]."""
    tk, tn, u16s = packed_i16.shape
    assert u16s == 8 * rate_k2(bits, hb), (u16s, bits, hb)
    words32 = u16s // 2
    words = np.ascontiguousarray(packed_i16).view(np.uint16).view(np.uint32).reshape(tk, tn, words32).astype(np.uint64)
    out = np.zeros((tk * 16, tn * 16), dtype=np.uint16)
    for t in range(256):
        e = state_end(bits, hb, t)
        i0 = ((e - 16) >> 5) % words32
        i1 = ((e - 1) >> 5) % words32
        s = ((e - 1) // 32 + 1) * 32 - e
        merged = (words[:, :, i0] << np.uint64(32)) | words[:, :, i1]
        state = (merged >> np.uint64(s)) & np.uint64(0xFFFF)
        x = (state * np.uint64(MULT)) & np.uint64(0xFFFFFFFF)
        sm = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24)
        r, c = divmod(int(PERM[t]), 16)
        out[r::16, c::16] = sm.astype(np.uint16)
    return out


def exllama_sums(packed_i16, bits, hb):
    k = packed_i16.shape[0] * 16
    n = packed_i16.shape[1] * 16
    packed = torch.from_numpy(np.ascontiguousarray(packed_i16)).cuda()
    unpacked = torch.zeros((k, n), dtype=torch.float16, device="cuda")
    ext.reconstruct(unpacked, packed, float(bits) + (0.5 if hb else 0.0), False, True)
    v = unpacked.cpu().numpy()
    sums = np.rint((v.astype(np.float32) - np.float32(K_BIAS)) / np.float32(K_INV)).astype(np.int64) - 1024
    assert sums.min() >= 0 and sums.max() <= 1020, (sums.min(), sums.max())
    # the fp16 value must come back exactly from the sum: fp32 (1024+sum)*k_inv + k_bias rounded once
    back = ((sums + 1024).astype(np.float32) * np.float32(K_INV) + np.float32(K_BIAS)).astype(np.float16)
    assert np.array_equal(back.view(np.uint16), v.view(np.uint16)), "fp16 reproduction mismatch"
    return sums.astype(np.uint16)


def main():
    expert_dir, out_path = sys.argv[1], sys.argv[2]
    shapes = json.load(open(os.path.join(expert_dir, "shapes.json")))
    rng = np.random.default_rng(20261215)
    cases = []

    for proj in ("gate_proj", "up_proj", "down_proj"):
        shp = shapes[proj + ".trellis"]["shape"]
        bits = shp[2] // 16
        hb = (shp[2] % 16) != 0
        packed = np.fromfile(os.path.join(expert_dir, proj + ".trellis.bin"), dtype=np.int16).reshape(shp)
        cases.append(("expert0." + proj, bits, hb, packed))

    for bits, hb in [(1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0)]:
        tk, tn = 16, 32  # k = 256, n = 512
        packed = rng.integers(0, 65536, size=(tk, tn, 8 * rate_k2(bits, hb)), dtype=np.uint32).astype(np.uint16).view(np.int16)
        cases.append(("random.%g" % (bits + 0.5 * hb), bits, hb, packed))

    out = open(out_path, "wb")
    out.write(b"EXL3VEC1" + struct.pack("<II", len(cases), 0))
    side = []
    for name, bits, hb, packed in cases:
        sums_np = decode_sums_np(packed, bits, hb)
        sums_ex = exllama_sums(packed, bits, hb)
        assert np.array_equal(sums_np, sums_ex), "NumPy decoder disagrees with ExLlamaV3 on " + name
        k, n = sums_np.shape
        x = rng.integers(-127, 128, size=k, dtype=np.int64)
        acc = (x[:, None] * sums_np.astype(np.int64)).sum(axis=0)
        assert np.abs(acc).max() < 2**31
        pb = np.ascontiguousarray(packed).tobytes()
        xb = x.astype(np.int8).tobytes()
        sb = np.ascontiguousarray(sums_np).tobytes()
        ab = acc.astype(np.int32).tobytes()
        out.write(name.encode().ljust(32, b"\0"))
        out.write(struct.pack("<IIII", bits, int(hb), packed.shape[0], packed.shape[1]))
        out.write(struct.pack("<IIII", len(pb), len(xb), len(sb), len(ab)))
        out.write(pb); out.write(xb); out.write(sb); out.write(ab)
        side.append({"name": name, "bits": bits, "hb": int(hb), "k": k, "n": n,
                     "sum_mean": float(sums_np.mean()), "acc0": int(acc[0]), "acc_last": int(acc[-1])})
        print("%-20s %s%s k=%d n=%d  checked against ExLlamaV3: identical; sums mean %.1f" %
              (name, bits, ".5" if hb else "", k, n, sums_np.mean()))
    out.close()
    json.dump(side, open(out_path + ".json", "w"), indent=1)
    print("wrote", out_path, os.path.getsize(out_path), "bytes")


if __name__ == "__main__":
    main()
