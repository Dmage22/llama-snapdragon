"""List the safetensors shards of one branch of the EXL3 model and find the shard and byte ranges
holding layer 0 expert 0's gate/up/down tensors (trellis, suh, svh), reading only each shard's header
with HTTP Range requests. Usage: hf_locate.py <branch> <out.json>"""
import json, struct, sys, urllib.request

REPO = "turboderp/Qwen4-35B-A3B-exl3"
branch, out = sys.argv[1], sys.argv[2]
UA = {"User-Agent": "exl3-npu-test/0.1"}

def get(url, rng=None):
    h = dict(UA)
    if rng: h["Range"] = "bytes=%d-%d" % rng
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r:
        return r.read()

files = json.loads(get("https://huggingface.co/api/models/%s/tree/%s" % (REPO, branch)))
shards = sorted(f["path"] for f in files if f["path"].endswith(".safetensors"))
print("shards:", len(shards), "total GB:", round(sum(f["size"] for f in files if f["path"].endswith(".safetensors")) / 2**30, 2))

want_prefix = "model.language_model.layers.0.mlp.experts.0."
found = {}
for s in shards:
    url = "https://huggingface.co/%s/resolve/%s/%s" % (REPO, branch, s)
    n = struct.unpack("<Q", get(url, (0, 7)))[0]
    hdr = json.loads(get(url, (8, 8 + n - 1)))
    for k, v in hdr.items():
        if k.startswith(want_prefix):
            a, b = v["data_offsets"]
            found[k] = {"shard": s, "url": url, "dtype": v["dtype"], "shape": v["shape"],
                        "start": 8 + n + a, "end": 8 + n + b - 1}
    print(s, "header", n, "bytes,", len(hdr), "tensors, matches so far", len(found))
    if len(found) >= 12:
        break

json.dump(found, open(out, "w"), indent=1)
for k in sorted(found):
    v = found[k]
    print(k.replace(want_prefix, ""), v["dtype"], v["shape"], v["end"] - v["start"] + 1, "bytes")
