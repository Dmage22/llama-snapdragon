"""Fetch the tensors listed by hf_locate.py (byte ranges of one safetensors shard) into one directory,
one raw file per tensor. Usage: hf_fetch.py <located.json> <outdir>"""
import json, os, sys, urllib.request

located, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
UA = {"User-Agent": "exl3-npu-test/0.1"}
for k, v in sorted(json.load(open(located)).items()):
    name = k.split(".experts.0.")[1]  # gate_proj.trellis etc.
    path = os.path.join(outdir, name + ".bin")
    want = v["end"] - v["start"] + 1
    if os.path.exists(path) and os.path.getsize(path) == want:
        print("have", name, want)
        continue
    req = urllib.request.Request(v["url"], headers=dict(UA, Range="bytes=%d-%d" % (v["start"], v["end"])))
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    assert len(data) == want, (name, len(data), want)
    open(path, "wb").write(data)
    print("got", name, v["dtype"], v["shape"], want)
json.dump({k.split(".experts.0.")[1]: {"dtype": v["dtype"], "shape": v["shape"]} for k, v in json.load(open(located)).items()},
          open(os.path.join(outdir, "shapes.json"), "w"), indent=1)
