# layer 0 expert 0 of the original Qwen weights, by byte range -> orig/{gate,up,down}.f32
import json,struct,urllib.request,sys,os
UA={"User-Agent":"exl3-npu-test/0.1"}
def get(u,r=None):
    h=dict(UA)
    if r:h["Range"]="bytes=%d-%d"%r
    return urllib.request.urlopen(urllib.request.Request(u,headers=h),timeout=120).read()
R="https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"; P="model.language_model.layers.0.mlp.experts."
ix=json.loads(get(R+"model.safetensors.index.json"))["weight_map"]; out=sys.argv[1]; os.makedirs(out,exist_ok=True)
for nm in("gate_up_proj","down_proj"):
    u=R+ix[P+nm]; n=struct.unpack("<Q",get(u,(0,7)))[0]; h=json.loads(get(u,(8,7+n)))[P+nm]
    a,b=h["data_offsets"]; one=(b-a)//h["shape"][0]; print(nm,h["dtype"],h["shape"],one)
    d=get(u,(8+n+a,8+n+a+one-1)); assert h["dtype"]=="BF16" and len(d)==one
    f=bytearray(2*one); f[2::4]=d[0::2]; f[3::4]=d[1::2]
    if nm=="down_proj": open(out+"/down.f32","wb").write(f)      # [2048 out][512 in]
    else:
        open(out+"/gate.f32","wb").write(f[:len(f)//2]); open(out+"/up.f32","wb").write(f[len(f)//2:])
