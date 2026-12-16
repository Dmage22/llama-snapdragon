# ExLlamaV3's own scalar functions, cut out of its sources word for word (they are x86-only files with
# libtorch types, so they do not compile here as they are) -> exllama_scalar.h
import re,sys
R=sys.argv[1]; c=open(R+"/moe_mul1_common.h").read(); s=open(R+"/moe_mul1_scalar.cpp").read(); p=open(R+"/moe_mul1_prep.cpp").read(); h=open(R+"/moe_mul1.h").read()
def cut(t,a,b):
    i=t.index(a); j=t.index(b,i); return t[i:j]
o=["// Cut by extract.py from turboderp-org/exllamav3 (MIT), exllamav3_ext/cpu/moe_mul1_{common.h,scalar.cpp,prep.cpp}, moe_mul1.h\n"]
o.append(cut(h,"struct MoeCpuMatrix","struct MoeCpuLayer"))
for a,b in (("constexpr uint32_t MUL1_MULT","constexpr int MAX_M"),("constexpr int MAX_M","// int8 activations resolve"),
            ("inline float half_to_float","// ----"),("constexpr std::array<uint16_t, 256> make_tc_perm()","constexpr std::array<uint16_t, 256> make_tc_perm_inv"),
            ("constexpr int rate_k2","// Rows (2p, 2p + 1)"),("inline uint32_t load_u32_","// ----")):
    o.append(cut(c,a,b))
o.append("struct PreparedIn { float * tin; };\n")
o.append(cut(s,"template <int bits, bool hb>","} // namespace\n"))
o.append(cut(s,"void run_tiles_scalar","} // namespace exl3_moe_cpu"))
o.append(cut(p,"void hadamard_128_scalar","M1_TARGET_AVX2"))
open(sys.argv[2],"w").write("\n".join(o))
