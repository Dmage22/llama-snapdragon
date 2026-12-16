// Does ExLlamaV3's order of scales and transforms give the original weights back? e_k through the pipeline = row k of W
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
namespace at { struct Half { uint16_t x; struct B{}; static constexpr B from_bits(){return B();} constexpr Half():x(0){} constexpr Half(uint16_t v,B):x(v){} operator float() const { __fp16 f; memcpy(&f,&x,2); return f; } }; }
namespace c10 { using at::Half; }
#include "exllama_scalar.h"
template<class T> std::vector<T> rd(std::string p){FILE*f=fopen(p.c_str(),"rb");if(!f){perror(p.c_str());exit(1);}fseek(f,0,2);std::vector<T> v(ftell(f)/sizeof(T));rewind(f);if(fread(v.data(),sizeof(T),v.size(),f)!=v.size())exit(1);fclose(f);return v;}
int main(int c,char**v){std::string d=v[1],o=v[2];
 for(std::string m:{"gate","up","down"}){auto t=rd<uint16_t>(d+"/"+m+"_proj.trellis.bin");auto su=rd<at::Half>(d+"/"+m+"_proj.suh.bin"),sv=rd<at::Half>(d+"/"+m+"_proj.svh.bin");auto W=rd<float>(o+"/"+m+".f32");
  MoeCpuMatrix M{t.data(),su.data(),sv.data(),nullptr,(int)su.size(),(int)sv.size(),0,0,0};int k=M.k,n=M.n,k2=t.size()*16/((size_t)k*n/2);M.bits=k2/2;M.hb=k2&1;
  double e=0,s=0;std::vector<float> x(4*k),y(4*n);
  for(int r=0;r<k;r+=4){std::fill(x.begin(),x.end(),0.f);for(int i=0;i<4;i++){float*b=&x[i*k+(r+i)/128*128];b[(r+i)%128]=half_to_float(su[r+i]);hadamard_128_scalar(b);for(int j=0;j<128;j++)b[j]*=HAD_SCALE;}
   PreparedIn in{x.data()};run_tiles_scalar(M,in,y.data(),4,0,n/16);
   for(int i=0;i<4;i++)for(int b=0;b<n;b+=128)hadamard_128_scalar(&y[i*n+b]);
   for(int i=0;i<4;i++)for(int j=0;j<n;j++){double q=y[i*n+j]*HAD_SCALE*half_to_float(sv[j]),w=W[(size_t)j*k+r+i];e+=(q-w)*(q-w);s+=w*w;}
   if(r>=124)break;}
  printf("%-5s %d%s bits %dx%d: relative error %.4f (first 128 inputs)\n",m.c_str(),M.bits,M.hb?".5":"",k,n,sqrt(e/s));}}
