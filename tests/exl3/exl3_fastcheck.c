// exl3-fast.h run on the CPU (HVX intrinsics emulated) against the ExLlamaV3 vectors
#include <stdio.h>
#include <stdlib.h>
#include <malloc.h>
#include <string.h>
#include "exl3-fast.h"
static void*xr(FILE*f,size_t n){void*p=memalign(128,(n+255)&~127ul);if(fread(p,1,n,f)!=n)exit(2);return p;}
int main(int c,char**v){FILE*f=fopen(v[1],"rb");char m[8];uint32_t n,z;fread(m,1,8,f);fread(&n,4,1,f);fread(&z,4,1,f);int bad=0;(void)c;
 for(uint32_t i=0;i<n;i++){char nm[33]={0};uint32_t h[8];fread(nm,1,32,f);fread(h,4,8,f);void*pk=xr(f,h[4]);int8_t*x=xr(f,h[5]);free(xr(f,h[6]));int32_t*acc=xr(f,h[7]);
  int b=h[0],hb=h[1],tk=h[2],tn=h[3];exl3_gemv_fn fn=exl3_gemv_for(b,hb);if(!fn){printf("%-18s rate %d%s: no fast kernel\n",nm,b,hb?".5":"");continue;}
  uint8_t*in=memalign(128,h[4]+128);if(exl3_repack32(pk,b,hb,tk,tn,in))exit(3);int32_t*xp=malloc(64*tk);for(int k=0;k<16*tk;k++)xp[k]=exl3_xrep(x[k]);
  int w=0;for(int cg=0;cg<tn/32;cg++){_Alignas(128) int32_t p[512];fn((const HVX_Vector*)(in+(size_t)cg*tk*exl3_words32(b,hb)*128),xp,tk,p);for(int l=0;l<32;l++)for(int q=0;q<16;q++)w+=p[q*32+l]!=acc[(cg*32+l)*16+q];}
  printf("%-18s rate %d%s %dx%d: %s\n",nm,b,hb?".5":"",16*tk,16*tn,w?"WRONG":"ok");bad+=!!w;}
 printf("%d wrong\n",bad);return bad;}
