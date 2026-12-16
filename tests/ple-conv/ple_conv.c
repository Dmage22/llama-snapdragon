// The PLE convolution both ways (im2col + mul_mat, and one product per tap): same numbers? how long?  t [T] [seqs] [repeats]; -DHTP: on HTP0
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#define K 4
#define D 3
#define C 8192
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1e6+t.tv_nsec/1e3;}
static struct ggml_tensor*oldf(struct ggml_context*c,struct ggml_tensor*w,struct ggml_tensor*p,int64_t T,int64_t S){
  struct ggml_tensor*p2=ggml_reshape_3d(c,p,p->ne[0],1,C*S),*ks=ggml_new_tensor_2d(c,GGML_TYPE_F32,K,1);
  struct ggml_tensor*im=ggml_im2col(c,ks,p2,1,0,0,0,D,0,false,GGML_TYPE_F32);
  struct ggml_tensor*y=ggml_mul_mat(c,w,ggml_reshape_4d(c,im,K,T,C,S));
  return ggml_reshape_3d(c,ggml_cont(c,ggml_permute(c,y,2,1,0,3)),C,T,S);}
static struct ggml_tensor*newf(struct ggml_context*c,struct ggml_tensor*w,struct ggml_tensor*p,int64_t T,int64_t S){
  struct ggml_tensor*wk=ggml_cont(c,ggml_transpose(c,ggml_cast(c,ggml_reshape_2d(c,w,K,C),GGML_TYPE_F32))),*px=ggml_cont(c,ggml_transpose(c,p)),*o=0;
  for(int64_t k=0;k<K;k++){struct ggml_tensor*y=ggml_mul(c,ggml_view_3d(c,px,C,T,S,px->nb[1],px->nb[2],k*D*px->nb[1]),ggml_view_1d(c,wk,C,k*wk->nb[1]));o=o?ggml_add(c,o,y):y;}
  return o;}
int main(int n,char**a){
  int64_t T=n>1?atoi(a[1]):1,S=n>2?atoi(a[2]):1;int rep=n>3?atoi(a[3]):1,L=K*D-D+T,i,f;
#ifdef HTP
  ggml_backend_load_all(); ggml_backend_dev_t d=ggml_backend_dev_by_name("HTP0"); if(!d){puts("no HTP0");return 1;} ggml_backend_t b=ggml_backend_dev_init(d,NULL);
#else
  ggml_backend_t b=ggml_backend_cpu_init();
#endif
  struct ggml_init_params ip={1<<20,NULL,true};struct ggml_context*cw=ggml_init(ip);
  struct ggml_tensor*w=ggml_new_tensor_3d(cw,GGML_TYPE_F16,K,1,C),*p=ggml_new_tensor_3d(cw,GGML_TYPE_F32,L,C,S);
  ggml_backend_buffer_t wb=ggml_backend_alloc_ctx_tensors(cw,b);(void)wb;
  ggml_fp16_t*wd=malloc(K*C*2);float*pd=malloc(4L*L*C*S),*ref=calloc(C*T*S,4),*out[2];srand(1);
  for(i=0;i<K*C;i++)wd[i]=ggml_fp32_to_fp16(rand()/(float)RAND_MAX-.5f);
  for(long j=0;j<(long)L*C*S;j++)pd[j]=4*(rand()/(float)RAND_MAX-.5f);
  const char*rw=getenv("PLE_WEIGHTS");  // folder with ple_conv1d.bin and ple_norm_conv.bin: the model's weights, normal input times the norm
  if(rw){char q[512];float nw[C];snprintf(q,512,"%s/ple_conv1d.bin",rw);FILE*h=fopen(q,"rb");if(!h||fread(wd,2,K*C,h)!=K*C)return 1;fclose(h);
    snprintf(q,512,"%s/ple_norm_conv.bin",rw);h=fopen(q,"rb");if(!h||fread(nw,4,C,h)!=C)return 1;fclose(h);
    for(long j=0;j<(long)L*C*S;j++)pd[j]=nw[(j/L)%C]*sqrt(-2*log((rand()+1.)/(RAND_MAX+1.)))*cos(6.2831853*(rand()/(double)RAND_MAX));}
  ggml_backend_tensor_set(w,wd,0,ggml_nbytes(w));ggml_backend_tensor_set(p,pd,0,ggml_nbytes(p));
  for(long s=0;s<S;s++)for(long t=0;t<T;t++)for(long c=0;c<C;c++){double v=0;for(int k=0;k<K;k++)v+=(double)ggml_fp16_to_fp32(wd[c*K+k])*pd[s*L*C+c*L+t+k*D];ref[(s*T+t)*C+c]=v;}
  int bad=0;
  for(f=0;f<2;f++){struct ggml_context*c=ggml_init(ip);struct ggml_tensor*y=(f?newf:oldf)(c,w,p,T,S);struct ggml_cgraph*g=ggml_new_graph(c);ggml_build_forward_expand(g,y);
    int miss=0;for(i=0;i<ggml_graph_n_nodes(g);i++)if(!ggml_backend_supports_op(b,ggml_graph_node(g,i))){printf("not supported: %s\n",ggml_op_desc(ggml_graph_node(g,i)));miss=1;}
    if(miss){bad=1;continue;}
    ggml_gallocr_t ga=ggml_gallocr_new(ggml_backend_get_default_buffer_type(b));ggml_gallocr_alloc_graph(ga,g);size_t sz=ggml_gallocr_get_buffer_size(ga,0);
    double best=1e18;for(i=0;i<rep;i++){double q=now();ggml_backend_graph_compute(b,g);q=now()-q;if(q<best)best=q;}
    out[f]=malloc(ggml_nbytes(y));if(y->type!=GGML_TYPE_F32){puts("output type");return 1;}ggml_backend_tensor_get(y,out[f],0,ggml_nbytes(y));
    double m=0,se=0,sr=0;for(long j=0;j<C*T*S;j++){double e=fabs(out[f][j]-ref[j]);if(!(e<=m))m=e;se+=e*e;sr+=(double)ref[j]*ref[j];}
    if(!(sqrt(se/sr)<5e-3))bad=1;printf("T %ld seqs %ld %s: max error %.2e, rms error / rms %.2e, %.0f us, %.1f MiB\n",(long)T,(long)S,f?"new":"old",m,sqrt(se/sr),best,sz/1048576.);}
  puts(bad?"FAILED":"ok");return bad;}
