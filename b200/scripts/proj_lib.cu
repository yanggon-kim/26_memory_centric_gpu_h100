#include <cstdlib>
#include <cstdio>
// P2 projection kernels: y[B,out] = x[B,in] * W[out,in]^T + bias, BF16, B<=8.
// Family A: cuBLASLt algorithms enumerated per SM-count target. Family B: "frag", a custom kernel that
// streams weights pre-packed in mma fragment order, so weight reads need no shared-memory staging.
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>
typedef unsigned u32; typedef unsigned short u16;
static thread_local char err[256];
#define LT(x) do{cublasStatus_t r=(x);if(r){snprintf(err,256,"cublas %d %s",(int)r,#x);return -1;}}while(0)
extern "C" const char*proj_error(){return err;}

// ---------------- family A ----------------
struct Lt{cublasLtMatmulDesc_t d;cublasLtMatrixLayout_t A,B,C;cublasLtMatmulAlgo_t algo;size_t ws;std::string name;};
static std::vector<Lt> lts; static cublasLtHandle_t H=nullptr;
// Appends distinct algorithms; returns how many were added. targets: SM counts given to the heuristic.
extern "C" int lt_enumerate(int in,int out,int batch,int bias,const int*targets,int nt,int per){
  if(!H)LT(cublasLtCreate(&H));
  std::set<std::string> seen; int added=0;
  for(int t=0;t<nt;t++){
    cublasLtMatmulDesc_t d;LT(cublasLtMatmulDescCreate(&d,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    cublasOperation_t T=CUBLAS_OP_T;LT(cublasLtMatmulDescSetAttribute(d,CUBLASLT_MATMUL_DESC_TRANSA,&T,sizeof T));
    if(targets[t]>0){int s=targets[t];LT(cublasLtMatmulDescSetAttribute(d,CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET,&s,sizeof s));}
    if(bias){cublasLtEpilogue_t e=CUBLASLT_EPILOGUE_BIAS;LT(cublasLtMatmulDescSetAttribute(d,CUBLASLT_MATMUL_DESC_EPILOGUE,&e,sizeof e));
      cudaDataType_t bt=CUDA_R_16BF;LT(cublasLtMatmulDescSetAttribute(d,CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,&bt,sizeof bt));}
    cublasLtMatrixLayout_t A,B,C;LT(cublasLtMatrixLayoutCreate(&A,CUDA_R_16BF,in,out,in));LT(cublasLtMatrixLayoutCreate(&B,CUDA_R_16BF,in,batch,in));LT(cublasLtMatrixLayoutCreate(&C,CUDA_R_16BF,out,batch,out));
    cublasLtMatmulPreference_t p;LT(cublasLtMatmulPreferenceCreate(&p));size_t mw=(size_t)32<<20;LT(cublasLtMatmulPreferenceSetAttribute(p,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&mw,sizeof mw));
    std::vector<cublasLtMatmulHeuristicResult_t> r(per);int n=0;
    if(cublasLtMatmulAlgoGetHeuristic(H,d,A,B,C,C,p,per,r.data(),&n)!=CUBLAS_STATUS_SUCCESS)n=0;
    for(int i=0;i<n;i++){
      int v[9]={0};const cublasLtMatmulAlgoConfigAttributes_t at[9]={CUBLASLT_ALGO_CONFIG_ID,CUBLASLT_ALGO_CONFIG_TILE_ID,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,CUBLASLT_ALGO_CONFIG_STAGES_ID,CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID,CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};
      size_t w;std::string s="lt";for(int j=0;j<9;j++){cublasLtMatmulAlgoConfigGetAttribute(&r[i].algo,at[j],&v[j],sizeof(int),&w);s+=(j?".":":")+std::to_string(v[j]);}
      if(!seen.insert(s).second)continue;
      lts.push_back({d,A,B,C,r[i].algo,r[i].workspaceSize,s+"@"+std::to_string(targets[t])+"#"+std::to_string(i)});added++;
    }
    cublasLtMatmulPreferenceDestroy(p);
  }
  return added;
}
// Exact configuration: copy of heuristic result `seed` with explicit fields, validated by cublasLtMatmulAlgoCheck.
// f = {id,tile,splitK,reduction,swizzle,custom,stages,inner,cluster}. Returns index, or -2 when unsupported.
extern "C" int lt_exact(int seed,int in,int out,int batch,int bias,int target,const int*f){
  if(!H)LT(cublasLtCreate(&H));
  cublasLtMatmulDesc_t d;LT(cublasLtMatmulDescCreate(&d,CUBLAS_COMPUTE_32F,CUDA_R_32F));
  cublasOperation_t T=CUBLAS_OP_T;LT(cublasLtMatmulDescSetAttribute(d,CUBLASLT_MATMUL_DESC_TRANSA,&T,sizeof T));
  if(target>0)LT(cublasLtMatmulDescSetAttribute(d,CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET,&target,sizeof target));
  if(bias){cublasLtEpilogue_t e=CUBLASLT_EPILOGUE_BIAS;LT(cublasLtMatmulDescSetAttribute(d,CUBLASLT_MATMUL_DESC_EPILOGUE,&e,sizeof e));
    cudaDataType_t bt=CUDA_R_16BF;LT(cublasLtMatmulDescSetAttribute(d,CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,&bt,sizeof bt));}
  cublasLtMatrixLayout_t A,B,C;LT(cublasLtMatrixLayoutCreate(&A,CUDA_R_16BF,in,out,in));LT(cublasLtMatrixLayoutCreate(&B,CUDA_R_16BF,in,batch,in));LT(cublasLtMatrixLayoutCreate(&C,CUDA_R_16BF,out,batch,out));
  cublasLtMatmulAlgo_t a;
  auto drop=[&](){cublasLtMatrixLayoutDestroy(A);cublasLtMatrixLayoutDestroy(B);cublasLtMatrixLayoutDestroy(C);cublasLtMatmulDescDestroy(d);return -2;};
  a=lts[seed].algo;
  const cublasLtMatmulAlgoConfigAttributes_t at[9]={CUBLASLT_ALGO_CONFIG_ID,CUBLASLT_ALGO_CONFIG_TILE_ID,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,CUBLASLT_ALGO_CONFIG_STAGES_ID,CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID,CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};
  std::string s="ltx";for(int j=0;j<9;j++)s+=(j?".":":")+std::to_string(f[j]);
  for(int j=1;j<9;j++){int cur=-1;size_t w;   // some fields are read-only for some algorithms: set only what differs
    bool got=cublasLtMatmulAlgoConfigGetAttribute(&a,at[j],&cur,sizeof(int),&w)==CUBLAS_STATUS_SUCCESS;
    if(got?cur==f[j]:f[j]==0)continue;   // lt_enumerate prints 0 for fields the library does not expose
    if(cublasLtMatmulAlgoConfigSetAttribute(&a,at[j],&f[j],sizeof(int))!=CUBLAS_STATUS_SUCCESS){if(getenv("LTX_DEBUG"))printf("set %d=%d (is %d) failed\n",j,f[j],cur);return drop();}}
  cublasLtMatmulHeuristicResult_t r;if(cublasLtMatmulAlgoCheck(H,d,A,B,C,C,&a,&r)!=CUBLAS_STATUS_SUCCESS){if(getenv("LTX_DEBUG"))printf("check failed\n");return drop();}
  lts.push_back({d,A,B,C,a,r.workspaceSize,s+"@"+std::to_string(target)});return (int)lts.size()-1;
}
extern "C" size_t lt_workspace(int i){return lts[i].ws;}
extern "C" int lt_total(){return (int)lts.size();}
extern "C" const char*lt_name(int i){return lts[i].name.c_str();}
extern "C" int lt_run(int i,void*st,const void*W,const void*x,const void*bias,void*y,void*ws,size_t wsb){
  Lt&l=lts[i];if(l.ws>wsb){snprintf(err,256,"workspace");return -1;}
  if(bias)LT(cublasLtMatmulDescSetAttribute(l.d,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&bias,sizeof bias));
  float a=1,b=0;LT(cublasLtMatmul(H,l.d,&a,W,l.A,x,l.B,&b,y,l.C,y,l.C,&l.algo,ws,l.ws,(cudaStream_t)st));return 0;
}
// ---------------- family B ----------------
// Packed layout: [M tile][K tile][32 lanes] of uint4 = the four A registers of m16n8k16.
__global__ void packK(const u16*W,int in,int out,uint4*P){
  int KT=in/16,MT=(out+127)/128*8;
  for(size_t i=blockIdx.x*256ull+threadIdx.x;i<(size_t)MT*KT*32;i+=gridDim.x*256ull){
    int l=i%32,kt=(i/32)%KT,mt=(i/32)/KT,r=mt*16+(l>>2),j=kt*16+2*(l&3);
    auto g=[&](int row,int col)->u32{if(row>=out)return 0;const u16*p=W+(size_t)row*in+col;return p[0]|((u32)p[1]<<16);};
    P[i]=make_uint4(g(r,j),g(r+8,j),g(r,j+8),g(r+8,j+8));
  }
}
__device__ __forceinline__ void mma(float4&c,const uint4&a,u32 b0,u32 b1){
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(c.x),"+f"(c.y),"+f"(c.z),"+f"(c.w):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}
__device__ __forceinline__ u16 bf(float f){u32 b=__float_as_uint(f);b+=0x7fff+((b>>16)&1);return b>>16;}
template<int U>__global__ void fragK(const uint4*P,const u16*x,const u16*bias,u16*y,float*acc,u32*cnt,int in,int out,int B,int S){
  extern __shared__ __align__(16) u32 sm[];
  const int KT=in>>4,g=blockIdx.x/S,s=blockIdx.x%S,k0=(long long)KT*s/S,k1=(long long)KT*(s+1)/S,Kc=k1-k0;
  const int lane=threadIdx.x&31,w=threadIdx.x>>5;
  const uint4*wp=P+((size_t)(g*8+w)*KT+k0)*32+lane; uint4 q[U];
#pragma unroll
  for(int u=0;u<U;u++)q[u]=wp[(size_t)(u<Kc?u:Kc-1)*32];      // weight stream starts before x arrives
  for(int i=threadIdx.x;i<16*Kc;i+=256){int c=i/(2*Kc),h=i%(2*Kc);uint4 v=make_uint4(0,0,0,0);
    if(c<B)v=*(const uint4*)(x+(size_t)c*in+k0*16+h*8);
    *(uint4*)&sm[(h>>1)*64+c*8+(h&1)*4]=v;}
  __syncthreads();
  float4 c=make_float4(0,0,0,0);const int bo=(lane>>2)*8+(lane&3);
  for(int k=0;k<Kc;k+=U){
#pragma unroll
    for(int u=0;u<U;u++)if(k+u<Kc){const u32*b=sm+(k+u)*64+bo;mma(c,q[u],b[0],b[4]);int n=k+u+U;if(n<Kc)q[u]=wp[(size_t)n*32];}
  }
  const int col=2*(lane&3),row=w*16+(lane>>2);
  if(S==1){float*f=(float*)sm;__syncthreads();f[col*128+row]=c.x;f[(col+1)*128+row]=c.y;f[col*128+row+8]=c.z;f[(col+1)*128+row+8]=c.w;__syncthreads();}
  else{
    float*a=acc+(size_t)g*1024;atomicAdd(a+col*128+row,c.x);atomicAdd(a+(col+1)*128+row,c.y);atomicAdd(a+col*128+row+8,c.z);atomicAdd(a+(col+1)*128+row+8,c.w);
    __threadfence();__syncthreads();
    if(threadIdx.x==0)sm[0]=atomicAdd(cnt+g,1u);
    __syncthreads();if(sm[0]!=(u32)S-1)return;__threadfence();
  }
  const int cc=threadIdx.x>>5,r=lane*4;float4 v;
  if(S==1)v=*(float4*)((float*)sm+cc*128+r);
  else{float4*a=(float4*)(acc+(size_t)g*1024+cc*128+r);v=*a;*a=make_float4(0,0,0,0);if(threadIdx.x==0)cnt[g]=0;}
  const int R=g*128+r;
  if(cc<B&&R<out){float4 e=make_float4(0,0,0,0);
    if(bias){ushort4 z=*(const ushort4*)(bias+R);e=make_float4(__uint_as_float((u32)z.x<<16),__uint_as_float((u32)z.y<<16),__uint_as_float((u32)z.z<<16),__uint_as_float((u32)z.w<<16));}
    *(ushort4*)(y+(size_t)cc*out+R)=make_ushort4(bf(v.x+e.x),bf(v.y+e.y),bf(v.z+e.z),bf(v.w+e.w));}
}
extern "C" size_t frag_packed_bytes(int in,int out){return (size_t)((out+127)/128*8)*(in/16)*512;}
extern "C" int frag_pack(void*st,const void*W,int in,int out,void*P){packK<<<4096,256,0,(cudaStream_t)st>>>((const u16*)W,in,out,(uint4*)P);return (int)cudaGetLastError();}
// acc: zeroed float[groups*1024]; cnt: zeroed u32[groups]. The kernel restores both to zero.
extern "C" int frag_run(void*st,const void*P,const void*x,const void*bias,void*y,void*acc,void*cnt,int in,int out,int B,int S,int U){
  int G=(out+127)/128,KT=in/16;if(B>8||in%16||out%4||S<1||S>KT)return -2;
  size_t smb=(size_t)((KT+S-1)/S)*256;if(smb<4096)smb=4096;
  auto f=U==4?fragK<4>:U==8?fragK<8>:fragK<12>;
  if(smb>49152)cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,(int)smb);
  f<<<G*S,256,smb,(cudaStream_t)st>>>((const uint4*)P,(const u16*)x,(const u16*)bias,(u16*)y,(float*)acc,(u32*)cnt,in,out,B,S);
  return (int)cudaGetLastError();
}
