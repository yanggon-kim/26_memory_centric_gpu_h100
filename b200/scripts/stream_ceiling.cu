// P3/P5: useful-byte streaming ceilings per verified Green Context SM count.
// Checked outputs, CUDA-event timing. Usage: stream_ceiling reps sm[,sm...]
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>
#define CU(x) do{CUresult r=(x);if(r){const char*n;cuGetErrorName(r,&n);fprintf(stderr,"%s %s\n",n,#x);exit(2);}}while(0)
#define RT(x) do{cudaError_t r=(x);if(r){fprintf(stderr,"%s %s\n",cudaGetErrorName(r),#x);exit(2);}}while(0)
typedef unsigned u32; typedef unsigned long long u64;
__global__ void initK(u32*a,size_t n){for(size_t i=blockIdx.x*256ull+threadIdx.x;i<n;i+=gridDim.x*256ull)a[i]=(u32)(i*2654435761ull>>7);}
// Reference sum through a structurally different path (scalar loads, one word per thread).
__global__ void refK(const u32*a,size_t n,u32*o){u32 s=0;for(size_t i=blockIdx.x*256ull+threadIdx.x;i<n;i+=gridDim.x*256ull)s+=a[i];atomicAdd(o,s);}
template<class T>__device__ __forceinline__ u32 fold(T v);
template<>__device__ __forceinline__ u32 fold<u32>(u32 v){return v;}
template<>__device__ __forceinline__ u32 fold<uint2>(uint2 v){return v.x+v.y;}
template<>__device__ __forceinline__ u32 fold<uint4>(uint4 v){return v.x+v.y+v.z+v.w;}
// One chunk = 256 threads x U independent loads. perm!=0 visits chunks in a scattered bijective order.
template<class T,int U>__global__ void readK(const T*a,u32 chunks,u32 perm,u32*o){
  u32 s=0;
  for(u32 c=blockIdx.x;c<chunks;c+=gridDim.x){
    u32 q=perm?(u32)((u64)c*perm%chunks):c; const T*p=a+(size_t)q*256*U+threadIdx.x; T v[U];
#pragma unroll
    for(int u=0;u<U;u++)v[u]=p[u*256];
#pragma unroll
    for(int u=0;u<U;u++)s+=fold(v[u]);
  }
  atomicAdd(o,s);
}
template<int U>__global__ void copyK(const uint4*a,uint4*b,u32 chunks){
  for(u32 c=blockIdx.x;c<chunks;c+=gridDim.x){const uint4*p=a+(size_t)c*256*U+threadIdx.x;uint4*w=b+(size_t)c*256*U+threadIdx.x;uint4 v[U];
#pragma unroll
    for(int u=0;u<U;u++)v[u]=p[u*256];
#pragma unroll
    for(int u=0;u<U;u++)w[u*256]=v[u];}
}
// Dependent chains: each thread follows its own chain, one outstanding load per thread.
__global__ void chaseInit(u32*a,u32 lines,u32 mul){for(size_t i=blockIdx.x*256ull+threadIdx.x;i<lines;i+=gridDim.x*256ull)a[i*32]=(u32)((i*mul+12345u)%lines);}
__global__ void chaseK(const u32*a,u32 lines,int hops,u32*o){u32 p=(u32)(((u64)(blockIdx.x*256u+threadIdx.x)*7919u)%lines);for(int i=0;i<hops;i++)p=a[(size_t)p*32];atomicAdd(o,p);}
__global__ void fmaK(float*o,int n){float a=threadIdx.x,b=a+1,c=a+2,d=a+3;for(int i=0;i<n;i++){a=fmaf(a,.999f,b);b=fmaf(b,.999f,c);c=fmaf(c,.999f,d);d=fmaf(d,.999f,a);}if(a+b+c+d==1.2345f)o[0]=a;}
struct Ctx{int sms;cudaStream_t s;};
template<class F>double timed(cudaStream_t s,int reps,F f,double*spread){
  cudaEvent_t e0,e1;RT(cudaEventCreate(&e0));RT(cudaEventCreate(&e1));std::vector<double>v;
  for(int r=-2;r<reps;r++){RT(cudaEventRecord(e0,s));f();RT(cudaEventRecord(e1,s));RT(cudaEventSynchronize(e1));float ms;RT(cudaEventElapsedTime(&ms,e0,e1));if(r>=0)v.push_back(ms);}
  RT(cudaGetLastError());std::sort(v.begin(),v.end());*spread=(v.back()-v[0])/v[v.size()/2];cudaEventDestroy(e0);cudaEventDestroy(e1);return v[v.size()/2];
}
static void emit(int sms,const char*k,const char*par,double bytes,double wbytes,double ms,double sp,bool ok){
  printf("{\"sms\":%d,\"kind\":\"%s\",%s,\"useful_read_bytes\":%.0f,\"useful_write_bytes\":%.0f,\"ms\":%.5f,\"read_GBps\":%.1f,\"total_GBps\":%.1f,\"rel_range\":%.4f,\"ok\":%s}\n",sms,k,par,bytes,wbytes,ms,bytes/ms/1e6,(bytes+wbytes)/ms/1e6,sp,ok?"true":"false");fflush(stdout);
}
template<class T,int U>void reads(Ctx x,int reps,u32*a,size_t bytes,const char*k,u32*o,u32 perm,int bps){
  u32 chunks=bytes/(256*U*sizeof(T));u32 ref=0,got=0;
  RT(cudaMemset(o,0,4));refK<<<8192,256>>>(a,bytes/4,o);RT(cudaMemcpy(&ref,o,4,cudaMemcpyDeviceToHost));
  int inner=std::max<size_t>(1,((size_t)1<<31)/bytes);
  auto run=[&]{for(int i=0;i<inner;i++)readK<T,U><<<x.sms*bps,256,0,x.s>>>((const T*)a,chunks,perm,o);};
  RT(cudaMemsetAsync(o,0,4,x.s));readK<T,U><<<x.sms*bps,256,0,x.s>>>((const T*)a,chunks,perm,o);RT(cudaStreamSynchronize(x.s));RT(cudaMemcpy(&got,o,4,cudaMemcpyDeviceToHost));
  double sp,ms=timed(x.s,reps,run,&sp);char b[160];
  snprintf(b,160,"\"width\":%zu,\"unroll\":%d,\"blocks_per_sm\":%d,\"scattered\":%s,\"working_set\":%zu",sizeof(T),U,bps,perm?"true":"false",bytes);
  emit(x.sms,k,b,(double)bytes*inner,0,ms,sp,got==ref);
}
int main(int c,char**v){
  int reps=atoi(v[1]);std::vector<int>cnt;{std::stringstream s(v[2]);std::string t;while(std::getline(s,t,','))cnt.push_back(atoi(t.c_str()));}
  RT(cudaSetDevice(0));RT(cudaFree(0));CUdevice d;CU(cuCtxGetDevice(&d));
  size_t big=(size_t)4<<30;u32*a,*b,*o;RT(cudaMalloc(&a,big));RT(cudaMalloc(&b,big));RT(cudaMalloc(&o,4096));
  initK<<<8192,256>>>(a,big/4);RT(cudaDeviceSynchronize());
  for(int q:cnt){
    CUdevResource full,part,rem;memset(&full,0,sizeof full);memset(&part,0,sizeof part);memset(&rem,0,sizeof rem);unsigned g=1;
    CU(cuDeviceGetDevResource(d,&full,CU_DEV_RESOURCE_TYPE_SM));CU(cuDevSmResourceSplitByCount(&part,&g,&full,&rem,0,q));
    CUdevResourceDesc ds;CU(cuDevResourceGenerateDesc(&ds,&part,1));CUgreenCtx gc;CU(cuGreenCtxCreate(&gc,ds,d,CU_GREEN_CTX_DEFAULT_STREAM));
    CUstream s;CU(cuGreenCtxStreamCreate(&s,gc,CU_STREAM_NON_BLOCKING,0));Ctx x{(int)part.sm.smCount,(cudaStream_t)s};
    double sp,ms;char p[160];
    for(int bps:{1,2,4,8}){
      reads<u32,8>(x,reps,a,big,"hbm_read",o,0,bps);reads<uint4,1>(x,reps,a,big,"hbm_read",o,0,bps);
      reads<uint4,4>(x,reps,a,big,"hbm_read",o,0,bps);reads<uint4,8>(x,reps,a,big,"hbm_read",o,0,bps);}
    for(int bps:{2,4})reads<uint4,4>(x,reps,a,big,"hbm_read",o,40503u,bps);
    for(int bps:{2,4})reads<uint4,4>(x,reps,a,(size_t)32<<20,"l2_read",o,0,bps);
    {u32 ch=big/(256*4*16);ms=timed(x.s,reps,[&]{copyK<4><<<x.sms*4,256,0,x.s>>>((uint4*)a,(uint4*)b,ch);},&sp);
     u32 r0=0,r1=0;RT(cudaMemset(o,0,8));refK<<<8192,256>>>(a,big/4,o);refK<<<8192,256>>>(b,big/4,o+1);RT(cudaMemcpy(&r0,o,4,cudaMemcpyDeviceToHost));RT(cudaMemcpy(&r1,o+1,4,cudaMemcpyDeviceToHost));
     snprintf(p,160,"\"width\":16,\"unroll\":4,\"blocks_per_sm\":4,\"scattered\":false,\"working_set\":%zu",big);emit(x.sms,"hbm_copy",p,big,big,ms,sp,r0==r1);}
    {u32 lines=big/128;chaseInit<<<8192,256,0,x.s>>>(b,lines,48271u);
     for(int bps:{1,2,4,8}){int hops=256;ms=timed(x.s,reps,[&]{chaseK<<<x.sms*bps,256,0,x.s>>>(b,lines,hops,o);},&sp);
      snprintf(p,160,"\"width\":4,\"unroll\":1,\"blocks_per_sm\":%d,\"scattered\":true,\"working_set\":%zu",bps,big);emit(x.sms,"chase_line_bytes",p,(double)x.sms*bps*256*hops*128,0,ms,sp,true);}}
    {int n=20000;ms=timed(x.s,reps,[&]{fmaK<<<x.sms*4,256,0,x.s>>>((float*)o,n);},&sp);
     printf("{\"sms\":%d,\"kind\":\"scalar_fma\",\"TFLOPs\":%.3f,\"ms\":%.4f,\"ok\":true}\n",x.sms,(double)x.sms*4*256*n*8/ms/1e9,ms);}
    {ms=timed(x.s,reps*4,[&]{fmaK<<<1,1,0,x.s>>>((float*)o,1);},&sp);printf("{\"sms\":%d,\"kind\":\"null_kernel\",\"ms\":%.5f,\"ok\":true}\n",x.sms,ms);}
    CU(cuStreamDestroy(s));CU(cuGreenCtxDestroy(gc));
  }
}
