// P0 probe: Green Context SM restriction evidence (%smid) and a checked streaming read.
// Reports no timings. Usage: sm_probe [requested_sm ...]; "sm_probe read" runs only the read.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CU(x) do{CUresult r=(x);if(r!=CUDA_SUCCESS){const char*n="?";cuGetErrorName(r,&n);printf("{\"error\":\"%s\",\"call\":\"%s\"}\n",n,#x);exit(2);}}while(0)
#define RT(x) do{cudaError_t r=(x);if(r!=cudaSuccess){printf("{\"error\":\"%s\",\"call\":\"%s\"}\n",cudaGetErrorName(r),#x);exit(2);}}while(0)
constexpr int WORDS=32;  // SM IDs 0..1023, so gaps in the ID range are safe
__global__ void smidKernel(unsigned*bits,unsigned*maxid){
  unsigned id,nsm; asm volatile("mov.u32 %0, %%smid;":"=r"(id)); asm volatile("mov.u32 %0, %%nsmid;":"=r"(nsm));
  if(threadIdx.x==0){ if(id<WORDS*32) atomicOr(&bits[id>>5],1u<<(id&31)); atomicMax(maxid,nsm);}
  long long t=clock64(); while(clock64()-t<200000);  // stay resident so all SMs fill
}
__global__ void initKernel(unsigned*a,size_t n){
  for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x)a[i]=(unsigned)(i*2654435761ull);
}
__global__ void streamRead(const unsigned*a,size_t n,unsigned long long*out){
  unsigned long long s=0;
  for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x)s+=a[i];
  atomicAdd(out,s);
}
static int readCheck(){
  size_t n=(size_t)1<<29; // 2 GiB, far beyond the 126 MB L2
  unsigned*a;unsigned long long*o,h=0,e=0; RT(cudaMalloc(&a,n*4));RT(cudaMalloc(&o,8));RT(cudaMemset(o,0,8));
  initKernel<<<4096,256>>>(a,n); streamRead<<<4096,256>>>(a,n,o); RT(cudaGetLastError());
  RT(cudaMemcpy(&h,o,8,cudaMemcpyDeviceToHost));
  for(size_t i=0;i<n;i++)e+=(unsigned)(i*2654435761ull);
  printf("{\"probe\":\"stream_read\",\"useful_bytes\":%zu,\"sum\":%llu,\"expected\":%llu,\"ok\":%s}\n",n*4,h,e,h==e?"true":"false");
  return h==e?0:1;
}
static void marker(const char*label,int req,cudaStream_t st,CUgreenCtx g){
  unsigned*b,*m,hb[WORDS],hm=0; RT(cudaMalloc(&b,sizeof hb));RT(cudaMalloc(&m,4));
  RT(cudaMemset(b,0,sizeof hb));RT(cudaMemset(m,0,4));
  for(int r=0;r<5;r++)smidKernel<<<148*64,256,0,st>>>(b,m);
  RT(cudaGetLastError());RT(cudaStreamSynchronize(st));
  RT(cudaMemcpy(hb,b,sizeof hb,cudaMemcpyDeviceToHost));RT(cudaMemcpy(&hm,m,4,cudaMemcpyDeviceToHost));
  CUdevResource sr;memset(&sr,0,sizeof sr);CU(cuStreamGetDevResource((CUstream)st,&sr,CU_DEV_RESOURCE_TYPE_SM));
  CUgreenCtx sg=nullptr;CU(cuStreamGetGreenCtx((CUstream)st,&sg));
  int c=0;for(unsigned w:hb)c+=__builtin_popcount(w);
  printf("{\"probe\":\"smid\",\"label\":\"%s\",\"requested\":%d,\"stream_granted\":%u,\"stream_ctx_matches\":%s,\"observed\":%d,\"nsmid\":%u,\"ids\":[",label,req,sr.sm.smCount,sg==g?"true":"false",c,hm);
  bool f=true;for(int i=0;i<WORDS*32;i++)if(hb[i>>5]>>(i&31)&1){printf(f?"%d":",%d",i);f=false;}
  printf("]}\n");RT(cudaFree(b));RT(cudaFree(m));
}
int main(int c,char**v){
  RT(cudaSetDevice(0)); RT(cudaFree(nullptr));
  if(c>1&&!strcmp(v[1],"read"))return readCheck();
  CUdevice d;CU(cuCtxGetDevice(&d)); CUdevResource full;memset(&full,0,sizeof full);
  CU(cuDeviceGetDevResource(d,&full,CU_DEV_RESOURCE_TYPE_SM));
  printf("{\"probe\":\"device\",\"sm\":%u,\"min_partition\":%u,\"alignment\":%u}\n",full.sm.smCount,full.sm.minSmPartitionSize,full.sm.smCoscheduledAlignment);
  cudaStream_t n;RT(cudaStreamCreate(&n));marker("native",full.sm.smCount,n,nullptr);
  for(int i=1;i<c;i++){
    int q=atoi(v[i]);unsigned groups=1;CUdevResource part,rem;memset(&part,0,sizeof part);memset(&rem,0,sizeof rem);
    CUresult r=cuDevSmResourceSplitByCount(&part,&groups,&full,&rem,0,q);
    if(r!=CUDA_SUCCESS||!groups){const char*e="?";cuGetErrorName(r,&e);printf("{\"probe\":\"smid\",\"requested\":%d,\"error\":\"%s\",\"groups\":%u}\n",q,e,groups);continue;}
    CUdevResourceDesc desc;CU(cuDevResourceGenerateDesc(&desc,&part,1));
    CUgreenCtx g;CU(cuGreenCtxCreate(&g,desc,d,CU_GREEN_CTX_DEFAULT_STREAM));
    CUstream s;CU(cuGreenCtxStreamCreate(&s,g,CU_STREAM_NON_BLOCKING,0));
    marker("green",q,(cudaStream_t)s,g);CU(cuStreamDestroy(s));CU(cuGreenCtxDestroy(g));
  }
  return 0;
}
