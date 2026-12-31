// P4: controllable load on the SMs left over by the victim's Green Context, in the same process.
// Modes: 0 HBM stream (rate set by spin delay), 1 register-only FMA, 2 L2-resident reads.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
typedef unsigned u32; typedef unsigned long long u64;
static char err[200];
#define CU(x) do{CUresult r=(x);if(r){const char*n;cuGetErrorName(r,&n);snprintf(err,200,"%s %s",n,#x);return -1;}}while(0)
#define RT(x) do{cudaError_t r=(x);if(r){snprintf(err,200,"%s %s",cudaGetErrorName(r),#x);return -1;}}while(0)
extern "C" const char*helper_error(){return err;}
static CUgreenCtx gv,gh;static CUstream sv,sh;static u32*buf,*hbuf,*bits,*sink;static u64*moved;static volatile u32*stop;static u32*stopd,*dstop;static size_t N=(size_t)8<<30;static int hs,vs;
__global__ void loadK(const uint4*a,u32 chunks,int mode,u32 delay,volatile u32*stop,volatile u32*dstop,u64*moved,u32*bits,u32*sink){
  if(threadIdx.x==0){u32 id;asm volatile("mov.u32 %0, %%smid;":"=r"(id));atomicOr(&bits[id>>5],1u<<(id&31));}
  u32 s=0,k=0,span=chunks/gridDim.x,base=blockIdx.x*span;u64 n=0;float f=threadIdx.x,g=1.0001f;
  // Only block 0 / thread 0 reads the host flag, at most every ~50 us; all others poll its copy in device memory.
  bool poll=blockIdx.x==0&&threadIdx.x==0;long long tp=0;
  while(!*dstop){
    if(poll&&clock64()-tp>100000){tp=clock64();if(*stop)*dstop=1;}
    for(int it=0;it<16;it++){
      if(mode==1){for(int i=0;i<256;i++){f=fmaf(f,g,.5f);g=fmaf(g,.999f,.001f);}}
      else{const uint4*p=a+(size_t)(base+k)*1024+threadIdx.x;uint4 v0=p[0],v1=p[256],v2=p[512],v3=p[768];s+=v0.x^v1.y^v2.z^v3.w^v0.w^v1.x^v2.y^v3.z;if(++k==span)k=0;n+=16384;}
      if(delay){long long t=clock64();while(clock64()-t<delay);}
    }
  }
  if(threadIdx.x==0)atomicAdd(moved,n);atomicAdd(sink,s+(u32)f+(u32)g);
}
__global__ void readK(const uint4*a,u32 chunks,u32*o){u32 s=0;for(u32 c=blockIdx.x;c<chunks;c+=gridDim.x){const uint4*p=a+(size_t)c*1024+threadIdx.x;uint4 v0=p[0],v1=p[256],v2=p[512],v3=p[768];s+=v0.x+v0.y+v0.z+v0.w+v1.x+v1.y+v1.z+v1.w+v2.x+v2.y+v2.z+v2.w+v3.x+v3.y+v3.z+v3.w;}atomicAdd(o,s);}
__global__ void fmaK(float*o,int n){float a=threadIdx.x,b=a+1,c=a+2,d=a+3;for(int i=0;i<n;i++){a=fmaf(a,.999f,b);b=fmaf(b,.999f,c);c=fmaf(c,.999f,d);d=fmaf(d,.999f,a);}if(a+b+c+d==1.2345f)o[0]=a;}
__global__ void smidK(u32*b){u32 id;asm volatile("mov.u32 %0, %%smid;":"=r"(id));if(threadIdx.x==0)atomicOr(&b[id>>5],1u<<(id&31));long long t=clock64();while(clock64()-t<100000);}
// Splits the device once: first group = victim, remainder = helper. Returns the helper SM count.
extern "C" int helper_init(int victim,void**vstream,void**vctx,int*granted){
  CUdevice d;CU(cuCtxGetDevice(&d));CUdevResource full,p,rem;memset(&full,0,sizeof full);memset(&p,0,sizeof p);memset(&rem,0,sizeof rem);unsigned g=1;
  CU(cuDeviceGetDevResource(d,&full,CU_DEV_RESOURCE_TYPE_SM));CU(cuDevSmResourceSplitByCount(&p,&g,&full,&rem,0,victim));
  CUdevResourceDesc a,b;CU(cuDevResourceGenerateDesc(&a,&p,1));CU(cuGreenCtxCreate(&gv,a,d,CU_GREEN_CTX_DEFAULT_STREAM));
  CU(cuDevResourceGenerateDesc(&b,&rem,1));CU(cuGreenCtxCreate(&gh,b,d,CU_GREEN_CTX_DEFAULT_STREAM));
  CU(cuGreenCtxStreamCreate(&sv,gv,CU_STREAM_NON_BLOCKING,0));CU(cuGreenCtxStreamCreate(&sh,gh,CU_STREAM_NON_BLOCKING,0));
  RT(cudaMalloc(&buf,N));RT(cudaMalloc(&hbuf,N));RT(cudaMemset(hbuf,1,N));RT(cudaMalloc(&bits,512));RT(cudaMalloc(&moved,8));RT(cudaMalloc(&sink,64));RT(cudaMalloc(&dstop,4));RT(cudaMemset(buf,1,N));RT(cudaMemset(bits,0,512));
  RT(cudaHostAlloc((void**)&stop,4,cudaHostAllocMapped));RT(cudaHostGetDevicePointer((void**)&stopd,(void*)stop,0));
  smidK<<<148*32,256,0,(cudaStream_t)sv>>>(bits+32);RT(cudaGetLastError());CU(cuStreamSynchronize(sv));
  CUcontext c;CU(cuCtxFromGreenCtx(&c,gv));*vstream=(void*)sv;*vctx=(void*)c;*granted=vs=p.sm.smCount;hs=rem.sm.smCount;return hs;
}
extern "C" int helper_start(int mode,u32 delay){*stop=0;RT(cudaMemsetAsync(moved,0,8,(cudaStream_t)sh));RT(cudaMemsetAsync(dstop,0,4,(cudaStream_t)sh));
  loadK<<<hs*4,256,0,(cudaStream_t)sh>>>((uint4*)hbuf,(mode==2?(size_t)16<<20:N)/16384,mode,delay,stopd,dstop,moved,bits,sink);RT(cudaGetLastError());return 0;}
extern "C" long long helper_stop(){*stop=1;CU(cuStreamSynchronize(sh));u64 m;RT(cudaMemcpyAsync(&m,moved,8,cudaMemcpyDeviceToHost,(cudaStream_t)sh));CU(cuStreamSynchronize(sh));return (long long)m;}
// Victim-side ceilings under the present load. Returns TB/s (HBM read) or TFLOP/s (scalar FMA).
extern "C" double victim_ceiling(int kind){cudaStream_t s=(cudaStream_t)sv;cudaEvent_t a,b;cudaEventCreate(&a);cudaEventCreate(&b);float ms;double w;
  for(int r=0;r<3;r++){cudaEventRecord(a,s);
    if(kind==0){for(int i=0;i<2;i++)readK<<<vs*8,256,0,s>>>((uint4*)buf,N/16384,sink);w=2.0*N/1e9;}else{fmaK<<<vs*4,256,0,s>>>((float*)sink,20000);w=(double)vs*4*256*20000*8/1e9;}
    cudaEventRecord(b,s);cudaEventSynchronize(b);cudaEventElapsedTime(&ms,a,b);}
  cudaEventDestroy(a);cudaEventDestroy(b);return cudaGetLastError()?-1:w/ms;}
extern "C" int helper_ids(u32*out){CU(cuStreamSynchronize(sh));RT(cudaMemcpyAsync(out,bits,256,cudaMemcpyDeviceToHost,(cudaStream_t)sh));CU(cuStreamSynchronize(sh));return 0;}
