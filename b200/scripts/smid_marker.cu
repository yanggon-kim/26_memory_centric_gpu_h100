// Diagnostic only: launch a %smid bitmap kernel on a caller-supplied stream (also inside graph capture).
#include <cuda_runtime.h>
__global__ void smidMark(unsigned*bits){
  unsigned id; asm volatile("mov.u32 %0, %%smid;":"=r"(id));
  if(threadIdx.x==0&&id<1024)atomicOr(&bits[id>>5],1u<<(id&31));
  long long t=clock64();while(clock64()-t<100000);
}
extern "C" int smid_mark(void*stream,unsigned*bits){
  smidMark<<<148*32,256,0,(cudaStream_t)stream>>>(bits); return (int)cudaGetLastError();
}
