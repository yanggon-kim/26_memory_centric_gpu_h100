// Single-kernel grouped-query attention for one decode token per request (BF16, head dim 128, 64-token KV pages).
// Started from the reviewer's gqa4096.cu (fragment mappings are theirs). Changes: any KV length per request, GROUP query heads per
// KV head as a template (7B 7, 14B/32B 5, 1.5B 6), a ring of SLOTS 4 KB tiles per warp for deeper prefetch, 16-warp blocks,
// KV split across blocks (split>1) merged by the last block to finish, so no second launch or cluster is needed,
// and register limits chosen so that 4-warp blocks fit four per SM and 8-warp blocks two per SM.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math_constants.h>
typedef unsigned short u16; typedef unsigned int u32; typedef long long i64;
#define F __device__ __forceinline__
constexpr unsigned ALL=0xffffffffu; constexpr int D=128, TB=16*D*2, PS=132;
F u32 pack(float a,float b){return (u32)__bfloat16_as_ushort(__float2bfloat16_rn(a))|((u32)__bfloat16_as_ushort(__float2bfloat16_rn(b))<<16);}
F float gmax(float x){
#pragma unroll
  for(int d=4;d<=16;d<<=1)x=fmaxf(x,__shfl_xor_sync(ALL,x,d));return x;}
F float gsum(float x){
#pragma unroll
  for(int d=4;d<=16;d<<=1)x+=__shfl_xor_sync(ALL,x,d);return x;}
F void mma(float4&c,const uint4&a,u32 b0,u32 b1){asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":"+f"(c.x),"+f"(c.y),"+f"(c.z),"+f"(c.w):"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));}
F u32 toff(int row,int vec){return (u32)((row*16+(vec^((row&7)^(row>>3))))*16);}   // bank swizzle inside a 16x128 tile
F void issue(u32 dst,const u16*src,i64 ts,int lane){int vec=lane&15,par=lane>>4;
#pragma unroll
  for(int i=0;i<8;i++){int row=2*i+par;const u16*p=src+(i64)row*ts+vec*8;asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dst+toff(row,vec)),"l"(p):"memory");}
  asm volatile("cp.async.commit_group;":::"memory");}
template<int N> F void waitg(){asm volatile("cp.async.wait_group %0;"::"n"(N):"memory");}
F uint4 ldk(u32 base,int d,int lane){uint4 a;u32 p=base+toff(2*(lane&7)+((lane>>3)&1),2*d+(lane>>4));asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"r"(p):"memory");return a;}
F uint4 ldv(u32 base,int d,int lane){uint4 a;u32 p=base+toff((lane&7)+8*(lane>>4),2*d+((lane>>3)&1));asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];":"=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"r"(p):"memory");return a;}
F void pfrag(float p0,float p1,float p2,float p3,int lane,u32&b0,u32&b1){u32 e=pack(p0,p2),o=pack(p1,p3);int s=4*(lane&3)+(lane>>3);
  u32 e0=__shfl_sync(ALL,e,s),o0=__shfl_sync(ALL,o,s),e1=__shfl_sync(ALL,e,s+16),o1=__shfl_sync(ALL,o,s+16);bool odd=lane&4;b0=odd?o0:e0;b1=odd?o1:e1;}
constexpr int smemBytes(int W,int S){int a=W*S*TB,b=W*8*PS*4+W*8*8;return a>b?a:b;}

template<int W,int S,int G,bool MS>   // MS: KV split across blocks; compiled separately so the unsplit path pays nothing
__global__ __launch_bounds__(W*32,W==4?4:W==8?2:1)
void gqaK(const u16*__restrict__ q,const u16*__restrict__ k,const u16*__restrict__ v,const int*__restrict__ pt,const int*__restrict__ lens,u16*__restrict__ out,int hkv,int pts,i64 ps,i64 ts,i64 hs,float scale,int split_,float*__restrict__ gp,int*__restrict__ cnt){
  extern __shared__ __align__(16) unsigned char smem[];
  int lane=threadIdx.x&31,warp=threadIdx.x>>5,split=MS?split_:1,grp=blockIdx.x/split,part_i=blockIdx.x%split,b=grp/hkv,kh=grp%hkv,vw=part_i*W+warp,VW=split*W; const int*pages=pt+(i64)b*pts;
  int len=lens[b],T=(len+15)>>4,mine=T>vw?(T-vw+VW-1)/VW:0,N=2*mine;   // stream: K0,V0,K1,V1,...
  u32 base=(u32)__cvta_generic_to_shared(smem+warp*S*TB);
  const u16*kb=k+(i64)kh*hs,*vb=v+(i64)kh*hs;
  auto fetch=[&](int n,int slot){int t=(n>>1)*VW+vw;i64 o=(i64)pages[t>>2]*ps+(i64)((t&3)*16)*ts;issue(base+slot*TB,((n&1)?vb:kb)+o,ts,lane);};
#pragma unroll
  for(int n=0;n<S;n++)if(n<N)fetch(n,n);
  int qi=lane>>2;const u16*qp=q+((i64)b*hkv*G+kh*G+qi)*D;u32 qr[16];
#pragma unroll
  for(int d=0;d<8;d++){int o=d*16+2*(lane&3);qr[2*d]=qr[2*d+1]=0;if(qi<G){qr[2*d]=*(const u32*)(qp+o);qr[2*d+1]=*(const u32*)(qp+o+8);}}
  float4 acc[8];
#pragma unroll
  for(int d=0;d<8;d++)acc[d]=make_float4(0.f,0.f,0.f,0.f);
  int h0=2*(lane&3),h1=h0+1,r=lane>>2; float m0=-CUDART_INF_F,m1=m0,z0=0.f,z1=0.f; int slot=0;
#pragma unroll 1
  for(int n=0;n<N;n+=2){
    if(n+S<=N)waitg<S-1>();else waitg<0>();
    __syncwarp();
    float4 s=make_float4(0.f,0.f,0.f,0.f);u32 a=base+slot*TB;
#pragma unroll
    for(int d=0;d<8;d++)mma(s,ldk(a,d,lane),qr[2*d],qr[2*d+1]);
    __syncwarp();
    if(n+S<N)fetch(n+S,slot);
    if(++slot==S)slot=0;
    int left=len-((n>>1)*VW+vw)*16-2*r;                       // valid tokens from this lane's pair onward
    s.x*=scale;s.y*=scale;s.z*=scale;s.w*=scale;
    if(left<2){s.z=s.w=-CUDART_INF_F;if(left<1)s.x=s.y=-CUDART_INF_F;}
    float n0=fmaxf(m0,gmax(fmaxf(s.x,s.z))),n1=fmaxf(m1,gmax(fmaxf(s.y,s.w))),a0=__expf(m0-n0),a1=__expf(m1-n1);
    float p0=__expf(s.x-n0),p1=__expf(s.y-n1),p2=__expf(s.z-n0),p3=__expf(s.w-n1);
    z0=z0*a0+(p0+p2);z1=z1*a1+(p1+p3);m0=n0;m1=n1;
    u32 b0,b1;pfrag(p0,p1,p2,p3,lane,b0,b1);
#pragma unroll
    for(int d=0;d<8;d++){acc[d].x*=a0;acc[d].y*=a1;acc[d].z*=a0;acc[d].w*=a1;}
    if(n+1+S<=N)waitg<S-1>();else waitg<0>();
    __syncwarp();
    a=base+slot*TB;
#pragma unroll
    for(int d=0;d<8;d++)mma(acc[d],ldv(a,d,lane),b0,b1);
    __syncwarp();
    if(n+1+S<N)fetch(n+1+S,slot);
    if(++slot==S)slot=0;
  }
  waitg<0>();z0=gsum(z0);z1=gsum(z1);__syncthreads();
  float*part=(float*)smem,*mx=part+W*8*PS,*den=mx+W*8;float*d0=part+(warp*8+h0)*PS,*d1=part+(warp*8+h1)*PS;
#pragma unroll
  for(int d=0;d<8;d++){int o=16*d+r;d0[o]=acc[d].x;d1[o]=acc[d].y;d0[o+8]=acc[d].z;d1[o+8]=acc[d].w;}
  if(r==0){mx[warp*8+h0]=m0;mx[warp*8+h1]=m1;den[warp*8+h0]=z0;den[warp*8+h1]=z1;}
  __syncthreads();
  // Unnormalised merge over this block's warps; with split==1 it is final.
  const int REC=130;float*rec=gp+(i64)blockIdx.x*G*REC;      // per head: 128 sums, max, denominator
  for(int h=warp;h<G;h+=W){
    float M=-CUDART_INF_F,Z=0.f;float4 c=make_float4(0.f,0.f,0.f,0.f);
#pragma unroll
    for(int j=0;j<W;j++)M=fmaxf(M,mx[j*8+h]);
    if(M>-CUDART_INF_F){
#pragma unroll
      for(int j=0;j<W;j++){int i=j*8+h;float a=__expf(mx[i]-M);Z+=a*den[i];float4 t=*(const float4*)(part+i*PS+lane*4);c.x+=a*t.x;c.y+=a*t.y;c.z+=a*t.z;c.w+=a*t.w;}
    }
    if(!MS){float inv=1.f/Z;*(uint2*)(out+((i64)b*hkv*G+kh*G+h)*D+lane*4)=make_uint2(pack(c.x*inv,c.y*inv),pack(c.z*inv,c.w*inv));}
    else{float*o=rec+h*REC+lane*4;o[0]=c.x;o[1]=c.y;o[2]=c.z;o[3]=c.w;if(lane==0){rec[h*REC+128]=M;rec[h*REC+129]=Z;}}
  }
  if(!MS)return;
  // Publish: every thread fences its own writes, the block synchronises, then one atomic marks the block done.
  __threadfence();__syncthreads();
  int*last=(int*)smem;if(threadIdx.x==0){int o=atomicAdd(cnt+grp,1);last[0]=o==split-1;if(o==split-1)cnt[grp]=0;}
  __syncthreads();if(!last[0])return;
  __threadfence();
  const volatile float*all=gp+(i64)grp*split*G*REC;          // volatile: never served from a stale compiler or L1 copy
  for(int h=warp;h<G;h+=W){
    float M=-CUDART_INF_F,Z=0.f,c0=0.f,c1=0.f,c2=0.f,c3=0.f;
    for(int j=0;j<split;j++)M=fmaxf(M,all[(j*G+h)*REC+128]);
    for(int j=0;j<split;j++){const volatile float*p=all+(j*G+h)*REC;float a=__expf(p[128]-M);Z+=a*p[129];const volatile float*t=p+lane*4;c0+=a*t[0];c1+=a*t[1];c2+=a*t[2];c3+=a*t[3];}
    float inv=1.f/Z;*(uint2*)(out+((i64)b*hkv*G+kh*G+h)*D+lane*4)=make_uint2(pack(c0*inv,c1*inv),pack(c2*inv,c3*inv));
  }
}
// Every variant compiled: W warps x S slots; smem = W*S*4 KB.
#define VARS(X) X(4,2) X(4,3) X(4,4) X(8,2) X(8,3) X(8,4) X(8,6) X(16,2) X(16,3)
#define GRPS(X,w,s) X(w,s,5) X(w,s,6) X(w,s,7)
extern "C" int gqa2_prepare(){int e=0;
#define P(w,s,g) e|=cudaFuncSetAttribute(gqaK<w,s,g,false>,cudaFuncAttributeMaxDynamicSharedMemorySize,smemBytes(w,s));e|=cudaFuncSetAttribute(gqaK<w,s,g,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,smemBytes(w,s));
#define PV(w,s) GRPS(P,w,s)
  VARS(PV) return e;}
extern "C" int gqa2_run(void*st,const void*q,const void*k,const void*v,const void*pt,const void*lens,void*out,int B,int hkv,int g,int pts,long long ps,long long ts,long long hs,float scale,int w,int s,int split,void*gp,void*cnt){
  if((ps|ts|hs)&7||((uintptr_t)k|(uintptr_t)v)&15||((uintptr_t)out&7)||((uintptr_t)q&3))return -2;
  if(split<1||(split>1&&(!gp||!cnt)))return -4;                // gp: B*hkv*split*G*130 floats; cnt: B*hkv ints, zero before first use
#define GO(W_,S_,G_,M_) gqaK<W_,S_,G_,M_><<<dim3(B*hkv*split),W_*32,smemBytes(W_,S_),(cudaStream_t)st>>>((const u16*)q,(const u16*)k,(const u16*)v,(const int*)pt,(const int*)lens,(u16*)out,hkv,pts,ps,ts,hs,scale,split,(float*)gp,(int*)cnt)
#define R(W_,S_,G_) if(w==W_&&s==S_&&g==G_){if(split>1)GO(W_,S_,G_,true);else GO(W_,S_,G_,false);return (int)cudaGetLastError();}
#define RV(w_,s_) GRPS(R,w_,s_)
  VARS(RV) return -3;}
