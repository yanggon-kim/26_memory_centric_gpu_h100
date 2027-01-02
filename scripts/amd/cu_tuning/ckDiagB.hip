// Round 16 diagnostic. Only -all computes the requested projection.
// Reuse ckBig's two-panel loop, dynamic LDS reservation and grid in all modes.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstddef>

namespace {
using bf=__hip_bfloat16;
using f4=float __attribute__((vector_size(16)));
using f16=float __attribute__((vector_size(64)));
using b4=__bf16 __attribute__((vector_size(8)));
union Pack { f4 v; b4 h[2]; };
union Tile { f16 v; f4 quad[4]; };
#define D __device__ __forceinline__

enum Mode { All, NoMF, NoX, NoLDSW, NoStore, Raw, MFOnly, MF1 };
constexpr const char* names[]={"all","noMF","noX","noLDSW","noStore","raw","mfonly","mf1"};

D void sink(f4 v) { asm volatile("" :: "v"(v)); }
D f4 checksum(f4 s,f4 v) {
    asm volatile("" : "+v"(s) : "v"(v));
    s[0]=__int_as_float(__float_as_uint(s[0]) ^ __float_as_uint(v[0]));
    return s;
}

// Keep the synthetic operands in VGPRs, independent of VMEM. Use
// finite BF16 pairs, distinct from accumulator initialization.
D Pack reg(unsigned bits) {
    float v=__uint_as_float(bits);
    Pack a{f4{v,v,v,v}};
    asm volatile("" : "+v"(a.v));
    return a;
}

D void exchange() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
}
D f4 dot(Pack x,Pack w,f4 s) {
#if defined(__gfx950__)
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(x.v,w.v,s,0,0,0);
#else
    s=__builtin_amdgcn_mfma_f32_16x16x16bf16_1k(x.h[0],w.h[0],s,0,0,0);
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(x.h[1],w.h[1],s,0,0,0);
#endif
}
D f16 dot(Pack x,Pack w,f16 s) {
#if defined(__gfx950__)
    return __builtin_amdgcn_mfma_f32_32x32x16_bf16(x.v,w.v,s,0,0,0);
#else
    s=__builtin_amdgcn_mfma_f32_32x32x8bf16_1k(x.h[0],w.h[0],s,0,0,0);
    return __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(x.h[1],w.h[1],s,0,0,0);
#endif
}

// In both MFMA layouts, quartet n of lane l is linear item 64*n+l
// in [request/4][row]. For 32x32 the four quartets per operand
// start at requests 0,8,16,24 (lanes 0:31) or 4,12,20,28 (32:63).
template<int B,int R> struct Acc {
    static constexpr int N=B*R/256;
    f4 v[N];
    D void update(int j,Pack x,Pack w) {
        if constexpr (R==16) v[j]=dot(x,w,v[j]);
        else {
            Tile s;
#pragma unroll
            for (int i=0;i<4;++i) s.quad[i]=v[4*j+i];
            s.v=dot(x,w,s.v);
#pragma unroll
            for (int i=0;i<4;++i) v[4*j+i]=s.quad[i];
        }
    }
    D void keep() const {
#pragma unroll
        for (int i=0;i<N;++i) sink(v[i]);
    }
};

struct Output {
    int m,row,base;
    const bf* bias;
    bf* y;
    template<int R> D void write(int i,f4 v) const {
        int r=base+i%R;
        if (r<row || r>=m) return;
        float b=bias?__bfloat162float(bias[r]):0.f;
#pragma unroll
        for (int j=0;j<4;++j) y[(4*(i/R)+j)*m+r]=__float2bfloat16(v[j]+b);
    }

};

template<int B,int R,int L,int W,int P,int ModeID>
struct Window {
    static_assert(W==8 && P<W && B*L*P%(W*64)==0);
    static constexpr int lines=64/L, loads=R/lines, copies=B*L*P/(W*64);
    static constexpr int bytes=16*L*(2*B*P+W*R);
    static_assert(bytes<=65536 && (P==1 || bytes>=W*B*R*4));
    static constexpr bool readOnly=ModeID==Raw || ModeID==MFOnly || ModeID==MF1;
    static constexpr bool hasX=!readOnly && ModeID!=NoX;
    f4 x[copies],w[loads];

    D void fetch(const f4* a,const f4* in,int pitch,int tid) {
        if constexpr (hasX) {
#pragma unroll
            for (int j=0;j<copies;++j) {
                int i=tid+j*W*64;
                x[j]=in[(i/L%B)*pitch+(i/(L*B))*L+i%L];
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        if constexpr (ModeID!=MFOnly) {
#pragma unroll
            for (int j=0;j<loads;++j) {
                // Without these compiler fences raw and mf1 can issue
                // rows 2,3,0,1 in the odd panel instead of 0,1,2,3.
                w[j]=__builtin_nontemporal_load(a+j*lines*pitch);
                if constexpr (ModeID==Raw || ModeID==MF1)
                    __builtin_amdgcn_sched_barrier(0);
            }
            if constexpr (ModeID!=Raw && ModeID!=MF1)
                __builtin_amdgcn_sched_barrier(0);
        }
    }

    D void publish(f4* dest,int tid) const {
        if constexpr (hasX) {
#pragma unroll
            for (int j=0;j<copies;++j) {
                int i=tid+j*W*64;
                dest[i^((i/L)&(L-1))]=x[j];
            }
            __syncthreads();
        }
    }

    D void consume(f4* tmp,const f4* xs,int lane,Acc<B,R>& acc,f4& check) const {
        if constexpr (readOnly) {
            // mf1 = raw + mfonly. Issue the entire register stream
            // between the new W loads and retirement of the previous W.
            if constexpr (ModeID!=Raw) {
                Pack a=reg(0x3f003f00), b=reg(0x3e803e80);
#pragma unroll
                for (int i=0;i<loads;++i)
#pragma unroll
                    for (int j=0;j<B/R;++j) acc.update(j,a,b);
                __builtin_amdgcn_sched_barrier(0);
            }
            if constexpr (ModeID!=MFOnly) {
#pragma unroll
                for (int i=0;i<loads;++i) check=checksum(check,w[i]);
                __builtin_amdgcn_sched_barrier(0);
            }
        } else {
            if constexpr (ModeID!=NoLDSW) {
#pragma unroll
                for (int i=0;i<loads;++i) {
                    int r=lane/L+i*lines;
                    tmp[r*L+((lane^r)&(L-1))]=w[i];
                }
                exchange();
            }
            int col=lane%R, q=lane/R;
            Pack fixed;
            if constexpr (ModeID==NoX) fixed=reg(0x3f803f80);
#pragma unroll
            for (int i=0;i<loads;++i) {
                int k=(q+i*(64/R))^(col&(L-1));
                Pack v;
                if constexpr (ModeID==NoLDSW) v.v=w[i];
                else v.v=tmp[col*L+k];
#pragma unroll
                for (int j=0;j<B/R;++j) {
                    Pack a;
                    if constexpr (ModeID==NoX) a=fixed;
                    else a.v=xs[(j*R+col)*L+k];
                    if constexpr (ModeID==NoMF) {
                        // Preserve each X packet and all accumulator quartets,
                        // with one real checksum operation per operand pair.
                        constexpr int n=R*R/256;
                        sink(a.v);
                        acc.v[j*n]=checksum(acc.v[j*n],v.v);
#pragma unroll
                        for (int h=1;h<n;++h)
                            asm volatile("" : "+v"(acc.v[j*n+h]) : "v"(a.v),"v"(v.v));
                    } else acc.update(j,a,v);
                }
            }
            if constexpr (ModeID!=NoLDSW) exchange();
        }
    }
};

// Only write the contributions that another wave needs. Each wave
// keeps its own contribution for the quartets it will output.
template<int B,int R,int P>
D void localSum(Acc<B,R>& a,f4* buf,int wave,int lane,Output out) {
    constexpr int N=Acc<B,R>::N;
    int part=wave%P;
    __syncthreads();
#pragma unroll
    for (int j=0;j<N;++j)
        if (j%P!=part) buf[(wave*N+j)*64+lane]=a.v[j];
    __syncthreads();
    if (out.row>=out.m) return;
#pragma unroll
    for (int j=0;j<N;++j) if (j%P==part) {
        f4 v=a.v[j];
#pragma unroll
        for (int p=0;p<P;++p)
            if (p!=part) v+=buf[((wave-part+p)*N+j)*64+lane];
        out.write<R>(j*64+lane,v);
    }
}

template<int B,int R,int L,int W,int P,int ModeID>
__global__ __launch_bounds__(W*64) void diagB(
    const f4* __restrict__ w,const f4* __restrict__ x,const bf* __restrict__ bias,
    bf* __restrict__ y,int m,int pitch) {
    using Win=Window<B,R,L,W,P,ModeID>;
    constexpr int stripe=B*L, page=stripe*P, step=L*P;
    extern __shared__ f4 buf[];
    int tid=threadIdx.x,lane=tid&63;
    __builtin_assume(tid<W*64);
    int wave=__builtin_amdgcn_readfirstlane(tid/64), part=wave%P;
    int row=(blockIdx.y*(W/P)+wave/P)*R;
    int base=min(row,m-R);
    const f4* a=w+size_t(base+lane/L)*pitch+lane%L+part*L;
    f4* tmp=buf+2*page+wave*R*L;
    Acc<B,R> acc={};
    f4 check={};
    Win first,second;
    first.fetch(a,x,pitch,tid);
    first.publish(buf,tid);
    int k=0;
#pragma clang loop unroll(disable)
    for (;k+2*step<pitch;k+=2*step) {
        second.fetch(a+k+step,x+k+step,pitch,tid);
        first.consume(tmp,buf+part*stripe,lane,acc,check);
        second.publish(buf+page,tid);
        first.fetch(a+k+2*step,x+k+2*step,pitch,tid);
        second.consume(tmp,buf+page+part*stripe,lane,acc,check);
        first.publish(buf,tid);
    }
    if (k+step<pitch) {
        second.fetch(a+k+step,x+k+step,pitch,tid);
        first.consume(tmp,buf+part*stripe,lane,acc,check);
        second.publish(buf+page,tid);
        second.consume(tmp,buf+page+part*stripe,lane,acc,check);
    } else first.consume(tmp,buf+part*stripe,lane,acc,check);

    if constexpr (ModeID==Raw || ModeID==MF1) sink(check);
    if constexpr (ModeID==NoStore || ModeID==MFOnly || ModeID==MF1) acc.keep();
    else if constexpr (ModeID!=Raw) {
        Output out{m,row,base,bias,y};
        if constexpr (P>1) localSum<B,R,P>(acc,buf,wave,lane,out);
        else if (row<m) {
#pragma unroll
            for (int j=0;j<Acc<B,R>::N;++j) out.write<R>(j*64+lane,acc.v[j]);
        }
    }
}

template<int B,int R,int L,int P,int V>
int launch(hipStream_t stream,const f4* a,const f4* x,const bf* bias,bf* y,int m,int k) {
    constexpr int W=8, bytes=Window<B,R,L,W,P,V>::bytes;
    dim3 grid(1,m/(R*W/P));
    hipLaunchKernelGGL((diagB<B,R,L,W,P,V>),grid,W*64,bytes,stream,a,x,bias,y,m,k/8);
    return int(hipGetLastError());
}

struct Config {
    int batch;
    const char* base;
    decltype(&launch<32,16,16,1,All>) run[MF1+1];
};
#define BASE(B,R,L,P) { B, "b" #B "r" #R "l" #L "w8p" #P "-s1", { \
    launch<B,R,L,P,All>, launch<B,R,L,P,NoMF>, launch<B,R,L,P,NoX>, \
    launch<B,R,L,P,NoLDSW>, launch<B,R,L,P,NoStore>, launch<B,R,L,P,Raw>, \
    launch<B,R,L,P,MFOnly>, launch<B,R,L,P,MF1> } }
constexpr Config configs[]={BASE(32,16,16,1),BASE(32,32,8,4),BASE(64,16,16,1)};
#undef BASE

bool shape(int k,int m,int b) {
    return (b==32 || b==64) && ((k==3584 && m==37888) || (k==18944 && m==3584));
}
} // namespace

extern "C" int ck_setup() { return 0; }

extern "C" int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap) {
    if (!out || cap<=0) return 0;
    *out=0;
    if (!shape(K,M,B) || (gfx!=942 && gfx!=950) || cus<1 || cus>512) return 0;
    int count=0;
    for (auto& c:configs) if (c.batch==B) {
        for (int v=All;v<=MF1;++v) {
            char name[64];
            int n=snprintf(name,sizeof name,"%s-%s\n",c.base,names[v]);
            if (n>=cap) return count;
            memcpy(out,name,n+1);
            out+=n; cap-=n; ++count;
        }
    }
    return count;
}

extern "C" int ck_run(void* st,const char* cfg,const void* A,const void* X,
                      const void* bias,void* Y,int M,int K,int B,void*,size_t) {
    if (!cfg || !A || !X || !Y || !shape(K,M,B)) return -1;
    for (auto& c:configs) if (c.batch==B) {
        size_t n=strlen(c.base);
        if (strncmp(cfg,c.base,n) || cfg[n]!='-') continue;
        for (int v=All;v<=MF1;++v) if (!strcmp(cfg+n+1,names[v]))
            return c.run[v]((hipStream_t)st,(const f4*)A,(const f4*)X,
                            (const bf*)bias,(bf*)Y,M,K);
    }
    return -2;
}
