// B=32,64 decode. P waves per team, T output tiles per wave.
// Call ck_setup once on the selected GPU before enumeration and capture.
// Split launches share UC storage and must run serially on that device.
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

constexpr int maxSplits=16, maxRows=152064;
struct Workspace {
    unsigned arrived[maxRows/16];
    alignas(16) f4 parts[(32u<<20)/sizeof(f4)];
};
Workspace* workspace=nullptr;
int blockLimit=65536;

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

    // Only the global split variants use this path. One wave produces
    // a complete partial tile. Drain all writers before signaling.
    template<int B,int R> D void merge(Acc<B,R>& a,int lane,int slice,int splits,
                                      Workspace* ws) const {
        constexpr int size=B*R/4;
        f4* p=ws->parts+row*(B/4)*splits;
#pragma unroll
        for (int j=0;j<size/64;++j) p[slice*size+j*64+lane]=a.v[j];
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __scoped_atomic_thread_fence(__ATOMIC_SEQ_CST,__MEMORY_SCOPE_WRKGRP);
        unsigned old=0;
        if (!lane) old=atomicInc(ws->arrived+row/R,unsigned(splits-1));
        if (__builtin_amdgcn_readfirstlane(old)!=unsigned(splits-1)) return;
        asm volatile("" ::: "memory");
#pragma clang loop unroll(disable)
        for (int i=lane;i<size;i+=128) {
            f4 s[2]={};
#pragma clang loop unroll(disable)
            for (int j=0;j<splits;j+=8) {
                f4 v[8][2];
#pragma unroll
                for (int k=0;k<8;++k)
#pragma unroll
                    for (int h=0;h<2;++h)
                        v[k][h]=j+k<splits?p[(j+k)*size+i+64*h]:f4{};
#pragma unroll
                for (int k=0;k<8;++k)
#pragma unroll
                    for (int h=0;h<2;++h) s[h]+=v[k][h];
            }
            write<R>(i,s[0]);
            write<R>(i+64,s[1]);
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

// Publish one X stripe. The other page stays live through this barrier.
// Only the LDS writers need to finish here. The next VM window stays live.
D void syncLDS() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}

// L counts packets of eight BF16s per row. One wave computes T*R rows
// and one of P disjoint K stripes. C selects a coalesced W transpose.
template<int B,int R,int T,int L,int W,int P,bool C>
struct Panel {
    static constexpr int step=P*L, page=B*step, lanes=64/R, depth=L/lanes;
    static constexpr bool own=W==P;
    static constexpr int copies=own ? B*L/64 : (page+64*W-1)/(64*W);
    static constexpr int stage=(own?0:2*page)+(C?W*T*R*L:0);
    static constexpr int reduce=P>1 ? W*B*R/4 : 0;
    static constexpr int bytes=16*(stage>reduce?stage:reduce);
    static_assert(W%P==0 && (P==1 || T==1) && (!own || !C));
    static_assert(L%lanes==0 && (L&(L-1))==0 && B%R==0);
    f4 w[T][depth], x[copies];

    D void load(const f4* a,const f4* in,int pitch,int tid) {
        // Issue W first, then X. All loads in the younger panel
        // precede the first dependent instruction on the older one.
#pragma unroll
        for (int t=0;t<T;++t)
#pragma unroll
            for (int j=0;j<depth;++j) {
                int offset=C ? (t*R+j*(64/L))*pitch : t*R*pitch+j*lanes;
                w[t][j]=__builtin_nontemporal_load(a+offset);
            }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j=0;j<copies;++j) {
            int i=tid+64*W*j;
            if constexpr (own) {
                int lane=tid%64;
                x[j]=in[(j/depth*R+lane%R)*pitch+tid/64*L+j%depth*lanes+lane/R];
            } else if (i<page) {
                x[j]=in[(i/L%B)*pitch+(i/(B*L))*L+i%L];
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    }

    D void apply(f4* dest,f4* tmp,int tid,Acc<B,R> (&sum)[T]) const {
        int lane=tid%64, col=lane%R, part=(tid/64)%P;
        if constexpr (C) {
#pragma unroll
            for (int t=0;t<T;++t)
#pragma unroll
                for (int j=0;j<depth;++j) {
                    int row=lane/L+j*(64/L);
                    tmp[(t*R+row)*L+((lane^row)&(L-1))]=w[t][j];
                }
        }
        if constexpr (!own) {
#pragma unroll
            for (int j=0;j<copies;++j) {
                int i=tid+64*W*j;
                if (i<page) dest[i^((i/L)&(L-1))]=x[j];
            }
            syncLDS();
        }
#pragma unroll
        for (int j=0;j<depth;++j) {
            int k=(j*lanes+lane/R)^(col&(L-1));
            Pack a[T];
#pragma unroll
            for (int t=0;t<T;++t) {
                if constexpr (C) a[t].v=tmp[(t*R+col)*L+k];
                else a[t].v=w[t][j];
            }
#pragma unroll
            for (int b=0;b<B/R;++b) {
                Pack z;
                if constexpr (own) z.v=x[b*depth+j];
                else z.v=dest[(part*B+b*R+col)*L+k];
#pragma unroll
                for (int t=0;t<T;++t) sum[t].update(b,z,a[t]);
            }
        }
        if constexpr (C) exchange(); // same wave overwrites tmp next time
    }
};

template<int B,int R,int T,int L,int W,int P,bool C>
__global__ __launch_bounds__(64*W)
void leanB(const f4* __restrict__ w,const f4* __restrict__ x,const bf* bias,
           bf* y,int m,int pitch,Workspace* ws) {
    using Win=Panel<B,R,T,L,W,P,C>;
    constexpr int step=Win::step,page=Win::own?0:Win::page;
    extern __shared__ f4 buf[];
    int tid=threadIdx.x, lane=tid&63;
    __builtin_assume(tid<W*64);
    int wave=__builtin_amdgcn_readfirstlane(tid/64);
    int row=(blockIdx.y*(W/P)+wave/P)*R*T;
    // Only full wave tiles are accepted. Inactive waves in the last
    // group still participate in X publication and all barriers.
    int base=min(row,m-R*T);
    int split=blockIdx.x,splits=gridDim.x;
    int span=P==1 ? pitch/splits : pitch;
    int off=split*span;
    const f4* a=w+(base+(C?lane/L:lane%R))*pitch+
                (C?lane%L:lane/R)+(wave%P)*L+off;
    x+=off;
    f4* tmp=buf+(C?2*page+wave*T*R*L:0);
    Acc<B,R> sum[T]={};
    Win even,odd;
    even.load(a,x,pitch,tid);
    int k=0;
#pragma clang loop unroll(disable)
    for (;k+2*step<span;k+=2*step) {
        odd.load(a+k+step,x+k+step,pitch,tid);
        even.apply(buf,tmp,tid,sum);
        even.load(a+k+2*step,x+k+2*step,pitch,tid);
        odd.apply(buf+page,tmp,tid,sum);
    }
    if (k+step<span) {
        odd.load(a+k+step,x+k+step,pitch,tid);
        even.apply(buf,tmp,tid,sum);
        odd.apply(buf+page,tmp,tid,sum);
    } else even.apply(buf,tmp,tid,sum);

#pragma unroll
    for (int t=0;t<T;++t) {
        Output out{m,row+t*R,base+t*R,bias,y};
        if constexpr (P>1) localSum<B,R,P>(sum[t],buf,wave,lane,out);
        else if (out.row<m) {
            if (splits>1) out.merge(sum[t],lane,split,splits,ws);
            else {
#pragma unroll
                for (int j=0;j<Acc<B,R>::N;++j)
                    out.write<R>(j*64+lane,sum[t].v[j]);
            }
        }
    }
}

template<int B,int R,int T,int L,int W,int P,bool C>
int run(hipStream_t st,const f4* a,const f4* x,const bf* bias,bf* y,
        int m,int k,int splits,int bytes) {
    if (splits>1 && !workspace) return -3;
    dim3 grid(splits,(m-1)/(R*T*W/P)+1);
    hipLaunchKernelGGL((leanB<B,R,T,L,W,P,C>),grid,W*64,bytes,st,
                       a,x,bias,y,m,k/8,workspace);
    return int(hipGetLastError());
}

struct Config {
    const char* name;
    int b,r,t,l,w,p,bytes;
    decltype(&run<32,32,1,8,4,1,false>) launch;
    int rows() const { return r*t*w/p; }
    bool valid(int k,int m,int batch,int s) const {
        if (batch!=b || m<r*t || m>maxRows || m%(r*t) || k<=0 || k>32768 ||
            bytes>blockLimit || s<1 || s>maxSplits || k%(8*l*p*s)) return false;
        return s==1 || (p==1 && size_t(m)*b*s*sizeof(float)<=sizeof(Workspace::parts));
    }
};
#define ITEM(B,R,T,L,W,P,C) {"b" #B "r" #R "t" #T "l" #L "w" #W "p" #P "c" #C, \
              B,R,T,L,W,P,Panel<B,R,T,L,W,P,C>::bytes,run<B,R,T,L,W,P,C>}
#define SET(B) \
    ITEM(B,16,2,16,8,1,0), ITEM(B,32,1,16,8,1,0), \
    ITEM(B,32,1,16,9,1,0), ITEM(B,32,1,16,10,1,0), \
    ITEM(B,32,1,16,12,1,0), ITEM(B,32,2,8,8,1,0), \
    ITEM(B,32,2,8,7,1,0), ITEM(B,32,2,8,6,1,0), \
    ITEM(B,32,1,8,7,1,0), ITEM(B,32,1,8,6,1,0), ITEM(B,32,1,8,5,1,0), \
    ITEM(B,16,1,16,7,1,0), ITEM(B,16,1,16,6,1,0), ITEM(B,16,1,16,4,1,0), \
    ITEM(B,16,2,16,4,1,0), ITEM(B,32,1,16,4,1,0), \
    ITEM(B,32,1,8,7,1,1), ITEM(B,32,1,8,6,1,1), \
    ITEM(B,16,1,16,7,1,1), ITEM(B,16,1,16,6,1,1), \
    ITEM(B,16,2,16,8,1,1), ITEM(B,16,1,16,8,1,1), \
    ITEM(B,32,1,8,8,1,1), ITEM(B,16,2,16,4,1,1), \
    ITEM(B,32,1,16,8,2,0), ITEM(B,16,1,16,8,2,0), \
    ITEM(B,32,1,16,4,2,0), ITEM(B,16,1,16,4,2,0), \
    ITEM(B,32,1,16,4,4,0), ITEM(B,16,1,16,4,4,0)
constexpr Config configs[]={SET(32), SET(64)};
#undef SET
#undef ITEM
} // namespace

extern "C" int ck_setup() {
    if (workspace) return 0;
    int dev,limit;
    hipError_t e=hipGetDevice(&dev);
    if (e==hipSuccess)
        e=hipDeviceGetAttribute(&limit,hipDeviceAttributeMaxSharedMemoryPerBlock,dev);
    if (e!=hipSuccess) return int(e);
    void* p=nullptr;
    e=hipExtMallocWithFlags(&p,sizeof(Workspace),hipDeviceMallocUncached);
    if (e!=hipSuccess) return int(e);
    e=hipMemset(p,0,offsetof(Workspace,parts));
    if (e==hipSuccess) e=hipDeviceSynchronize();
    if (e!=hipSuccess) { (void)hipFree(p); return int(e); }
    blockLimit=limit;
    workspace=static_cast<Workspace*>(p);
    return 0;
}

extern "C" int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap) {
    if (!out || cap<=0) return 0;
    *out=0;
    if ((gfx!=942 && gfx!=950) || cus<1 || cus>512 || M<16 || M>maxRows) return 0;
    bool wide=K>=16384, small=!wide && M<16384;
    int count=0;
    for (auto& c:configs) {
        if (B!=c.b || c.bytes>(gfx==942?65536:163840)) continue;
        int h=c.rows(),bins=(M-1)/h+1;
        auto offer=[&](int s) {
            if (!c.valid(K,M,B,s)) return;
            char buf[64];
            int n=snprintf(buf,sizeof buf,"%s-s%d\n",c.name,s);
            if (n>=cap || count>=24) return;
            memcpy(out,buf,n+1);
            out+=n; cap-=n; ++count;
        };
        if (!small && !wide) {
            if (bins*4>=3*cus && (h>=112 || c.p==2)) offer(1);
        } else if (c.p>1) {
            if (h<=64) offer(1);
        } else {
            // Reserve room for the local reductions. Avoid large
            // tiles on short K and keep the expensive transpose for tall M.
            if (c.bytes>65536 || (small && h>256) ||
                (wide && (h==288 || (h==384 && c.t==1)))) continue;
            // One equal-length split depth per tile. Price a second
            // scheduling round less than leaving many CUs empty.
            int best=0, cost=1000000;
            for (int s=1;s<=maxSplits;++s) {
                if (!c.valid(K,M,B,s)) continue;
                int g=s*bins;
                int distance=g<cus ? 2*(cus-g) : g-cus;
                if (distance<cost) { cost=distance; best=s; }
            }
            if (best && 4*best*bins>=3*cus) offer(best);
        }
    }
    return count;
}

extern "C" int ck_run(void* stream,const char* cfg,const void* A,const void* X,
                      const void* bias,void* Y,int M,int K,int B,void*,size_t) {
    if (!cfg || !A || !X || !Y) return -1;
    for (auto& c:configs) {
        size_t n=strlen(c.name);
        if (strncmp(cfg,c.name,n)) continue;
        int s;
        char end;
        if (sscanf(cfg+n,"-s%2d%c",&s,&end)!=1 || !c.valid(K,M,B,s)) return -2;
        return c.launch((hipStream_t)stream,(const f4*)A,(const f4*)X,
                        (const bf*)bias,(bf*)Y,M,K,s,c.bytes);
    }
    return -2;
}
