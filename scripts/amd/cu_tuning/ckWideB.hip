// Round 17. One X register panel feeds T independent R16 row tiles.
// Call ck_setup before graph capture. Serialize split launches on one GPU.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstddef>

namespace {
using bf=__hip_bfloat16;
using f4=float __attribute__((vector_size(16)));
using b4=__bf16 __attribute__((vector_size(8)));
union Pack { f4 v; b4 h[2]; };
#define D __device__ __forceinline__

constexpr int maxSplits=16, maxRows=152064;
struct Workspace {
    unsigned arrived[maxRows/16];
    alignas(16) f4 parts[(96u<<20)/sizeof(f4)];
};
Workspace* workspace=nullptr;
int blockLimit=65536;

D void exchange() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
}
D void syncLDS() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}

D f4 dot(Pack x,Pack w,f4 s) {
#if defined(__gfx950__)
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(x.v,w.v,s,0,0,0);
#else
    s=__builtin_amdgcn_mfma_f32_16x16x16bf16_1k(x.h[0],w.h[0],s,0,0,0);
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(x.h[1],w.h[1],s,0,0,0);
#endif
}

// L is the number of contiguous 16-byte packets per row. Four waves
// publish one panel to alternating LDS pages. All waves read it once.
template<int B,int L> struct Input {
    static constexpr int page=B*L, copies=page/256, Dots=L/4;
    f4 data[copies];
    D void load(const f4* x,int pitch,int tid) {
        if (tid<256) {
#pragma unroll
            for (int j=0;j<copies;++j) {
                int i=j*256+tid;
                data[j]=x[(i/L)*pitch+i%L];
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    D void publish(f4* shared,int tid) const {
        if (tid<256) {
#pragma unroll
            for (int j=0;j<copies;++j) {
                int i=j*256+tid;
                shared[i^((i/L)&(L-1))]=data[j];
            }
        }
        syncLDS();
    }
    D static void read(f4* shared,int tid,Pack (&reg)[B/16][Dots]) {
        int col=tid%16;
#pragma unroll
        for (int b=0;b<B/16;++b)
#pragma unroll
            for (int j=0;j<Dots;++j)
                reg[b][j].v=shared[(b*16+col)*L+((4*j+tid%64/16)^(col&(L-1)))];
        __builtin_amdgcn_sched_barrier(0);
    }
};

// A wave prefetches U whole tiles per issue. C uses full-row runs,
// with a wave-private swizzled transpose before the register sweep.
// Direct mode uses consecutive groups of four packets in each row.
template<int U,int L,bool C> struct Weights {
    static constexpr int Dots=L/4;
    f4 v[U][Dots];
    D void load(const f4* w,int pitch) {
#pragma unroll
        for (int t=0;t<U;++t)
#pragma unroll
            for (int j=0;j<Dots;++j) {
                int off=C ? (16*t+j*(64/L))*pitch : 16*t*pitch+j*4;
                v[t][j]=__builtin_nontemporal_load(w+off);
            }
        __builtin_amdgcn_sched_barrier(0);
    }
    D void pack(f4* tmp,int lane) {
        if constexpr (C) {
#pragma unroll
            for (int t=0;t<U;++t) {
#pragma unroll
                for (int j=0;j<Dots;++j) {
                    int r=lane/L+j*(64/L);
                    tmp[r*L+((lane^r)&(L-1))]=v[t][j];
                }
                exchange();
#pragma unroll
                for (int j=0;j<Dots;++j) {
                    int col=lane%16;
                    v[t][j]=tmp[col*L+((4*j+lane/16)^(col&(L-1)))];
                }
                exchange();
            }
        }
    }
};

template<int B,int T,int L,int U,bool C>
struct Stream {
    static_assert(T%U==0 && L%4==0);
    static constexpr int Dots=L/4;
    Input<B,L> input;
    Weights<U,L,C> current;
    f4 sum[T][B/16];
    // For a 512-byte window, carry only the first tile over the
    // back edge. The second tile loads while we publish this X page.
    template<bool More>
    D void wide(const f4* w,const f4* x,int pitch,int tid,f4* shared,f4* tmp) {
        static_assert(L==32 && U==1 && T==2);
        Weights<U,L,C> second;
        second.load(w+16*pitch,pitch);
        syncLDS(); // single page, prior readers must have retired
        input.publish(shared,tid);
        if constexpr (More) input.load(x+L,pitch,tid);
        current.pack(tmp,tid%64);
        Weights<U,L,C> first=current;
        if constexpr (More) current.load(w+L,pitch);
        second.pack(tmp,tid%64);
        int col=tid%16;
#pragma unroll
        for (int j=0;j<Dots;++j) {
#pragma unroll
            for (int b=0;b<B/16;++b) {
                Pack a{shared[(b*16+col)*L+((4*j+tid%64/16)^((b*16+col)&(L-1)))]};
                sum[0][b]=dot(a,Pack{first.v[0][j]},sum[0][b]);
                sum[1][b]=dot(a,Pack{second.v[0][j]},sum[1][b]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    }

    template<bool More>
    D void sweep(const f4* w,const f4* x,int pitch,int tid,f4* shared,f4* tmp) {
        if constexpr (L==32) {
            wide<More>(w,x,pitch,tid,shared,tmp);
            return;
        }
        Pack reg[B/16][Dots];
#pragma unroll
        for (int i=0;i<T;i+=U) {
            Weights<U,L,C> next;
            Input<B,L> future;
            if (i+U<T) next.load(w+(i+U)*16*pitch,pitch);
            else if constexpr (More) {
                future.load(x+L,pitch,tid);
                next.load(w+L,pitch);
            }
            if (i==0) {
                input.publish(shared,tid);
                input.read(shared,tid,reg);
            }
            if (i+U==T && More) input=future;
            current.pack(tmp,tid%64);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int t=0;t<U;++t)
#pragma unroll
                for (int j=0;j<Dots;++j) {
                    Pack y{current.v[t][j]};
#pragma unroll
                    for (int b=0;b<B/16;++b)
                        sum[i+t][b]=dot(reg[b][j],y,sum[i+t][b]);
                }
            if (i+U<T || More) current=next;
        }
    }
};

struct Output {
    int row,base,m;
    const bf* bias;
    bf* y;
    D void write(int i,f4 s) const {
        int r=base+i%16;
        if (r<row || r>=m) return;
        float b=bias ? __bfloat162float(bias[r]) : 0.f;
#pragma unroll
        for (int k=0;k<4;++k) y[(4*(i/16)+k)*m+r]=__float2bfloat16(s[k]+b);
    }

    template<int B,int T>
    D void finish(f4 (&sum)[T][B/16],int lane,int slice,int splits,Workspace* ws) const {
        if (row>=m) return;
        constexpr int tile=16*B/4, size=T*tile;
        if (splits==1) {
#pragma unroll
            for (int t=0;t<T;++t) {
                Output out{row,base+t*16,m,bias,y};
#pragma unroll
                for (int j=0;j<B/16;++j) out.write(j*64+lane,sum[t][j]);
            }
            return;
        }
        // One UC arrival per wave, after all T partial tiles are visible.
        f4* p=ws->parts+row*(B/4)*splits;
#pragma unroll
        for (int t=0;t<T;++t)
#pragma unroll
            for (int j=0;j<B/16;++j)
                p[slice*size+t*tile+j*64+lane]=sum[t][j];
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __scoped_atomic_thread_fence(__ATOMIC_SEQ_CST,__MEMORY_SCOPE_WRKGRP);
        unsigned old=0;
        if (!lane) old=atomicInc(ws->arrived+row/16,unsigned(splits-1));
        if (__builtin_amdgcn_readfirstlane(old)!=unsigned(splits-1)) return;
        asm volatile("" ::: "memory");
#pragma clang loop unroll(disable)
        for (int i=lane;i<size;i+=128) {
            f4 z[2]={};
#pragma clang loop unroll(disable)
            for (int j=0;j<splits;j+=8) {
                f4 v[8][2];
#pragma unroll
                for (int k=0;k<8;++k)
#pragma unroll
                    for (int h=0;h<2;++h)
                        v[k][h]=j+k<splits?p[(j+k)*size+i+h*64]:f4{};
#pragma unroll
                for (int k=0;k<8;++k)
#pragma unroll
                    for (int h=0;h<2;++h) z[h]+=v[k][h];
            }
            int t=i/tile;
            Output out{row,base+t*16,m,bias,y};
            out.write(i%tile,z[0]);
            out.write(i%tile+64,z[1]);
        }
    }
};

template<int B,int T,int L,int U,bool C>
__global__ __launch_bounds__(512)
void wideB(const f4* __restrict__ w,const f4* __restrict__ x,const bf* bias,
           bf* y,int m,int pitch,Workspace* ws) {
    extern __shared__ f4 buf[];
    int tid=threadIdx.x,lane=tid%64;
    __builtin_assume(tid<512);
    int wave=__builtin_amdgcn_readfirstlane(tid/64);
    int row=(blockIdx.y*(blockDim.x/64)+wave)*16*T;
    // The last partial wave uses a shifted full tile. Skip its prefix
    // on output. Excess waves participate in all X barriers.
    int base=min(row,m-16*T);
    int slice=blockIdx.x,splits=gridDim.x,n=pitch/L;
    int k=n*slice/splits*L, end=n*(slice+1)/splits*L;
    const f4* a=w+(base+(C?lane/L:lane%16))*pitch+(C?lane%L:lane/16);
    constexpr int flip=L==32?0:B*L;
    f4* tmp=buf+(C?B*L+flip+wave*16*L:0);
    // Two K steps rotate the prefetch registers back to the same
    // locations when one issue covers all T tiles.
    Stream<B,T,L,U,C> s;
    s.input.load(x+k,pitch,tid);
    s.current.load(a+k,pitch);
    __builtin_memset(&s.sum,0,sizeof s.sum);
    if constexpr (T==U) {
#pragma clang loop unroll(disable)
        for (;k+2*L<end;k+=2*L) {
            s.template sweep<true>(a+k,x+k,pitch,tid,buf,tmp);
            s.template sweep<true>(a+k+L,x+k+L,pitch,tid,buf+flip,tmp);
        }
    }
    // T==U has at most one more prefetch after the paired loop.
    int page=0;
#pragma clang loop unroll(disable)
    for (;k+L<end;k+=L) {
        s.template sweep<true>(a+k,x+k,pitch,tid,buf+page,tmp);
        page^=flip;
    }
    s.template sweep<false>(a+k,x+k,pitch,tid,buf+page,tmp);
    Output out{row,base,m,bias,y};
    out.finish<B,T>(s.sum,lane,slice,splits,ws);
}

template<int B,int T,int L,int U,bool C>
int launch(hipStream_t st,const f4* w,const f4* x,const bf* bias,bf* y,
           int m,int k,int waves,int splits,int bytes) {
    if (splits>1 && !workspace) return -3;
    dim3 grid(splits,(m-1)/(waves*16*T)+1);
    hipLaunchKernelGGL((wideB<B,T,L,U,C>),grid,waves*64,bytes,st,w,x,bias,y,m,k/8,workspace);
    return int(hipGetLastError());
}

struct Config {
    const char* name;
    int b,t,l,u,c;
    decltype(&launch<32,2,8,2,false>) run;
    int bytes(int w) const { return 16*l*((l==32?1:2)*b+c*w*16); }
    bool valid(int k,int m,int batch,int w,int s) const {
        if (batch!=b || w<4 || w>8 || s<1 || s>maxSplits || m<16*t || m>maxRows ||
            k<=0 || k>32768 || k%(8*l) || k/(8*l)<s || bytes(w)>blockLimit) return false;
        int padded=((m-1)/(16*t)+1)*16*t;
        return s==1 || size_t(padded)*s*b*sizeof(float)<=sizeof(Workspace::parts);
    }
};
#define ITEM(B,T,L,U,C) {"b" #B "t" #T "l" #L "u" #U "c" #C,B,T,L,U,C,launch<B,T,L,U,C>}
#define BOTH(B) \
    ITEM(B,2,8,2,1), ITEM(B,2,16,2,1), ITEM(B,2,16,1,1), ITEM(B,2,32,1,1), \
    ITEM(B,4,8,4,1), ITEM(B,4,16,2,1), ITEM(B,4,16,2,0), \
    ITEM(B,4,8,2,0), ITEM(B,8,8,2,0), ITEM(B,8,8,4,1), ITEM(B,8,8,2,1)
constexpr Config configs[]={
    BOTH(32), BOTH(64), ITEM(32,3,16,1,1), ITEM(64,3,16,1,1),
    ITEM(32,5,16,1,1), ITEM(64,5,16,1,1), ITEM(32,16,8,2,0), ITEM(32,16,8,2,1)
};
#undef BOTH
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
    if ((gfx!=942 && gfx!=950) || cus<1 || cus>512 || M<=0 || M>maxRows) return 0;
    int count=0;
    struct Choice { int w=0,s=0; double score=1e9; };
    Choice second[sizeof(configs)/sizeof(Config)]{};
    auto offer=[&](const Config& c,Choice q) {
        if (!q.w || count>=24) return;
        char name[64];
        int len=snprintf(name,sizeof name,"%s-w%d-s%d\n",c.name,q.w,q.s);
        if (len>=cap) return;
        memcpy(out,name,len+1);
        out+=len; cap-=len; ++count;
    };
    for (auto& c:configs) {
        if (c.b!=B || (M<16384 && c.t>5)) continue;
        Choice best,alt;
        for (int w=4;w<=8;++w) for (int s=1;s<=maxSplits;++s) {
            if (!c.valid(K,M,B,w,s) || c.bytes(w)>(gfx==942?65536:163840)) continue;
            int h=16*c.t*w, bins=(M-1)/h+1, g=bins*s, n=K/(8*c.l);
            if (M>=16384 && s>4) continue;
            // Price padded W, cached X, UC partials and whole-window imbalance.
            double payload=double(bins*h)/M + 0.5*B*bins/M + (s==1?0.:5.*B*s/K+0.025);
            double imbalance=double((n+s-1)/s*s)/n-1.;
            double score=payload+0.6*imbalance
                +1.8*std::max(0.,1.-double(g)/cus)+0.35*std::max(0.,double(g)/cus-1.);
            if (score<best.score) best={w,s,score};
            // Compare against a single scheduling round. On short M,
            // also target fewer UC arrivals via smaller row groups.
            if (g<=cus && 4*g>=3*cus) {
                double cost=payload+imbalance+0.6*(1.-double(g)/cus)
                    +(M<16384?0.05*s:0.);
                if (cost<alt.score) alt={w,s,cost};
            }
        }
        offer(c,best);
        // Explicit eight-wave reuse controls. The grid score can otherwise
        // omit the largest bins when UC traffic or a short tail is costly.
        if (M>=16384 && c.c && ((c.t==8 && c.u==4) || (c.t==16 && M>=100000))) {
            int bins=(M-1)/(128*c.t)+1;
            int s=std::min(4,std::max(1,(cus+bins/2)/bins));
            if (c.valid(K,M,B,8,s) && !(best.w==8 && best.s==s) &&
                !(alt.w==8 && alt.s==s) && c.bytes(8)<=(gfx==942?65536:163840))
                offer(c,{8,s,0.});
        }
        if (alt.w!=best.w || alt.s!=best.s) second[&c-configs]=alt;
    }
    for (auto& c:configs) offer(c,second[&c-configs]);
    return count;
}

extern "C" int ck_run(void* stream,const char* cfg,const void* A,const void* X,
                      const void* bias,void* Y,int M,int K,int B,void*,size_t) {
    if (!cfg || !A || !X || !Y) return -1;
    for (auto& c:configs) {
        size_t n=strlen(c.name);
        if (strncmp(cfg,c.name,n)) continue;
        int w,s;
        char end;
        if (sscanf(cfg+n,"-w%1d-s%2d%c",&w,&s,&end)!=2 || !c.valid(K,M,B,w,s)) return -2;
        return c.run((hipStream_t)stream,(const f4*)A,(const f4*)X,
                     (const bf*)bias,(bf*)Y,M,K,w,s,c.bytes(w));
    }
    return -2;
}
