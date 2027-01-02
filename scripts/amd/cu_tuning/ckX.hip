// Cold BF16 projections. One dispatcher tile per (row block, K slice).
// Call ck_setup once on the current GPU before capturing split launches.
// The wide-K workspace is private to this library. Serialize those calls.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstring>
#include <cstdio>

namespace {
using bf = __hip_bfloat16;
using f4 = float __attribute__((vector_size(16)));
using b4 = __bf16 __attribute__((vector_size(8)));
union Pack { f4 v; b4 h[2]; int bits[4]; };
#define D __device__ __forceinline__

constexpr int maxGroups = 64, maxSplits = 27;
constexpr size_t workspaceSize = 36u << 20;
struct Workspace {
    unsigned count[maxGroups][32]; // isolate counters on separate lines
    alignas(16) float part[(workspaceSize-maxGroups*128)/sizeof(float)];
};
Workspace* workspace = nullptr;
__host__ __device__ constexpr int planeStride(int m) { return (m+3)&~3; }

D void exchange() {
    // Wave-private LDS, don't drain the next global load window.
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
}

D f4 dot16(Pack x, Pack w, f4 s) {
#if defined(__gfx950__)
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(x.v,w.v,s,0,0,0);
#else
    s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(x.h[0],w.h[0],s,0,0,0);
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(x.h[1],w.h[1],s,0,0,0);
#endif
}

D f4 dot4(Pack x, Pack w, f4 s) {
    s = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(x.h[0],w.h[0],s,0,0,0);
    return __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(x.h[1],w.h[1],s,0,0,0);
}

// Each vector covers four adjacent requests in a single row. Split
// planes are request-major for the final coalesced reduction.
template<bool Split> D void output(f4 v,int b,int r,int first,int m,
    const bf* bias,bf* y,float* dst) {
    if (r<first || r>=m) return;
    float offset = (!Split && bias) ? __bfloat162float(bias[r]) : 0.f;
#pragma unroll
    for (int j=0;j<4;++j) {
        if constexpr (Split) dst[size_t(b+j)*planeStride(m)+r]=v[j];
        else y[size_t(b+j)*m+r]=__float2bfloat16(v[j]+offset);
    }
}

// 16 rows per tile. L consecutive lanes read a row. XOR the low
// log2(L) bits of the pack index with the row in wave-local LDS.
template<int B,int T,int L> struct Matrix {
    static constexpr int rows=16*T, sub=1, step=L, temp=16*L, batches=(B+15)/16;
    static constexpr int lines=64/L, loads=16/lines;
    static_assert(L==8 || L==16);
    struct Acc { f4 s[T][batches]; };
    f4 v[T][loads];

    D static int swizzle(int b) { return b&(L-1); }
    D static int offset(int lane,int pitch) { return lane/L*pitch+lane%L; }
    D void load(const f4* a,int pitch) {
#pragma unroll
        for (int t=0;t<T;++t)
#pragma unroll
            for (int i=0;i<loads;++i)
                v[t][i]=__builtin_nontemporal_load(a+(16*t+i*lines)*pitch);
        __builtin_amdgcn_sched_barrier(0);
    }
    D void apply(const f4* xs,int stride,f4* tmp,int lane,int tile,Acc& acc) const {
        int col=lane&15, q=lane>>4, req=col%B;
        // Reuse X from registers across tiles where there is room for
        // it alongside both W windows and the FP32 accumulators.
        // Keep two L16 groups resident on gfx950 for B=8 and leave
        // space for the 16-wave L8 kernel at B=64.
        constexpr bool reuse=T>1 && (B<=32 || (L==8 && T==4))
#if defined(__gfx950__)
            && !(B==8 && L==16)
#endif
            ;
        Pack held[loads][batches];
        if constexpr (reuse) {
#pragma unroll
            for (int i=0;i<loads;++i)
#pragma unroll
                for (int n=0;n<batches;++n)
                    held[i][n].v=xs[(req+16*n)*stride+((q+4*i)^swizzle(req))];
        }
#pragma unroll
        for (int t=0;t<T;++t) {
#pragma unroll
            for (int i=0;i<loads;++i) {
                int r=lane/L+i*lines;
                tmp[r*L+((lane^r)&(L-1))]=v[t][i];
            }
            exchange();
#pragma unroll
            for (int i=0;i<loads;++i) {
                Pack w;
                w.v=tmp[col*L+((q+4*i)^(col&(L-1)))];
#pragma unroll
                for (int n=0;n<batches;++n) {
                    Pack x;
                    if constexpr (reuse) x=held[i][n];
                    else x.v=xs[(req+16*n)*stride+((q+4*i)^swizzle(req))];
                    acc.s[t][n]=dot16(x,w,acc.s[t][n]);
                }
            }
            exchange();
        }
    }
    template<bool Split> D static void store(Acc& acc,int lane,int row,int first,int m,
                                            const bf* bias,bf* y,float* dst) {
        int q=lane>>4;
        if (q*4>=B) return;
#pragma unroll
        for (int t=0;t<T;++t)
#pragma unroll
            for (int n=0;n<batches;++n)
                output<Split>(acc.s[t][n],16*n+q*4,row+t*16+(lane&15),first,m,bias,y,dst);
    }
};

enum Map { Gather, Shared, QuadDpp, Contiguous };

// Four 256 B runs per load for Gather, Shared and QuadDpp. For
// Contiguous, stage four complete 1 KiB rows at a time, like ckFlow P3.
template<Map P> struct Quad {
    static constexpr int mapping=P;
    static constexpr int rows=16, sub=P==Contiguous ? 4 : 1, step=P==Contiguous ? 64 : 16;
    static constexpr int temp=P==Contiguous ? 256 : P==Shared ? 64 : 0;
    struct Acc { f4 s[4][2]; };
    f4 v[4];

    D static int swizzle(int b) { return (b&3)*2; }
    D static int offset(int lane,int pitch) {
        return P==Contiguous ? lane : (lane>>4)*pitch+(lane&15);
    }
    D void load(const f4* a,int pitch) {
#pragma unroll
        for (int i=0;i<4;++i) {
            // For DPP, permute K packs within each aligned four-pack
            // run. The four p1 addresses still cover the same 256 bytes.
            int delta=P==QuadDpp ? int((threadIdx.x^i)&3)-int(threadIdx.x&3) : 0;
            v[i]=__builtin_nontemporal_load(a+(P==Contiguous ? i : i*4)*pitch+delta);
        }
        __builtin_amdgcn_sched_barrier(0);
    }

    // Quad lane r selects register i^r using two conditional swaps.
    // DPP then reads lane r^i of register i, giving original register r
    // at K pack ((r^i)^r) = i. No cross-SIMD16 permutation is needed.
    D static int pick(int a,int b,unsigned long long mask) {
        // Keep the four sources in VGPRs. A conditional array index
        // can otherwise turn into a private-memory gather.
        int v;
        asm("v_cndmask_b32 %0, %1, %2, %3" : "=v"(v) : "v"(a),"v"(b),"s"(mask));
        return v;
    }
    D void dpp(Pack (&w)[4]) const {
#pragma unroll
        for (int j=0;j<4;++j) {
            Pack p[4];
#pragma unroll
            for (int i=0;i<4;++i) p[i].v=v[i];
            int a[4],b[4];
#pragma unroll
            for (int i=0;i<4;++i) a[i]=pick(p[i].bits[j],p[i^1].bits[j],0xaaaaaaaaaaaaaaaaULL);
#pragma unroll
            for (int i=0;i<4;++i) b[i]=pick(a[i],a[i^2],0xccccccccccccccccULL);
            w[0].bits[j]=b[0];
            w[1].bits[j]=__builtin_amdgcn_mov_dpp(b[1],0xb1,15,15,1);
            w[2].bits[j]=__builtin_amdgcn_mov_dpp(b[2],0x4e,15,15,1);
            w[3].bits[j]=__builtin_amdgcn_mov_dpp(b[3],0x1b,15,15,1);
        }
    }
    D void apply(const f4* xs,int stride,f4* tmp,int lane,int tile,Acc& acc) const {
        int r=lane&3,q=lane>>2;
        Pack w[4];
        if constexpr (P==QuadDpp) dpp(w);
        if constexpr (P==Contiguous) {
#pragma unroll
            for (int i=0;i<4;++i) tmp[64*i+(lane^(2*i))]=v[i];
            exchange();
        }
#pragma unroll
        for (int i=0;i<4;++i) {
            if constexpr (P==Gather) {
                Pack a; a.v=v[i];
#pragma unroll
                for (int j=0;j<4;++j)
                    w[i].bits[j]=__builtin_amdgcn_ds_bpermute(4*(16*r+q),a.bits[j]);
            } else if constexpr (P==Shared) {
                tmp[lane^((lane>>4)*2)]=v[i];
                exchange();
                w[i].v=tmp[16*r+(q^(2*r))];
                exchange();
            } else if constexpr (P==Contiguous) {
                w[i].v=tmp[64*r+(q^(2*r))+16*i];
            }
        }
        if constexpr (P==Contiguous) exchange();
#pragma unroll
        for (int b=0;b<2;++b) {
#pragma unroll
            for (int i=0;i<4;++i) {
                int k=P==QuadDpp ? (lane&12)+i : P==Contiguous ? q+16*i : q;
                Pack x;
                x.v=xs[(4*b+r)*stride+(k^swizzle(r))];
                int t=P==Contiguous ? tile : i;
                if constexpr (P==QuadDpp) t=0;
                acc.s[t][b]=dot4(x,w[i],acc.s[t][b]);
            }
        }
    }
    template<bool Split> D static void store(Acc& acc,int lane,int row,int first,int m,
                                            const bf* bias,bf* y,float* dst) {
        constexpr int tiles=P==QuadDpp ? 1 : 4;
#pragma unroll
        for (int t=0;t<tiles;++t)
#pragma unroll
            for (int b=0;b<2;++b) {
                f4 s=acc.s[t][b];
#pragma unroll
                for (int i=0;i<4;++i) {
                    float z=s[i];
                    z+=__builtin_amdgcn_mov_dpp(z,0x104,15,15,1);
                    z+=__builtin_amdgcn_mov_dpp(z,0x108,15,15,1);
                    if constexpr (P!=QuadDpp) {
                        z+=__shfl_xor(z,16,64);
                        z+=__shfl_xor(z,32,64);
                    }
                    s[i]=z;
                }
                if constexpr (P==QuadDpp) {
                    if ((lane&15)<4)
                        output<Split>(s,b*4,row+(lane>>4)+(lane&3)*4,first,m,bias,y,dst);
                } else if (lane<4)
                    output<Split>(s,b*4,row+t*4+lane,first,m,bias,y,dst);
            }
    }
};

// Cooperative fetch into registers, then publish to the inactive bank.
// All supported C divide 512 or are multiples of 512. Slices end on
// whole slabs, so there are no speculative reads across K or split ends.
template<class Op,int B,int W,int C> struct XSlab {
    static constexpr int width=C/8, threads=64*W, size=width*B;
    static constexpr int copies=size/threads;
    static_assert(size%threads==0 && width%Op::step==0);
    f4 v[copies];
    D void fetch(const f4* x,int pitch,int tid) {
#pragma unroll
        for (int i=0;i<copies;++i) {
            int p=i*threads+tid;
            int b=p/width;
            if constexpr (width%64==0) b=__builtin_amdgcn_readfirstlane(b);
            v[i]=x[b*pitch+p%width];
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    D void publish(f4* page,int tid) const {
#pragma unroll
        for (int i=0;i<copies;++i) {
            int p=i*threads+tid;
            page[p^Op::swizzle(p/width)]=v[i];
        }
    }
};

// Consume a slab while keeping the following W window in flight. Sub
// windows cover successive four-row groups in the contiguous variant.
template<bool More,class Op,int Width>
D void consume(Op& first,const f4* a,int pitch,const f4* page,f4* tmp,int lane,
               typename Op::Acc& sum) {
    constexpr int steps=Width/Op::step*Op::sub;
    Op second;
#pragma unroll
    for (int i=0;i<steps;++i) {
        int next=(i+1)/Op::sub*Op::step + (i+1)%Op::sub*4*pitch;
        Op& curr=i%2 ? second : first;
        Op& after=i%2 ? first : second;
        if (i+1<steps || More) after.load(a+next,pitch);
        curr.apply(page+i/Op::sub*Op::step,Width,tmp,lane,i%Op::sub,sum);
    }
    if constexpr (More && steps%2) first=second;
}

// UC partials and UC counters. All writers complete their stores before
// the leader increments the agent-wide wraparound counter. No thread
// spins. The winning block reads every split in a fixed order.
template<int B,int Rows,int Threads>
D void finish(Workspace* ws,int block,int splits,int tid,int m,
              const bf* bias,bf* y,f4* lds) {
    // The workgroup fence alone compiled to just an LDS wait here.
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __scoped_atomic_thread_fence(__ATOMIC_SEQ_CST,__MEMORY_SCOPE_WRKGRP);
    __syncthreads();
    if (!tid) {
        unsigned ticket=atomicInc(&ws->count[block][0],unsigned(splits-1));
        lds[0][0]=ticket==unsigned(splits-1) ? 1.f : 0.f;
    }
    __syncthreads();
    if (lds[0][0]==0.f) return;
    __scoped_atomic_thread_fence(__ATOMIC_SEQ_CST,__MEMORY_SCOPE_WRKGRP);
    // Fetch multiple adjacent rows per lane for the large batches.
    // Partials have a padded row stride. Y retains the caller's stride.
    constexpr int N=B==8 ? 1 : B==32 ? 2 : 4;
    using Vec = float __attribute__((ext_vector_type(N)));
    int stride=planeStride(m);
    for (int i=N*tid;i<B*Rows;i+=N*Threads) {
        int r=block*Rows+i%Rows;
        if (r>=m) continue;
        int b=i/Rows;
        int idx=b*stride+r;
        Vec p[maxSplits];
#pragma unroll
        for (int j=0;j<maxSplits;++j)
            p[j]=j<splits ? *reinterpret_cast<const Vec*>(ws->part+j*(B*stride)+idx) : Vec{};
        Vec s=p[0];
#pragma unroll
        for (int j=1;j<maxSplits;++j) s+=p[j];
#pragma unroll
        for (int j=0;j<N;++j) if (r+j<m) {
            float v=s[j];
            if (bias) v+=__bfloat162float(bias[r+j]);
            y[b*m+r+j]=__float2bfloat16(v);
        }
    }
}

template<class Op,int B,int W,int C,bool Split>
__global__ __launch_bounds__(64*W) void project(
    const f4* __restrict__ w,const f4* __restrict__ x,const bf* __restrict__ bias,
    bf* __restrict__ y,int m,int pitch,int span,Workspace* ws) {
    using Stage=XSlab<Op,B,W,C>;
    constexpr int width=Stage::width, size=Stage::size, rows=W*Op::rows;
    constexpr int pages=C==1536 ? 1 : 2;
    constexpr int memory=pages*size+W*Op::temp;
    static_assert(memory<=4096);
    __shared__ f4 buf[memory];
    int tid=threadIdx.x,lane=tid&63;
    __builtin_assume(tid<W*64);
    int wave=__builtin_amdgcn_readfirstlane(tid>>6);
    int block=blockIdx.y, slice=blockIdx.x;
    int start=slice*span, end=min(pitch,start+span);
    int row=block*rows+wave*Op::rows;
    // Anchor a partial wave at the right edge and mask overlapping stores.
    int base=min(row,m-Op::rows);
    const f4* a=w+size_t(base)*pitch+Op::offset(lane,pitch);
    f4* tmp=buf+pages*size+wave*Op::temp;
    typename Op::Acc sum={};
    Stage next;
    Op first;
    next.fetch(x+start,pitch,tid);
    first.load(a+start,pitch);
    next.publish(buf,tid);
    __syncthreads();
    int k=start, page=0;
#pragma clang loop unroll(disable)
    for (;pages==2 && k+width<end;k+=width) {
        next.fetch(x+k+width,pitch,tid);
        consume<true,Op,width>(first,a+k,pitch,buf+page,tmp,lane,sum);
        page^=size;
        next.publish(buf+page,tid);
        __syncthreads();
    }
    consume<false,Op,width>(first,a+k,pitch,buf+page,tmp,lane,sum);
    float* dst=Split ? ws->part+size_t(slice)*B*planeStride(m) : nullptr;
    if (row<m) Op::template store<Split>(sum,lane,base,row,m,bias,y,dst);
    if constexpr (Split) finish<B,rows,W*64>(ws,block,gridDim.x,tid,m,bias,y,buf);
}

// Instantiations share the same pipeline, output layout and last-arrival
// protocol. Each name describes batch, mapping, waves, tiles and slab.
using G=Quad<Gather>;
using S=Quad<Shared>;
using Dpp=Quad<QuadDpp>;
using P3=Quad<Contiguous>;
template<int B,int T> using L16=Matrix<B,T,16>;
template<int B,int T> using L8=Matrix<B,T,8>;

#define QUADS(F) F(G,bp,8,512) F(S,lds,8,512) F(Dpp,dpp,8,512) \
                 F(P3,p3,8,512) F(P3,p3,8,1024) F(G,bp,16,1024)
#define MATRICES(F) \
    F(8,L16,8,1,512) F(8,L16,8,2,512) F(8,L16,8,1,1024) \
    F(8,L16,4,2,512) F(8,L8,8,2,512) F(8,L8,16,1,1024) \
    F(8,L16,8,1,1536) F(8,L16,8,2,1536) \
    F(8,L16,4,2,256) F(8,L8,4,2,256) F(8,L8,4,4,256) \
    F(32,L16,8,1,256) F(32,L16,8,2,256) F(32,L8,8,2,256) F(32,L8,8,4,256) \
    F(32,L8,16,2,256) \
    F(64,L16,8,1,128) F(64,L16,8,2,128) F(64,L8,8,2,128) F(64,L8,8,4,128) \
    F(64,L8,16,2,128)
struct Config {
    const char* name;
    int batch,waves,rows,slab;
    int map;
    int (*run)(hipStream_t,const f4*,const f4*,const bf*,bf*,int,int,int);
};

template<class Op,int B,int W,int C>
int run(hipStream_t st,const f4* a,const f4* x,const bf* bias,bf* y,
        int m,int k,int span) {
    constexpr int rows=W*Op::rows;
    int groups=(m-1)/rows+1;
    int splits=span ? (k-1)/span+1 : 1;
    if (k%C || m<Op::rows || groups>65535 || (span && span%C)) return -2;
    if (span) {
        if (!workspace || groups>maxGroups || splits<2 || splits>maxSplits ||
            size_t(splits)*B*planeStride(m)*sizeof(float)>sizeof(Workspace::part)) return -3;
        hipLaunchKernelGGL((project<Op,B,W,C,true>),dim3(splits,groups),W*64,0,st,
                           a,x,bias,y,m,k/8,span/8,workspace);
    } else if constexpr (C!=1536) {
        hipLaunchKernelGGL((project<Op,B,W,C,false>),dim3(1,groups),W*64,0,st,
                           a,x,bias,y,m,k/8,k/8,nullptr);
    } else return -2;
    return int(hipGetLastError());
}

#define QITEM(OP,NAME,W,C) {"b8" #NAME "w" #W "c" #C,8,W,W*16,C,OP::mapping,run<OP,8,W,C>},
#define MITEM(B,OP,W,T,C) {"b" #B #OP "w" #W "t" #T "c" #C,B,W,W*T*16,C,-1,run<OP<B,T>,B,W,C>},
constexpr Config configs[]={ QUADS(QITEM) MATRICES(MITEM) };
#undef QITEM
#undef MITEM
constexpr int spans[]={0,1536,2048,1024,3072,768};
bool applies(const Config& c,int k,int m,int b,int span) {
    if (b!=c.batch || k<=0 || k%c.slab || m<c.rows/c.waves) return false;
    if (c.slab==1536 && span!=c.slab) return false;
    if (!span) return true;
    int n=(k-1)/span+1;
    return span%c.slab==0 && n>=2 && n<=maxSplits && (m-1)/c.rows<maxGroups &&
           size_t(n)*b*planeStride(m)*sizeof(float)<=sizeof(Workspace::part);
}
} // namespace

// One GPU and one serial stream of calls per loaded library instance.
// Never called from ck_run. No allocation, memset or sync in capture.
extern "C" int ck_setup() {
    if (workspace) return 0;
    void* p=nullptr;
    hipError_t e=hipExtMallocWithFlags(&p,sizeof(Workspace),hipDeviceMallocUncached);
    if (e!=hipSuccess) return int(e);
    e=hipMemset(p,0,sizeof(Workspace));
    if (e==hipSuccess) e=hipDeviceSynchronize();
    if (e!=hipSuccess) {
        (void)hipFree(p);
        return int(e);
    }
    workspace=static_cast<Workspace*>(p);
    return 0;
}

extern "C" int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap) {
    if (!out || cap<=0) return 0;
    *out=0;
    if ((gfx!=942 && gfx!=950) || cus<=0) return 0;
    int count=0;
    bool wide=K>=16384 && M<=8192;
    bool full=cus>(gfx==942 ? 152 : 128);
    for (int span : spans) {
        if (wide!=(span!=0)) continue;
        for (const Config& c:configs) {
            if (!applies(c,K,M,B,span)) continue;
            if (gfx==950 && c.map>=0 && c.map!=Contiguous) continue;
            // Shorter slices keep two rounds of groups on the 7B down
            // projection even at 256 rows per group or on a full mask.
            if (B==8 && c.slab==256 && span!=768) continue;
            if (wide) {
                int blocks=((M-1)/c.rows+1)*((K-1)/span+1);
                if (blocks<2LL*cus) continue;
                if (span==768 && c.rows==128 && !full) continue;
                if (span==1024 && (c.map>=0 || (c.rows==128 && !full) ||
                    (K==27648 && !full && c.rows<512) || (B==8 && c.slab!=512))) continue;
                if (span==3072 && (c.rows>128 || full || c.slab<1024)) continue;
                if (span==2048 && c.map>=0 && c.map!=Contiguous) continue;
            } else if (c.rows>128 && M<80LL*cus) continue;
            char name[64];
            int n=snprintf(name,sizeof name,"%s-k%d\n",c.name,span);
            if (count==24 || n>=cap) return count;
            memcpy(out,name,n+1);
            out+=n; cap-=n; ++count;
        }
    }
    return count;
}

extern "C" int ck_run(void* stream,const char* cfg,const void* A,const void* X,
                      const void* bias,void* Y,int M,int K,int B,void*,size_t) {
    if (!cfg || !A || !X || !Y) return -1;
    for (const Config& c:configs) {
        size_t n=strlen(c.name);
        if (strncmp(cfg,c.name,n) || strncmp(cfg+n,"-k",2)) continue;
        for (int span : spans) {
            char num[16];
            snprintf(num,sizeof num,"%d",span);
            if (!strcmp(cfg+n+2,num) && applies(c,K,M,B,span))
                return c.run((hipStream_t)stream,(const f4*)A,(const f4*)X,
                             (const bf*)bias,(bf*)Y,M,K,span);
        }
    }
    return -2;
}
