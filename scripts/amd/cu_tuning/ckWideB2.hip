// Round 18. Exact row bins, private tiles and one local K reduction.
// ck_setup once on the selected GPU before capture. Serialize split calls.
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

// L is the number of contiguous 16-byte packets per row. The group cooperatively
// publishes one panel to alternating LDS pages. All waves read it once.
template<int B,int L,int W> struct Input {
    static constexpr int page=B*L, threads=W==8 && page>=512 ? 512 : 256, copies=page/threads, Dots=L/4;
    f4 data[copies];
    D void load(const f4* x,int pitch,int tid) {
        if (tid<threads) {
#pragma unroll
            for (int j=0;j<copies;++j) {
                int i=j*threads+tid;
                data[j]=x[(i/L)*pitch+i%L];
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    D void publish(f4* shared,int tid) const {
        if (tid<threads) {
#pragma unroll
            for (int j=0;j<copies;++j) {
                int i=j*threads+tid;
                shared[i^((i/L)&(L-1))]=data[j];
            }
        }
        syncLDS();
    }
    D static void read(f4* shared,int tid,int phase,Pack (&reg)[B/16][Dots]) {
        int col=tid%16;
#pragma unroll
        for (int b=0;b<B/16;++b)
#pragma unroll
            for (int j=0;j<Dots;++j)
                reg[b][j].v=shared[(b*16+col)*L+((4*j+tid%64/16)^phase^(col&(L-1)))];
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
    D void pack(f4* tmp,int lane,int phase) {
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
                    v[t][j]=tmp[col*L+((4*j+lane/16)^phase^(col&(L-1)))];
                }
                exchange();
            }
        }
    }
};

// P teams, W/P waves per shared tile. With L16 each wave sees
// 128 K elements. XOR the four 32-element fragments by wave%4 so
// the first register fragment is also the one needed for the tail.
// Two-wave teams additionally use fragment 2. Eight-wave teams
// split each 8-BF16 packet between waves i and i+4.
template<int W,int P,int R,int L> struct Part {
    static constexpr int team=P ? W/P : 1;
    static_assert(!P || (W%P==0 && (team==2 || team==4 || team==8 || team==16)));
    static constexpr int dots=L/4;
    // A team with more waves than 16-element fragments also partitions
    // the four lane quarters. Inactive quarters contribute zero.
    Pack y[2];
    D void load(const f4* a,int pitch,int wave,int lane,int phase) {
        if constexpr (P) {
            int col=lane%16;
            const f4* row=a+((wave/team)*16+col%R)*pitch;
            if constexpr (team>dots) {
                y[0].h[0]={};
                constexpr int lanes=64/(team/(2*dots));
                if (col<R && lane/lanes==(wave%team)/(2*dots))
                    y[0].h[0]=__builtin_nontemporal_load(
                        reinterpret_cast<const b4*>(row+(phase+lane/16))+((wave/dots)&1));
            } else {
#pragma unroll
                for (int j=0;j<dots/team;++j) {
                    y[j].v={};
                    if (col<R) y[j].v=__builtin_nontemporal_load(row+((phase^(8*j))+lane/16));
                }
            }
        }
    }
    template<int B>
    D void apply(const Pack (&reg)[B/16][L/4],int wave,f4 (&s)[B/16]) const {
        if constexpr (P) {
            static_assert(dots/team<=2);
#pragma unroll
            for (int b=0;b<B/16;++b) {
                if constexpr (team>dots) {
                    // Select values, never a runtime address into the X array.
                    b4 lo=reg[b][0].h[0],hi=reg[b][0].h[1];
                    asm("" : "+v"(lo),"+v"(hi));
                    b4 x=(wave & dots) ? hi : lo;
                    s[b]=__builtin_amdgcn_mfma_f32_16x16x16bf16_1k(x,y[0].h[0],s[b],0,0,0);
                } else {
#pragma unroll
                    for (int j=0;j<dots/team;++j)
                        s[b]=dot(reg[b][2*j],y[j],s[b]);
                }
            }
        }
    }
};

template<int B,int W,int T,int L,int P,int Q,int R>
struct Stream {
    static constexpr int N=B/16;
    Input<B,L,W> input;
    Weights<1,L,true> cur;
    f4 sum[T][N], left[N], right[N];

    template<bool More>
    D void sweep(const f4* a,const f4* tail,const f4* x,int pitch,int tid,int wave,
                 f4* shared,f4* tmp) {
        int lane=tid%64,phase=(P||Q)?(wave%(L/4))*4:0;
        Pack reg[N][L/4];
        if constexpr (B==64 && T>=3) asm volatile("" : "+s"(pitch));
        Part<W,P,16,L> p;
        Part<W,Q,R,L> q;
        p.load(tail,pitch,wave,lane,phase);
        if constexpr (Q) q.load(tail+P*16*pitch,pitch,wave,lane,phase);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int i=0;i<T;++i) {
            Weights<1,L,true> next;
            Input<B,L,W> future;
            if (i+1<T) next.load(a+(i+1)*16*pitch,pitch);
            else if constexpr (More) {
                future.load(x+L,pitch,tid);
                next.load(a+L,pitch);
            }
            if (!i) {
                input.publish(shared,tid);
                input.read(shared,tid,phase,reg);
            }
            if (i+1==T && More) input=future;
            cur.pack(tmp,lane,phase);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int j=0;j<L/4;++j)
#pragma unroll
                for (int b=0;b<N;++b)
                    sum[i][b]=dot(reg[b][j],Pack{cur.v[0][j]},sum[i][b]);
            if (!i) {
                p.template apply<B>(reg,wave,left);
                q.template apply<B>(reg,wave,right);
            }
            if (i+1<T || More) cur=next;
        }
    }
};

template<int B,int W,int T,int P,int Q,int R>
struct Output {
    static constexpr int N=B/16, tile=N*64, count=W*T+P+Q, size=count*tile;
    int base,m,splits;
    const bf* bias;
    bf* y;
    f4* parts;
    D void write(int i,f4 s) const {
        int r=(i/tile)*16+(i%16);
        if (r>=(W*T+P)*16+Q*R) return;
        r+=base;
        float v=bias?__bfloat162float(bias[r]):0.f;
#pragma unroll
        for (int j=0;j<4;++j) y[(4*(i%tile/16)+j)*m+r]=__float2bfloat16(s[j]+v);
    }
    D void emit(int i,f4 s) const {
        if (splits==1) write(i,s);
        else parts[blockIdx.x*size+i]=s;
    }
    template<int Teams>
    D void reduce(f4* lds,int tid,int offset) const {
        if constexpr (Teams) {
            constexpr int team=W/Teams;
#pragma unroll
            for (int k=0;k<Teams*tile;k+=W*64) {
                int i=k+tid;
                if (i<Teams*tile) {
                    int start=(i/tile)*team*tile+i%tile;
                    f4 s=lds[start];
#pragma unroll
                    for (int h=1;h<team;++h) s+=lds[start+h*tile];
                    emit(offset*tile+i,s);
                }
            }
        }
    }
    // Every wave retires its own stores before one group-wide
    // arrival. Only the last group rereads this bin's UC partials.
    D void merge(Workspace* ws,f4* buf,int tid) const {
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __scoped_atomic_thread_fence(__ATOMIC_SEQ_CST,__MEMORY_SCOPE_WRKGRP);
        __syncthreads();
        unsigned* last=reinterpret_cast<unsigned*>(buf);
        if (!tid) {
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            *last=atomicInc(ws->arrived+blockIdx.y,unsigned(splits-1));
        }
        __syncthreads();
        if (*last!=unsigned(splits-1)) return;
        asm volatile("" ::: "memory");
#pragma clang loop unroll(disable)
        for (int i=tid;i<size;i+=64*W) {
            f4 s={};
#pragma clang loop unroll(disable)
            for (int j=0;j<splits;j+=8) {
                f4 v[8];
#pragma unroll
                for (int k=0;k<8;++k)
                    v[k]=j+k<splits?parts[(j+k)*size+i]:f4{};
#pragma unroll
                for (int k=0;k<8;++k) s+=v[k];
            }
            write(i,s);
        }
    }
};

template<int B,int W,int T,int L,int P,int Q,int R>
__global__ __launch_bounds__(W*64)
void balanced(const f4* __restrict__ w,const f4* __restrict__ x,const bf* bias,
              bf* y,int m,int pitch,Workspace* ws) {
    static_assert(T>=1 && W>=4 && W<=16 && (R==8 || R==16));
    constexpr int page=B*L,N=B/16,H=(W*T+P)*16+Q*R;
    extern __shared__ f4 buf[];
    int tid=threadIdx.x,lane=tid%64;
    __builtin_assume(tid<W*64);
    int wave=__builtin_amdgcn_readfirstlane(tid/64);
    int base=blockIdx.y*H, slice=blockIdx.x,splits=gridDim.x,n=pitch/L;
    int k=n*slice/splits*L,end=n*(slice+1)/splits*L;
    const f4* a=w+(base+wave*T*16+lane/L)*pitch+lane%L;
    const f4* tail=(P||Q)?w+(base+W*T*16)*pitch:w;
    f4* tmp=buf+2*page+wave*L*16;
    Stream<B,W,T,L,P,Q,R> s={};
    s.input.load(x+k,pitch,tid);
    s.cur.load(a+k,pitch);
    if constexpr (T==1) {
#pragma clang loop unroll(disable)
        for (;k+2*L<end;k+=2*L) {
            s.template sweep<true>(a+k,tail+k,x+k,pitch,tid,wave,buf,tmp);
            s.template sweep<true>(a+k+L,tail+k+L,x+k+L,pitch,tid,wave,buf+page,tmp);
        }
    }
    int flip=0;
#pragma clang loop unroll(disable)
    for (;k+L<end;k+=L) {
        s.template sweep<true>(a+k,tail+k,x+k,pitch,tid,wave,buf+flip,tmp);
        flip^=page;
    }
    s.template sweep<false>(a+k,tail+k,x+k,pitch,tid,wave,buf+flip,tmp);
    using Out=Output<B,W,T,P,Q,R>;
    f4* parts=splits==1?nullptr:ws->parts+blockIdx.y*splits*Out::size;
    Out out{base,m,splits,bias,y,parts};
    if constexpr (P||Q) {
        __syncthreads();
#pragma unroll
        for (int j=0;j<N;++j) {
            int i=wave*Out::tile+j*64+lane;
            if constexpr (P) buf[i]=s.left[j];
            if constexpr (Q) buf[W*Out::tile+i]=s.right[j];
        }
        __syncthreads();
        out.template reduce<P>(buf,tid,W*T);
        if constexpr (Q) out.template reduce<Q>(buf+W*Out::tile,tid,W*T+P);
    }
#pragma unroll
    for (int t=0;t<T;++t)
#pragma unroll
        for (int j=0;j<N;++j)
            out.emit((wave*T+t)*Out::tile+j*64+lane,s.sum[t][j]);
    if (splits>1) out.merge(ws,buf,tid);
}

template<int B,int W,int T,int L,int P,int Q,int R>
int launch(hipStream_t st,const f4* a,const f4* x,const bf* bias,bf* y,
           int m,int k,int splits) {
    constexpr int H=(W*T+P)*16+Q*R;
    constexpr int bytes=std::max(16*L*(2*B+16*W), (P||Q)?2*W*B*16*4:0);
    static_assert(bytes<=65536);
    if (splits>1 && !workspace) return -3;
    dim3 grid(splits,m/H);
    hipLaunchKernelGGL((balanced<B,W,T,L,P,Q,R>),grid,W*64,bytes,st,
                       a,x,bias,y,m,k/8,workspace);
    return int(hipGetLastError());
}
struct Config {
    const char* name;
    int b,h,l;
    decltype(&launch<32,8,2,16,2,1,8>) run;
    bool valid(int k,int m,int batch,int s) const {
        if (batch!=b || m<=0 || m>maxRows || m%h || k<=0 || k>32768 ||
            k%(8*l) || s<1 || s>maxSplits || k/(8*l)<s) return false;
        return s==1 || (size_t(m/h)*((h+15)/16)*16*b*s*sizeof(float)<=sizeof(Workspace::parts));
    }
};
#define PLAN(B,W,T,L,P,Q,R) {"b" #B "w" #W "t" #T "l" #L "p" #P "q" #Q "r" #R, \
    B,(W*T+P)*16+Q*R,L,launch<B,W,T,L,P,Q,R>}
#define SET(B) \
    PLAN(B,8,2,16,2,1,8), PLAN(B,4,4,8,2,1,8), \
    PLAN(B,8,4,8,4,1,16), \
    PLAN(B,4,3,16,2,0,16), PLAN(B,8,1,16,4,2,16), \
    PLAN(B,7,2,16,0,0,16), PLAN(B,7,2,8,0,0,16), \
    PLAN(B,8,2,16,0,0,16), PLAN(B,8,2,8,0,0,16), \
    PLAN(B,8,1,16,0,0,16), PLAN(B,4,2,16,0,0,16), PLAN(B,4,2,16,2,0,16), \
    PLAN(B,4,3,16,0,0,16), PLAN(B,4,3,8,1,1,8), \
    PLAN(B,8,2,16,4,0,16), PLAN(B,8,3,8,2,1,16), \
    PLAN(B,8,3,16,0,0,16), PLAN(B,8,4,16,0,0,16), \
    PLAN(B,8,4,16,4,0,16), \
    PLAN(B,8,2,16,2,0,16), PLAN(B,8,2,16,4,2,16)
constexpr Config configs[]={SET(32), PLAN(32,8,3,16,2,1,16), PLAN(32,16,2,8,4,1,16), PLAN(32,8,5,16,4,0,16), PLAN(32,8,4,16,4,1,16), PLAN(32,4,4,16,2,1,8), SET(64), PLAN(64,8,5,8,4,0,16)};
#undef SET
#undef PLAN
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
    if (limit<65536) { (void)hipFree(p); return -3; }
    workspace=static_cast<Workspace*>(p);
    return 0;
}

extern "C" int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap) {
    if (!out || cap<=0) return 0;
    *out=0;
    if ((gfx!=942 && gfx!=950) || cus<1 || cus>512 ||
        (K==3584 && (M==3584 || M==4608))) return 0;
    int count=0;
    for (auto& c:configs) {
        if (!c.valid(K,M,B,1)) continue;
        int bins=M/c.h;
        auto offer=[&](int s) {
            if (count>=24 || !c.valid(K,M,B,s)) return;
            char name[64];
            int len=snprintf(name,sizeof name,"%s-g%d-s%d\n",c.name,bins*s,s);
            if (len>=cap) return;
            memcpy(out,name,len+1); out+=len; cap-=len; ++count;
        };
        if (M>=16384) {
            if (bins*2>=cus && bins<=4*cus) offer(1);
            if (bins<=cus && 3*bins>=cus && M<100000) offer(2);
        } else {
            int lo=std::max(1,cus/bins);
            lo=std::min(lo,maxSplits);
            if (2*bins*lo>=cus) offer(lo);
            if (bins*lo<cus) offer(lo+1);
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
        int g,s;
        char end;
        if (sscanf(cfg+n,"-g%4d-s%2d%c",&g,&s,&end)!=2 || !c.valid(K,M,B,s) ||
            g!=M/c.h*s) return -2;
        return c.run((hipStream_t)stream,(const f4*)A,(const f4*)X,
                    (const bf*)bias,(bf*)Y,M,K,s);
    }
    return -2;
}
