// One wave per row tile. No W transpose. Call ck_setup once before
// enumeration/capture, then serialize replays on the selected device.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdio>
#include <cstring>
#include <cstddef>
#include <algorithm>

namespace {
using bf=__hip_bfloat16;
using f4=float __attribute__((vector_size(16)));
using b4=__bf16 __attribute__((vector_size(8)));
union Pack { f4 v; b4 h[2]; int word[4]; };
#define D __device__ __forceinline__
constexpr int maxRows=152064, maxS=8, queues=8;
struct Workspace {
    unsigned ticket[maxS][queues][32];
    unsigned arrive[maxRows/2];
    float part[maxRows*4*maxS];
};
Workspace* ws=nullptr;
int blockLimit=65536;

template<bool Dot> struct Sum {
    f4 s;
    D void add(Pack x,Pack w) {
#ifdef __gfx950__
        if constexpr (Dot) {
#pragma unroll
            for (int i=0;i<4;++i)
                asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(s[0])
                    : "v"(x.word[i]),"v"(w.word[i]));
            return;
        }
#endif
        s=__builtin_amdgcn_mfma_f32_4x4x4bf16_1k(x.h[0],w.h[0],s,0,0,0);
        s=__builtin_amdgcn_mfma_f32_4x4x4bf16_1k(x.h[1],w.h[1],s,0,0,0);
    }
    // For MFMA, only the diagonal of each four-lane product has
    // matching K coordinates. Gather it before the wave sum.
    D float reduce() const {
#define SHIFT(x,d) __builtin_amdgcn_mov_dpp(x,d,15,15,1)
        float z=s[0];
#ifdef __gfx950__
        if constexpr (Dot) {
            z+=SHIFT(z,0x118);
            z+=SHIFT(z,0x114);
            z+=SHIFT(z,0x112);
            z+=SHIFT(z,0x111);
        } else
#endif
        {
            z+=SHIFT(s[1],0x101);
            z+=SHIFT(s[2],0x102);
            z+=SHIFT(s[3],0x103);
            z+=SHIFT(z,0x104);
            z+=SHIFT(z,0x108);
            z=SHIFT(z,0x11f);
        }
        z+=SHIFT(z,0x142);
        z+=SHIFT(z,0x143);
        return z; // lane 63
#undef SHIFT
    }
};

template<int U> struct Window {
    Pack w[U];
    D void load(const f4* a,int pitch) {
#pragma unroll
        for (int i=0;i<U;++i) w[i].v=__builtin_nontemporal_load(a+i*pitch);
        __builtin_amdgcn_sched_barrier(0);
    }
};

struct Queue {
    unsigned* ctr;
    int lane,limit;
    bool dynamic;
    unsigned ticket=0;
    D void ask() {
        if (dynamic && !lane) ticket=atomicInc(ctr,unsigned(limit-1));
        __builtin_amdgcn_sched_barrier(0);
    }
};

template<int B,int R> D void finish(float (&s)[B][R],int lane,Workspace* mem,
    int row,int base,int slice,int splits,int m,const bf* bias,bf* y) {
    if (splits==1) {
        if (lane==63) {
#pragma unroll
            for (int i=0;i<R;++i) if (base+i>=row) {
                float off=bias ? __bfloat162float(bias[base+i]) : 0.f;
#pragma unroll
                for (int b=0;b<B;++b) y[b*m+base+i]=__float2bfloat16(s[b][i]+off);
            }
        }
        return;
    }
    constexpr int size=B*R;
    float* p=mem->part+row*B*splits;
    if (lane==63) {
#pragma unroll
        for (int b=0;b<B;++b)
#pragma unroll
            for (int i=0;i<R;++i) p[slice*size+b*R+i]=s[b][i];
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __scoped_atomic_thread_fence(__ATOMIC_SEQ_CST,__MEMORY_SCOPE_WRKGRP);
    unsigned old=0;
    if (!lane) old=atomicInc(mem->arrive+row/R,unsigned(splits-1));
    if (__builtin_amdgcn_readfirstlane(old)!=unsigned(splits-1)) return;
    asm volatile("" ::: "memory");
    int r=base+lane%R;
    if (lane<size && r>=row) {
        float v[maxS];
#pragma unroll
        for (int j=0;j<maxS;++j) v[j]=j<splits ? p[j*size+lane] : 0.f;
        float z=0;
#pragma unroll
        for (int j=0;j<maxS;++j) z+=v[j];
        if (bias) z+=__bfloat162float(bias[r]);
        y[lane/R*m+r]=__float2bfloat16(z);
    }
}

// Every load covers 64 adjacent packs or 1 KiB. Issue the next U rows
// before using this window, including across the next K stripe.
template<int B,int R,int U,bool Dot>
D void stripe(int k,bool more,const f4* a,int pitch,Pack (&x)[B],
              Window<U>& first,Sum<Dot> (&acc)[B][R],Queue& q) {
    Window<U> second;
#pragma unroll
    for (int i=0;i<R/U;++i) {
        Window<U>& now=i%2 ? second : first;
        Window<U>& next=i%2 ? first : second;
        if (i+1<R/U) next.load(a+64*k+(i+1)*U*pitch,pitch);
        else if (more) next.load(a+64*(k+1),pitch);
        else q.ask();
#pragma unroll
        for (int j=0;j<U;++j)
#pragma unroll
            for (int b=0;b<B;++b) acc[b][i*U+j].add(x[b],now.w[j]);
    }
    if constexpr ((R/U)%2) {
        if (more) first=second;
    }
}

template<int B,int R,int U,bool Dot,int Cache>
__global__ __launch_bounds__(1024) void one(const f4* __restrict__ w,
    const f4* __restrict__ x,const bf* __restrict__ bias,bf* __restrict__ y,
    Workspace* mem,int m,int pitch,int splits,int nq) {
    static_assert(R%U==0 && (!Cache || B==1));
    extern __shared__ f4 page[];
    int tid=threadIdx.x,lane=tid&63, waves=blockDim.x/64;
    int g=blockIdx.x,slice=g%splits,rank=g/splits;
    int start=(pitch/64*slice/splits)*64;
    int width=(pitch/64*(slice+1)/splits)*64-start;
#pragma unroll 4
    for (int i=tid;i<B*width;i+=blockDim.x)
        page[i]=x[(i/width)*pitch+start+i%width];
    __syncthreads();
    Pack resident[Cache?Cache:1];
#pragma unroll
    for (int i=0;i<Cache;++i) resident[i].v=page[i*64+lane];

    int workers=((int(gridDim.x)-1-slice)/splits+1)*waves;
    int worker=rank*waves+__builtin_amdgcn_readfirstlane(tid/64);
    int shards=nq?nq:1, id=worker%shards;
    int tiles=(m+R-1)/R;
    int limit=(tiles+shards-1-id)/shards;
    int stride=(workers+shards-1-id)/shards;
    int t=worker/shards;
#pragma clang loop unroll(disable)
    while (t<limit) {
        int row=(t*shards+id)*R, base=min(row,m-R);
        const f4* a=w+size_t(base)*pitch+start+lane;
        Queue q{mem->ticket[slice][id],lane,limit,nq!=0};
        Window<U> first;
        first.load(a,pitch);
        Sum<Dot> acc[B][R]={};
        if constexpr (Cache) {
#pragma unroll
            for (int k=0;k<Cache;++k) {
                Pack z[1]={resident[k]};
                stripe(k,k+1<Cache,a,pitch,z,first,acc,q);
            }
        } else {
            int k=0;
#pragma clang loop unroll(disable)
            for (;k+1<width/64;++k) {
                Pack z[B];
#pragma unroll
                for (int b=0;b<B;++b) z[b].v=page[b*width+64*k+lane];
                stripe(k,true,a,pitch,z,first,acc,q);
            }
            Pack z[B];
#pragma unroll
            for (int b=0;b<B;++b) z[b].v=page[b*width+64*k+lane];
            stripe(k,false,a,pitch,z,first,acc,q);
        }
        float s[B][R];
#pragma unroll
        for (int b=0;b<B;++b)
#pragma unroll
            for (int i=0;i<R;++i) s[b][i]=acc[b][i].reduce();
        finish(s,lane,mem,row,base,slice,splits,m,bias,y);
        // Exactly limit claims, including out-of-range terminal claims.
        t=stride+(nq ? int(__builtin_amdgcn_readfirstlane(q.ticket)) : t);
    }
}

struct Plan { int groups,waves,splits,queues,bytes; };
template<int B,int R,int U,bool Dot,int Cache>
int launch(Plan p,hipStream_t st,const f4* w,const f4* x,const bf* bias,bf* y,int m,int k) {
    hipLaunchKernelGGL((one<B,R,U,Dot,Cache>),p.groups,64*p.waves,p.bytes,st,
                       w,x,bias,y,ws,m,k/8,p.splits,p.queues);
    return int(hipGetLastError());
}
struct Config {
    const char* name;
    int batch,rows,u,cache;
    bool dot;
    decltype(&launch<1,4,2,true,0>) run;
};
#define ITEM(B,R,U,DOT,C) {"b" #B #DOT "r" #R "u" #U "c" #C,B,R,U,C,DOT,launch<B,R,U,DOT,C>}
constexpr bool dot=true,mf=false;
constexpr Config configs[]={
    ITEM(1,4,2,dot,0), ITEM(1,4,2,mf,0),
    ITEM(1,4,2,dot,10), ITEM(1,4,2,mf,10),
    ITEM(1,4,2,dot,7), ITEM(1,4,2,mf,7),
    ITEM(1,2,2,dot,0), ITEM(1,2,2,mf,0),
    ITEM(1,4,4,dot,0), ITEM(1,4,4,mf,0),
    ITEM(1,8,4,dot,0), ITEM(1,8,4,mf,0),
    ITEM(4,2,2,dot,0), ITEM(4,2,2,mf,0),
    ITEM(4,4,2,dot,0), ITEM(4,4,2,mf,0)
};
#undef ITEM
bool valid(const Config& c,int k,int m,int b,Plan& p) {
    if (b!=c.batch || k<=0 || k>32768 || k%512 || m<c.rows || m>maxRows ||
        p.groups<1 || p.groups>1024 || (p.waves!=8 && p.waves!=16) ||
        p.splits<1 || p.splits>maxS || p.splits>p.groups || p.splits>k/512 ||
        (p.queues!=0 && p.queues!=1 && p.queues!=queues)) return false;
    if (c.cache && (p.splits!=1 || c.cache*512!=k)) return false;
    p.bytes=((k/512+p.splits-1)/p.splits)*1024*b;
    return p.bytes<=blockLimit;
}
} // namespace

extern "C" int ck_setup() {
    if (ws) return 0;
    int dev,limit;
    hipError_t e=hipGetDevice(&dev);
    if (e==hipSuccess)
        e=hipDeviceGetAttribute(&limit,hipDeviceAttributeMaxSharedMemoryPerBlock,dev);
    if (e!=hipSuccess) return int(e);
    void* p=nullptr;
    e=hipExtMallocWithFlags(&p,sizeof(Workspace),hipDeviceMallocUncached);
    if (e!=hipSuccess) return int(e);
    e=hipMemset(p,0,offsetof(Workspace,part));
    if (e==hipSuccess) e=hipDeviceSynchronize();
    if (e!=hipSuccess) { (void)hipFree(p); return int(e); }
    ws=static_cast<Workspace*>(p);
    blockLimit=limit;
    return 0;
}

extern "C" int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap) {
    if (!out || cap<=0) return 0;
    *out=0;
    if ((gfx!=942 && gfx!=950) || cus<1 || cus>512) return 0;
    bool tall=M>=16384,wide=K>=16384;
    int count=0;
    for (auto& c:configs) {
        if (c.batch!=B || (c.dot && gfx!=950)) continue;
        auto offer=[&](int w,int g,int s,int q) {
            Plan p{cus*g,w,s,q,0};
            if (!valid(c,K,M,B,p) || p.bytes*g>(gfx==950?163840:65536)) return;
            char buf[64];
            int n=snprintf(buf,sizeof buf,"%s-w%d-g%d-s%d-q%d\n",c.name,w,p.groups,s,q);
            if (count==24 || n>=cap) return;
            memcpy(out,buf,n+1);
            out+=n; cap-=n; ++count;
        };
        if (tall) {
            offer(16,1,1,8);
            if (B==4 || c.rows==4) offer(16,1,1,0);
            if (c.rows==4 && c.u==2 && !c.cache) {
                offer(8,2,1,8);
                offer(16,1,1,1);
                if (B==1) {
                    offer(16,2,1,8);
                    offer(16,2,1,0);
                }
            }
        } else if (!c.cache && c.rows<=4) {
            int s=(B==4 && wide)?4:1;
            offer(16,1,s,0);
            if (!wide || B==4) offer(16,1,s,8);
            if (wide && B==1) {
                offer(16,1,2,8);
                offer(16,1,4,8);
            }
            if (wide && c.u==2) {
                if (B==1 && c.rows==4) offer(16,1,4,0);
                offer(16,1,8,8);
            }
            if (!wide) offer(8,1,1,0);
        }
    }
    return count;
}

extern "C" int ck_run(void* stream,const char* cfg,const void* A,const void* X,
                      const void* bias,void* Y,int M,int K,int B,void*,size_t) {
    if (!ws) return -3;
    if (!cfg || !A || !X || !Y) return -1;
    for (auto& c:configs) {
        size_t n=strlen(c.name);
        if (strncmp(cfg,c.name,n)) continue;
        Plan p{};
        char end;
        if (sscanf(cfg+n,"-w%2d-g%4d-s%1d-q%1d%c",&p.waves,&p.groups,&p.splits,&p.queues,&end)!=4 ||
            !valid(c,K,M,B,p)) return -2;
        return c.run(p,(hipStream_t)stream,(const f4*)A,(const f4*)X,(const bf*)bias,(bf*)Y,M,K);
    }
    return -2;
}
