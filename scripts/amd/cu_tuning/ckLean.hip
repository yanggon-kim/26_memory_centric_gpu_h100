// Round 13. Static B8. ck_setup on the selected device before capture.
// Serialize replays sharing the UC split-K workspace.
#include <cstddef>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
namespace {
using bf=__hip_bfloat16;
using f4=float __attribute__((vector_size(16)));
#define D __device__ __forceinline__

D f4 dot(f4 x,f4 w,f4 s) {
#if defined(__gfx950__)
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(x,w,s,0,0,0);
#else
    using b4=__bf16 __attribute__((vector_size(8)));
    union Pack { f4 v; b4 h[2]; };
    Pack a{x}, b{w};
    s=__builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a.h[0],b.h[0],s,0,0,0);
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a.h[1],b.h[1],s,0,0,0);
#endif
}
D void exchange() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
}

// Two U=4 windows fill an eight-row stripe. Issue U new loads before
// retiring each set of U old loads. U=2 is a matched short-window control.
template<int R,int U>
struct Stripe {
    f4 w[R];
    template<bool Publish,bool NT=true>
    D void issue(const f4* a,int pitch,int lane,f4* tmp) {
        static_assert(R%U==0);
        // Prevent the outer K loop hoisting a pointer for every W row.
        if constexpr (R==8) asm volatile("" : "+s"(pitch));
#pragma unroll
        for (int i=0;i<R;i+=U) {
            f4 incoming[U];
#pragma unroll
            for (int j=0;j<U;++j) {
                const f4* p=a+(i+j)*pitch+lane;
                if constexpr (NT) incoming[j]=__builtin_nontemporal_load(p);
                else incoming[j]=*p;
            }
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (Publish) {
#pragma unroll
                for (int j=0;j<U;++j) tmp[(i+j)*64+(lane^(i+j))]=w[i+j];
                __builtin_amdgcn_sched_barrier(0);
            }
#pragma unroll
            for (int j=0;j<U;++j) w[i+j]=incoming[j];
        }
        if constexpr (Publish) exchange();
    }
    D void drain(int lane,f4* tmp) const {
#pragma unroll
        for (int i=0;i<R;++i) tmp[i*64+(lane^i)]=w[i];
        exchange();
    }
};

D void write4(f4 s,const bf* bias,bf* y,int m,int r,int req) {
    float b=bias ? __bfloat162float(bias[r]) : 0.f;
#pragma unroll
    for (int i=0;i<4;++i) y[(req+i)*m+r]=__float2bfloat16(s[i]+b);
}

// Eight rows. Upper and lower diagonal 8x8 submatrices cover opposite
// halves of the stripe. XOR 40 changes both halves of the output.
D int packet(int lane,int j) { return 4*j+(lane>>4)+4*(lane&8); }
D f4 fold(f4 v) {
#pragma unroll
    for (int i=0;i<4;++i) v[i]+=__shfl_xor(v[i],40,64);
    return v;
}
template<bool Cached>
D f4 apply8(const f4* tmp,const f4* x,int pitch,int lane,f4 s) {
    int col=lane&7;
#pragma unroll
    for (int i=0;i<8;++i) {
        int p=packet(lane,i)^col;
        s=dot(Cached ? x[i] : x[col*pitch+p],tmp[64*col+p],s);
    }
    exchange();
    return s;
}


// Synchronize only LDS. The next W stripe can remain outstanding.
D void syncLDS() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}

constexpr int maxTiles=5120/8, maxSlices=8;
struct Workspace {
    unsigned arrived[maxTiles];
    f4 part[maxTiles][maxSlices][16];
};
Workspace* workspace=nullptr;
int limit=65536;

D void output(f4 v,int tile,int lane,const bf* bias,bf* y,int m) {
    int row=tile*8,r=min(row,m-8)+(lane&7);
    if (r>=row) write4(v,bias,y,m,r,(lane>>3)*4);
}

// All slices use the same producer assignment. Wave p owns offsets
// p, p+waves, ... within each batch. One arrival per producer
// covers ALL its stores for this group, after the last W drain.
D void finish(Workspace* ws,int wave,int waves,int lane,int first,int n,
              int stride,int slices,int batch,const bf* bias,bf* y,int m) {
    if (wave>=min(n,batch)) return;
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __scoped_atomic_thread_fence(__ATOMIC_SEQ_CST,__MEMORY_SCOPE_WRKGRP);
    unsigned old=0;
    if (!lane) old=atomicInc(ws->arrived+first+wave*stride,unsigned(slices-1));
    if (__builtin_amdgcn_readfirstlane(old)!=unsigned(slices-1)) return;
    asm volatile("" ::: "memory");
    if (lane<16) {
        for (int base=0;base<n;base+=batch) {
            for (int i=wave;i<min(batch,n-base);i+=waves) {
                int tile=first+(base+i)*stride;
                const auto& p=ws->part[tile];
                f4 v=p[0][lane]+p[1][lane];
                if (slices>=4) v+=p[2][lane]+p[3][lane];
                else if (slices==3) v+=p[2][lane];
                if (slices>=6) v+=p[4][lane]+p[5][lane];
                else if (slices==5) v+=p[4][lane];
                if (slices==8) v+=p[6][lane]+p[7][lane];
                else if (slices==7) v+=p[6][lane];
                output(v,tile,lane,bias,y,m);
            }
        }
    }
}

// One wave caches up to P disjoint 512-column stripes. Adjacent waves
// read consecutive KiB from each W row. X is never reloaded in the loop.
template<int U,int P,bool Exact>
__global__ __launch_bounds__(P==1 ? 640 : 512)
void cached(const f4* __restrict__ w,const f4* __restrict__ x,
            const bf* bias,bf* y,int m,int pitch,int slices,int bins,
            bool cyclic,Workspace* ws) {
    extern __shared__ f4 buf[];
    int lane=threadIdx.x&63,waves=blockDim.x/64;
    int wave=__builtin_amdgcn_readfirstlane(threadIdx.x>>6);
    f4* tmp=buf+512*wave;
    int g=blockIdx.x/slices,slice=blockIdx.x-g*slices;
    int tiles=(m+7)/8;
    int first=cyclic ? g : g*tiles/bins, stride=cyclic ? bins : 1;
    int n=cyclic ? 1+(tiles-1-g)/bins : (g+1)*tiles/bins-first;
    int stripes=pitch/64;
    int start=stripes*slice/slices+wave, end=stripes*(slice+1)/slices;
    int passes=Exact ? P : 1+(end-1-start)/waves;
    auto address=[&](int t,int pass) __attribute__((always_inline)) {
        int row=min((first+t*stride)*8,m-8);
        return w+size_t(row)*pitch+(start+pass*waves)*64;
    };

    Stripe<8,U> raw[P],s;
#pragma unroll
    for (int j=0;j<P;++j)
        if (j<passes) raw[j].template issue<false,false>(x+(start+j*waves)*64,pitch,lane,tmp);
    s.template issue<false>(address(0,0),pitch,lane,tmp);
    f4 cache[P][8];
#pragma unroll
    for (int j=0;j<P;++j) {
        if (j>=passes) continue;
        raw[j].drain(lane,tmp);
#pragma unroll
        for (int i=0;i<8;++i)
            cache[j][i]=tmp[64*(lane&7)+(packet(lane,i)^(lane&7))];
        exchange();
    }

    // A second LDS region saves a folded FP32 tile until the group
    // reduction. It never aliases the active W transpose.
    int batch=waves==7 ? 4 : 8;
    f4* partial=buf+512*waves;
    auto tile=[&](int t,bool last,int depth) __attribute__((always_inline)) {
        f4 v={};
#pragma unroll
        for (int j=0;j<P-1;++j) {
            if (j+1<depth) {
                s.template issue<true>(address(t,j+1),pitch,lane,tmp);
                v=apply8<true>(tmp,cache[j],0,lane,v);
            }
        }
        if (last) s.drain(lane,tmp);
        else s.template issue<true>(address(t+1,0),pitch,lane,tmp);
        f4 z[8];
#pragma unroll
        for (int i=0;i<8;++i) {
            z[i]=cache[0][i];
            if constexpr (P>=2) if (depth==2) z[i]=cache[1][i];
            if constexpr (P==3) if (depth==3) z[i]=cache[2][i];
        }
        return fold(apply8<true>(tmp,z,0,lane,v));
    };
    int idx=(lane>>4)*8+(lane&7);
    f4* mine=partial+16*wave*batch+idx;
    auto reduce=[&](int base,int count) __attribute__((always_inline)) {
        syncLDS();
        for (int r=wave;r<count;r+=waves) {
            if (lane<16) {
                const f4* p=partial+16*r+lane;
                int d=batch*16;
                f4 total=(p[0]+p[d])+(p[2*d]+p[3*d]);
#pragma unroll
                for (int j=4;j<10;++j)
                    if (j<waves) total+=p[j*d];
                int t=first+(base+r)*stride;
                if (slices==1) output(total,t,lane,bias,y,m);
                else ws->part[t][slice][lane]=total;
            }
        }
        if (base+count<n) syncLDS();
    };
    // Roll the same two sets of W registers through the reduction.
    int t=0,slot=0;
#pragma clang loop unroll(disable)
    for (;t+2<n;t+=2) {
        auto pair=[&](int depth) __attribute__((always_inline)) {
#pragma unroll
            for (int j=0;j<2;++j) {
                f4 v=tile(t+j,false,depth);
                if (lane<32 && !(lane&8)) mine[(slot+j)*16]=v;
            }
        };
        if (passes==P) pair(P);
        else pair(P-1);
        slot+=2;
        if (slot==batch) {
            reduce(t+2-slot,slot);
            slot=0;
        }
    }
    if (t+1<n) {
        f4 v=tile(t,false,passes);
        if (lane<32 && !(lane&8)) mine[slot*16]=v;
        ++slot;
        ++t;
    }
    f4 v=tile(t,true,passes);
    if (lane<32 && !(lane&8)) mine[slot*16]=v;
    reduce(t-slot,slot+1);
    if (slices>1) finish(ws,wave,waves,lane,first,n,stride,slices,batch,bias,y,m);
}

// Full X panel on gfx950. Carry W through the fold and output stores.
template<int U>
__global__ __launch_bounds__(512)
void resident(const f4* __restrict__ w,const f4* __restrict__ x,
              const bf* bias,bf* y,int m,int pitch,bool contiguous) {
    extern __shared__ f4 buf[];
    int tid=threadIdx.x,lane=tid&63,waves=blockDim.x/64;
    int wave=__builtin_amdgcn_readfirstlane(tid>>6);
    int threads=blockDim.x;
    for (int i=tid;i<8*pitch;i+=threads*4) {
        f4 z[4];
#pragma unroll
        for (int j=0;j<4;++j) {
            int p=i+j*threads;
            if (p<8*pitch) z[j]=x[((p>>6)&7)*pitch+(p>>9)*64+lane];
        }
#pragma unroll
        for (int j=0;j<4;++j) {
            int p=i+j*threads,b=(p>>6)&7;
            if (p<8*pitch) buf[b*pitch+(p>>9)*64+(lane^b)]=z[j];
        }
    }
    __syncthreads();
    f4* tmp=buf+pitch*8+wave*512;
    int tiles=(m+7)/8,g=blockIdx.x,groups=gridDim.x;
    int first=contiguous ? g*tiles/groups : g*waves;
    int end=contiguous ? (g+1)*tiles/groups : tiles;
    int stride=contiguous ? waves : groups*waves;
    int row=(first+wave)*8;
    if (row>=end*8) return;
    Stripe<8,U> s;
    s.template issue<false>(w+size_t(min(row,m-8))*pitch,pitch,lane,tmp);
    f4 sum={};
    int k=0;
    auto advance=[&]() __attribute__((always_inline)) {
        int col=k;
        bool wrap=k+64==pitch;
        int nr=wrap ? row+stride*8 : row;
        k=wrap ? 0 : k+64;
        s.template issue<true>(w+size_t(min(nr,m-8))*pitch+k,pitch,lane,tmp);
        sum=apply8<false>(tmp,buf+col,pitch,lane,sum);
        if (wrap) {
            f4 v=fold(sum);
            if (lane<32 && !(lane&8))
                output(v,row/8,(lane>>4)*8+(lane&7),bias,y,m);
            sum={};
        }
        row=nr;
    };
    int remaining=(1+(end*8-1-row)/(stride*8))*(pitch/64);
#pragma clang loop unroll(disable)
    for (;remaining>2;remaining-=2) {
        advance();
        advance();
    }
    if (remaining==2) advance();
    s.drain(lane,tmp);
    sum=fold(apply8<false>(tmp,buf+k,pitch,lane,sum));
    if (lane<32 && !(lane&8))
        output(sum,row/8,(lane>>4)*8+(lane&7),bias,y,m);
}

struct Plan {
    int u,waves,slices,bins,passes,bytes;
    bool cyclic;
};
bool shape(int k,int m,int b) {
    return b==8 && m>=8 && m<=152064 &&
        (k==5120 || k==3584 || ((k==27648 || k==18944) && m<=5120));
}
int up(int n,int d) { return (n+d-1)/d; }
bool plan(Plan& p,int k,int m,int u,int waves,int s,int groups,char path) {
    if ((u!=2 && u!=4) || waves<4 || waves>10 || groups<1 || groups>1024 ||
        s<1 || s>maxSlices || groups%s || groups/s>up(m,8)) return false;
    int bytes=8192*waves,passes=0;
    if (path=='c' || path=='x') {
        if (s!=1 || waves>8 || k>5120) return false;
        bytes+=16*k;
    } else if (path=='k' || path=='y') {
        if ((s>1 && m>5120) || k/512/s<waves) return false;
        bytes+=waves*(waves==7 ? 1024 : 2048);
        passes=up(k/512,waves*s);
        if (passes>3 || (passes>1 && waves>8)) return false;
        // Three panels fit without scratch on uniform partitions only.
        if (passes==3 && 3*waves*s!=k/512) return false;
    } else return false;
    p={u,waves,s,groups/s,passes,bytes,path=='y' || path=='x'};
    return bytes<=limit;
}
template<int U>
int launch(Plan p,hipStream_t stream,const f4* w,const f4* x,
           const bf* bias,bf* y,int m,int k) {
    int groups=p.bins*p.slices;
    bool exact=k/512==p.passes*p.waves*p.slices;
#define RUN(P,E) hipLaunchKernelGGL((cached<U,P,E>),groups,64*p.waves,p.bytes,stream, \
            w,x,bias,y,m,k/8,p.slices,p.bins,p.cyclic,workspace)
    if (!p.passes) hipLaunchKernelGGL((resident<U>),groups,64*p.waves,p.bytes,stream,
                                    w,x,bias,y,m,k/8,!p.cyclic);
    else if (p.passes==1) RUN(1,true);
    else if (p.passes==2) {
        if (exact) RUN(2,true);
        else RUN(2,false);
    } else RUN(3,true);
#undef RUN
    return int(hipGetLastError());
}
} // namespace

extern "C" int ck_setup() {
    if (workspace) return 0;
    int dev,bytes;
    hipError_t e=hipGetDevice(&dev);
    if (e==hipSuccess)
        e=hipDeviceGetAttribute(&bytes,hipDeviceAttributeMaxSharedMemoryPerBlock,dev);
    if (e!=hipSuccess) return int(e);
    void* mem=nullptr;
    e=hipExtMallocWithFlags(&mem,sizeof(Workspace),hipDeviceMallocUncached);
    if (e!=hipSuccess) return int(e);
    e=hipMemset(mem,0,offsetof(Workspace,part));
    if (e==hipSuccess) e=hipDeviceSynchronize();
    if (e!=hipSuccess) { (void)hipFree(mem); return int(e); }
    limit=std::min(bytes,163840);
    workspace=static_cast<Workspace*>(mem);
    return 0;
}

extern "C" int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap) {
    if (!out || cap<=0) return 0;
    *out=0;
    if (!shape(K,M,B) || (gfx!=942 && gfx!=950) || cus<1 || cus>512) return 0;
    int count=0;
    char* start=out;
    auto offer=[&](char path,int w,int s,int g) {
        for (int u:{4,2}) {
            Plan p;
            if (!plan(p,K,M,u,w,s,g,path) || (gfx==942 && p.bytes>65536)) continue;
            char name[64];
            int n=snprintf(name,sizeof name,"b8%c-u%d-w%d-g%d-s%d\n",path,u,w,g,s);
            if (count>=24 || n>=cap || strstr(start,name)) continue;
            memcpy(out,name,n+1);
            out+=n;
            cap-=n;
            ++count;
        }
    };
    if (K<=5120) {
        int w=K==5120 ? 5 : 7;
        for (char path:{'x','c'}) {
            offer(path,8,1,cus);
            offer(path,4,1,cus);
        }
        for (char path:{'k','y'}) {
            offer(path,w,1,cus);
            offer(path,K/512,1,cus);
            offer(path,K==5120 ? 6 : 4,1,cus);
            offer(path,w,1,2*cus);
            if (K==5120) offer(path,7,1,cus);
            else offer(path,4,1,2*cus);
        }
    } else {
        // Keep starts on whole 512-column stripes and avoid an extra
        // scheduling round for slice counts that don't divide the grid.
        auto split=[&](int s,int w) {
            int g=cus/s*s;
            for (char path:{'k','y'}) offer(path,w,s,g);
        };
        if (K==27648) {
            split(4,7);
            split(3,6);
            split(6,9);
            split(6,5);
            split(8,4);
            split(5,6);
        } else {
            split(4,5);
            split(5,4);
            split(3,7);
            split(4,6);
            split(6,4);
            split(3,8);
        }
    }
    return count;
}

extern "C" int ck_run(void* stream,const char* cfg,const void* A,const void* X,
                      const void* bias,void* Y,int M,int K,int B,void*,size_t) {
    if (!cfg || !A || !X || !Y || !shape(K,M,B)) return -1;
    int u,w,g,s;
    char path,extra;
    Plan p;
    if (sscanf(cfg,"b8%c-u%1d-w%2d-g%4d-s%1d%c",&path,&u,&w,&g,&s,&extra)!=5 ||
        !plan(p,K,M,u,w,s,g,path)) return -2;
    if (s>1 && !workspace) return -3;
    return (u==2 ? launch<2> : launch<4>)(p,(hipStream_t)stream,(const f4*)A,
                (const f4*)X,(const bf*)bias,(bf*)Y,M,K);
}
