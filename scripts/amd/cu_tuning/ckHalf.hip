// MI350X, B=8. Call ck_setup once on the selected device before enumeration.
// One stream at a time per library instance, including graph replays.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>

namespace {
using bf = __hip_bfloat16;
using f4 = float __attribute__((vector_size(16)));
#define D __device__ __forceinline__
constexpr int maxRows=152064, maxSplits=16;
struct Workspace {
    unsigned arrived[maxRows/8];
    f4 part[(32u<<20)/sizeof(f4)];
};
Workspace* workspace=nullptr;
int blockLimit=65536;

D void exchange() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
}
D f4 dot(f4 x,f4 w,f4 s) {
#if defined(__gfx950__)
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(x,w,s,0,0,0);
#else
    // The shared build script also compiles a gfx942 image.
    using b4 = __bf16 __attribute__((vector_size(8)));
    union Pack { f4 v; b4 h[2]; };
    Pack a{x}, b{w};
    s=__builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a.h[0],b.h[0],s,0,0,0);
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a.h[1],b.h[1],s,0,0,0);
#endif
}

template<int R> struct Tile {
    // R=8 uses both diagonal 8x8 submatrices, one for each half of K.
    // R=16 repeats the eight X requests and takes the first eight results.
    int lane;
    D int packet(int j) const {
        return (lane>>4)+4*j+(R==8 ? (lane&8)*4 : 0);
    }
    D int index() const { return (lane>>4)*R+lane%R; }
    D bool active() const { return lane<32 && (R==16 || !(lane&8)); }
    D f4 fold(f4 s) const {
        if constexpr (R==8) {
#pragma unroll
            for (int j=0;j<4;++j) s[j]+=__shfl_xor(s[j],40);
        }
        return s;
    }
    D void store(f4 v,int i,const bf* bias,bf* y,int m,int row) const {
        int r=min(row,m-R)+i%R;
        if (r<row) return;
        float off=bias ? __bfloat162float(bias[r]) : 0.f;
#pragma unroll
        for (int j=0;j<4;++j)
            y[(4*(i/R)+j)*m+r]=__float2bfloat16(v[j]+off);
    }
    D void commit(f4 v,int i,bool valid,Workspace* ws,const bf* bias,bf* y,
                  int m,int row,int slice,int splits) const {
        if (splits==1) {
            if (valid) store(v,i,bias,y,m,row);
            return;
        }
        constexpr int n=2*R;
        f4* p=ws->part+row*2*splits;
        if (valid) p[slice*n+i]=v;
        // Same UC publish and wrapping per-tile arrival as ckTeam2.
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __scoped_atomic_thread_fence(__ATOMIC_SEQ_CST,__MEMORY_SCOPE_WRKGRP);
        unsigned old=0;
        if (!lane) old=atomicInc(ws->arrived+row/8,unsigned(splits-1));
        if (__builtin_amdgcn_readfirstlane(old)!=unsigned(splits-1)) return;
        asm volatile("" ::: "memory");
        if (lane<n) {
            f4 total={};
            int s=0;
#pragma clang loop unroll(disable)
            for (;s+4<=splits;s+=4) {
                f4 parts[4];
#pragma unroll
                for (int j=0;j<4;++j) parts[j]=p[(s+j)*n+lane];
#pragma unroll
                for (int j=0;j<4;++j) total+=parts[j];
            }
            for (;s<splits;++s) total+=p[s*n+lane];
            store(total,lane,bias,y,m,row);
        }
    }
};

// A stripe is 512 BF16 columns. Each instruction reads consecutive
// 16-byte packets of a single row, lane 0 through 63. tmp is wave-private.
template<int R> struct Stripe {
    f4 w[R];

    D void load(const f4* a,int pitch) {
#pragma unroll
        for (int r=0;r<R;++r)
            w[r]=__builtin_nontemporal_load(a+r*pitch);
        __builtin_amdgcn_sched_barrier(0);
    }
    // Start Lead rows of the next stripe before publishing the first
    // pair of this one. Replace each pair as its registers become free.
    template<int Lead> D void publish(f4* tmp,int lane,const f4* next,int pitch) {
        f4 incoming[R];
        if constexpr (Lead>0) {
#pragma unroll
            for (int r=0;r<Lead;++r)
                incoming[r]=__builtin_nontemporal_load(next+r*pitch);
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int i=0;i<R;i+=2) {
#pragma unroll
            for (int r=i;r<i+2;++r) tmp[64*r+(lane^r)]=w[r];
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (Lead>0 && Lead<R) {
                if (i+Lead<R) {
#pragma unroll
                    for (int r=i+Lead;r<i+Lead+2;++r)
                        incoming[r]=__builtin_nontemporal_load(next+r*pitch);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
        if constexpr (Lead>0) {
#pragma unroll
            for (int r=0;r<R;++r) w[r]=incoming[r];
        }
        exchange();
    }
    template<bool Cached>
    D static f4 multiply(Tile<R> t,const f4* tmp,const f4* x,int width,f4 s) {
        int row=t.lane%R, req=t.lane&7;
#pragma unroll
        for (int j=0;j<R;++j) {
            int k=t.packet(j);
            f4 a=tmp[64*row+(k^row)];
            f4 z=Cached ? x[j] : x[req*width+(k^req)];
            s=dot(z,a,s);
        }
        exchange();
        return s;
    }
};

// Persistent teams share all eight X vectors in LDS for their entire slice.
// No group barriers at the end of a stripe or an output tile.
template<int R,int Lead>
__global__ __launch_bounds__(R==16 ? 384 : 768)
void resident(const f4* __restrict__ w,const f4* __restrict__ x,
                         const bf* bias,bf* y,Workspace* ws,int m,int pitch,int splits) {
    extern __shared__ f4 buf[];
    int tid=threadIdx.x, lane=tid&63, threads=blockDim.x, waves=threads/64;
    int wave=__builtin_amdgcn_readfirstlane(tid>>6);
    int g=blockIdx.x, slice=g%splits, rank=g/splits;
    int units=pitch/64, start=units*slice/splits*64;
    int width=units*(slice+1)/splits*64-start;
    int workers=((int(gridDim.x)-1-slice)/splits+1)*waves;
    for (int p=tid;p<8*width;p+=4*threads) {
        f4 z[4];
#pragma unroll
        for (int j=0;j<4;++j) {
            int i=p+j*threads, b=(i>>6)&7, k=(i>>9)*64+lane;
            if (i<8*width) z[j]=x[b*pitch+start+k];
        }
#pragma unroll
        for (int j=0;j<4;++j) {
            int i=p+j*threads, b=(i>>6)&7, k=(i>>9)*64+lane;
            if (i<8*width) buf[b*width+(k^b)]=z[j];
        }
    }
    __syncthreads();
    int row=(rank*waves+wave)*R;
    if (row>=m) return;
    Tile<R> t{lane};
    f4* tmp=buf+8*width+wave*64*R;
    w+=start+lane;
    // Two steps per back edge so the next stripe lands directly in the
    // first register set. Keep stores and the split join out of this loop.
#pragma clang loop unroll(disable)
    for (;row<m;row+=workers*R) {
        const f4* base=w+size_t(min(row,m-R))*pitch;
        Stripe<R> a;
        a.load(base,pitch);
        f4 sum={};
        int k=0;
#pragma clang loop unroll(disable)
        for (;k+128<width;k+=128) {
            a.template publish<Lead>(tmp,lane,base+k+64,pitch);
            sum=Stripe<R>::template multiply<false>(t,tmp,buf+k,width,sum);
            a.template publish<Lead>(tmp,lane,base+k+128,pitch);
            sum=Stripe<R>::template multiply<false>(t,tmp,buf+k+64,width,sum);
        }
        if (k+64<width) {
            a.template publish<Lead>(tmp,lane,base+k+64,pitch);
            sum=Stripe<R>::template multiply<false>(t,tmp,buf+k,width,sum);
            k+=64;
        }
        a.template publish<0>(tmp,lane,nullptr,pitch);
        sum=Stripe<R>::template multiply<false>(t,tmp,buf+k,width,sum);
        t.commit(t.fold(sum),t.index(),t.active(),ws,bias,y,m,row,slice,splits);
    }
}

// Local K split. Each wave keeps one 512-column X stripe in registers.
// The same LDS space successively transposes X, transposes W and joins
// partials. No wave accesses another wave's space before the final barrier.
template<int R,int T>
__global__ __launch_bounds__(R==16 ? 512 : 640)
void localK(const f4* __restrict__ w,const f4* __restrict__ x,
                       const bf* bias,bf* y,Workspace* ws,int m,int pitch,int splits) {
    extern __shared__ f4 buf[];
    int lane=threadIdx.x&63, wave=__builtin_amdgcn_readfirstlane(threadIdx.x>>6);
    int waves=blockDim.x/64, slice=blockIdx.x%splits;
    int base=blockIdx.x/splits*(R*T);
    int units=pitch/64, first=units*slice/splits, end=units*(slice+1)/splits;
    int k=(first+wave)*64+lane;
    f4* tmp=buf+wave*64*R;
    Tile<R> t{lane};
    f4 sums[T]={};
    if (first+wave<end) {
        f4 raw[8], z[R];
#pragma unroll
        for (int b=0;b<8;++b) raw[b]=x[b*pitch+k];
        __builtin_amdgcn_sched_barrier(0);
        Stripe<R> a;
        a.load(w+size_t(min(base,m-R))*pitch+k,pitch);
#pragma unroll
        for (int b=0;b<8;++b) tmp[b*64+(lane^b)]=raw[b];
        exchange();
#pragma unroll
        for (int j=0;j<R;++j) z[j]=tmp[64*(lane&7)+(t.packet(j)^(lane&7))];
        exchange();
#pragma unroll
        for (int i=0;i<T;++i) {
            if (i+1<T)
                a.template publish<2>(tmp,lane,w+size_t(min(base+(i+1)*R,m-R))*pitch+k,pitch);
            else a.template publish<0>(tmp,lane,nullptr,pitch);
            sums[i]=t.fold(Stripe<R>::template multiply<true>(t,tmp,z,0,f4{}));
        }
    }
    if (t.active()) {
#pragma unroll
        for (int i=0;i<T;++i) tmp[2*R*i+t.index()]=sums[i];
    }
    __syncthreads();
    for (int i=wave;i<T;i+=waves) {
        int row=base+i*R;
        if (row>=m) break;
        f4 total={};
        if (lane<2*R) {
#pragma unroll
            for (int j=0;j<16;++j)
                if (j<end-first) total+=buf[j*64*R+2*R*i+lane];
        }
        t.commit(total,lane,lane<2*R,ws,bias,y,m,row,slice,splits);
    }
}

struct Plan { int groups,waves,splits,bytes; };
template<int R,int Lead,int T>
int launch(Plan p,hipStream_t stream,const f4* w,const f4* x,const bf* bias,
           bf* y,int m,int k) {
    if constexpr (T==0)
        hipLaunchKernelGGL((resident<R,Lead>),p.groups,p.waves*64,p.bytes,stream,
                           w,x,bias,y,workspace,m,k/8,p.splits);
    else
        hipLaunchKernelGGL((localK<R,T>),p.groups,p.waves*64,p.bytes,stream,
                           w,x,bias,y,workspace,m,k/8,p.splits);
    return int(hipGetLastError());
}
struct Config {
    const char* name;
    int rows,lead,tiles;
    decltype(&launch<8,8,0>) run;
};
#define RES(R,L) {"b8xr" #R "l" #L,R,L,0,launch<R,L,0>}
#define LOCAL(R,T) {"b8kr" #R "t" #T,R,2,T,launch<R,2,T>}
constexpr Config configs[]={
    RES(8,8), RES(16,16), RES(8,2), RES(16,4),
    LOCAL(8,4), LOCAL(8,8), LOCAL(16,2), LOCAL(16,4), LOCAL(8,2),
    LOCAL(8,5), LOCAL(8,7)
};
#undef RES
#undef LOCAL
int up(int n,int d) { return (n+d-1)/d; }
int waveLimit(const Config& c) {
    return c.tiles ? (c.rows==16 ? 8 : 10) : 96/c.rows;
}
bool shape(int k,int m,int b) {
    return b==8 && k>0 && k<=32768 && k%512==0 && m>=16 && m<=maxRows;
}
bool plan(const Config& c,int k,int m,int waves,int groups,int s,Plan& p) {
    if (waves<1 || waves>waveLimit(c) || groups<s || groups>65535 ||
        s<1 || s>maxSplits || s>k/512) return false;
    if (s>1 && (!workspace || size_t(up(m,16)*16)*32*s>sizeof(Workspace::part)))
        return false;
    int stripes=up(k/512,s), bytes=waves*c.rows*1024;
    if (c.tiles) {
        if (groups!=up(m,c.rows*c.tiles)*s || waves!=stripes) return false;
    } else {
        if (groups>1024) return false;
        bytes+=stripes*8192;
    }
    if (bytes>blockLimit) return false;
    p={groups,waves,s,bytes};
    return true;
}
} // namespace

extern "C" int ck_setup() {
    if (workspace) return 0;
    int dev,limit;
    hipError_t e=hipGetDevice(&dev);
    if (e==hipSuccess)
        e=hipDeviceGetAttribute(&limit,hipDeviceAttributeMaxSharedMemoryPerBlock,dev);
    if (e!=hipSuccess) return int(e);
    void* ptr=nullptr;
    e=hipExtMallocWithFlags(&ptr,sizeof(Workspace),hipDeviceMallocUncached);
    if (e!=hipSuccess) return int(e);
    e=hipMemset(ptr,0,offsetof(Workspace,part));
    if (e==hipSuccess) e=hipDeviceSynchronize();
    if (e!=hipSuccess) { (void)hipFree(ptr); return int(e); }
    blockLimit=std::min(limit,163840);
    workspace=static_cast<Workspace*>(ptr);
    return 0;
}

extern "C" int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap) {
    if (!out || cap<=0) return 0;
    *out=0;
    if (gfx!=950 || cus<1 || cus>256 || !shape(K,M,B)) return 0;
    bool small=M<=8192 && K<=8192, wide=K>=16384;
    int count=0, units=K/512;
    for (const auto& c:configs) {
        bool deep=c.lead==c.rows;
        auto offer=[&](int waves,int groups,int s) {
            Plan p;
            if (!plan(c,K,M,waves,groups,s,p)) return;
            char name[64];
            int n=snprintf(name,sizeof name,"%s-w%d-g%d-s%d\n",c.name,waves,groups,s);
            if (count>=24 || n>=cap) return;
            memcpy(out,name,n+1);
            out+=n;
            cap-=n;
            ++count;
        };
        if (c.tiles) {
            // Odd tile counts target 40 or 56 rows per CU at half.
            if ((c.tiles&1) && (!small || cus>128 || M<=c.rows*(c.tiles-1)*cus))
                continue;
            if (!small && c.tiles*c.rows<32) continue;
            // One wave per 512 columns. Bound the number of waves by LDS.
            int limit=std::min(waveLimit(c),blockLimit/(1024*c.rows));
            if (limit<1) continue;
            int s=up(units,limit);
            offer(up(units,s),up(M,c.rows*c.tiles)*s,s);
            if (small && !(c.tiles&1) && s==1 && units>1)
                offer(up(units,2),up(M,c.rows*c.tiles)*2,2);
            continue;
        }
        int w=64/c.rows;
        if (small) {
            offer(w,cus,1);
            if (deep && cus<=128) offer(w,cus,2);
            continue;
        }
        // On the full mask prefer the small lead. At half try both at
        // equal group counts, then raise the number of independent waves.
        if (cus>128 && deep) {
            offer(w,cus,wide ? up(units,10) : 1);
            continue;
        }
        if (wide) {
            int s=up(units,10);
            offer(w,cus,s);
            offer(w,cus,s+1);
            int even=std::min(cus/s,up(M,64));
            while (even>1 && up(M,64)%even) --even;
            if (even*s!=cus && even*s>=cus*3/4) offer(w,even*s,s);
            if (deep) {
                offer(w+16/c.rows,cus,s);
                offer(w,cus,std::max(1,s-1));
            }
        } else {
            offer(w,cus,1);
            if (deep) {
                offer(w+16/c.rows,cus,1);
                if (c.rows==8) offer(K==5120 ? 9 : 12,cus,1);
                offer(w,2*cus,1);
            }
            offer(w,cus,2);
        }
        // Also covers devices with a reduced dynamic LDS ceiling.
        int room=(blockLimit-32768)/8192;
        if (room>=1) {
            int s=up(units,room);
            offer(w/2,2*cus,s);
        }
    }
    return count;
}

extern "C" int ck_run(void* stream,const char* cfg,const void* A,const void* X,
                      const void* bias,void* Y,int M,int K,int B,void*,size_t) {
    if (!cfg || !A || !X || !Y || !shape(K,M,B)) return -1;
    for (const auto& c:configs) {
        size_t n=strlen(c.name);
        if (strncmp(cfg,c.name,n)) continue;
        int waves,groups,s;
        char extra;
        Plan p;
        if (sscanf(cfg+n,"-w%2d-g%5d-s%2d%c",&waves,&groups,&s,&extra)!=3 ||
            !plan(c,K,M,waves,groups,s,p)) return -2;
        return c.run(p,(hipStream_t)stream,(const f4*)A,(const f4*)X,
                     (const bf*)bias,(bf*)Y,M,K);
    }
    return -2;
}
