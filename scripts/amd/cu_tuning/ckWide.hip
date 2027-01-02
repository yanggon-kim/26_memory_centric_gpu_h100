// B=8. A workgroup owns all K for its rows. No setup, global reduction,
// counters or assumptions about scratch, capture or concurrent streams.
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

// L packets per row. One wave load covers 64/L rows.
// A stripe of X is eight rows. A W tile is R rows.
template<int L,int Rows>
struct Packets {
    static constexpr int lines=64/L, loads=Rows/lines;
    f4 data[loads];
    template<bool Stream>
    D void load(const f4* a,int pitch) {
        // Keep row offsets local. Otherwise LICM hoists a 64-bit pointer
        // for every row into the loop preheader.
        if constexpr (L==64) asm volatile("" : "+s"(pitch));
#pragma unroll
        for (int i=0;i<loads;++i) {
            const f4* p=a+i*lines*pitch;
            if constexpr (Stream) data[i]=__builtin_nontemporal_load(p);
            else data[i]=*p;
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    D void transpose(f4* tmp,int lane) const {
#pragma unroll
        for (int i=0;i<loads;++i) {
            int row=lane/L+i*lines;
            tmp[row*L+((lane%L)^row)]=data[i];
        }
        exchange();
    }
};

template<int L,int R>
struct Wave {
    static constexpr int J=R*L/64;
    using X=Packets<L,8>;
    using W=Packets<L,R>;
    const f4* x;
    const f4* w;
    f4* tmp;
    int lane,pitch,step;
    // For R=8, the upper diagonal of the 16x16 result covers the second
    // half of K. Accumulate both halves across all stripes before folding.
    D int packet(int j) const {
        return (lane>>4)+4*j+(R==8 ? (lane&8)*(L/16) : 0);
    }
    D f4 multiply(const f4 (&z)[J],f4 sum) const {
        int row=lane%R;
#pragma unroll
        for (int j=0;j<J;++j)
            sum=dot(z[j],tmp[row*L+(packet(j)^row)],sum);
        exchange();
        return sum;
    }

    // Keep a rolling set of W tiles pending. Once all W loads have
    // issued, start fetching the following stripe's X.
    template<int T,bool More>
    D void stripe(int k,X& raw,f4 (&sum)[T],const f4* last) const {
        constexpr int depth=L==64 ? 1 : (R==16 ? 3 : 4);
        W a[T];
#pragma unroll
        for (int i=0;i<T;++i)
            if (i<depth) a[i].template load<true>((i==T-1 ? last : w+i*R*pitch)+k,pitch);
        raw.transpose(tmp,lane);
        f4 z[J];
        int req=lane&7;
#pragma unroll
        for (int j=0;j<J;++j) z[j]=tmp[req*L+(packet(j)^req)];
        exchange();
#pragma unroll
        for (int i=0;i<T;++i) {
            if constexpr (L==64) {
                // Replace two 16-byte packets at a time.
                // The final tile prefetches X instead of another W.
                int stride=pitch;
                asm volatile("" : "+s"(stride));
#pragma unroll
                for (int j=0;j<8;j+=2) {
#pragma unroll
                    for (int h=j;h<j+2;++h) {
                        if (i+1<T) {
                            const f4* p=i+1==T-1 ? last : w+(i+1)*R*pitch;
                            a[i+1].data[h]=__builtin_nontemporal_load(p+k+h*stride);
                        } else if (More) raw.data[h]=x[k+step+h*stride];
                    }
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (int h=j;h<j+2;++h)
                        tmp[64*h+(lane^h)]=a[i].data[h];
                    __builtin_amdgcn_sched_barrier(0);
                }
                exchange();
            } else {
                if (More && i==(T>depth ? T-depth : 0))
                    raw.template load<false>(x+k+step,pitch);
                a[i].transpose(tmp,lane);
                if (i+depth<T) {
                    const f4* p=i+depth==T-1 ? last : w+(i+depth)*R*pitch;
                    a[i+depth].template load<true>(p+k,pitch);
                }
            }
            sum[i]=multiply(z,sum[i]);
        }
    }

    template<int T>
    D void accumulate(int k,const f4* last) const {
        static_assert(2*T<=L && R>=8);
        f4 sum[T]={};
        if (k<pitch) {
            X raw;
            raw.template load<false>(x+k,pitch);
#pragma clang loop unroll(disable)
            for (;k+step<pitch;k+=step)
                stripe<T,true>(k,raw,sum,last);
            stripe<T,false>(k,raw,sum,last);
        }
        // Reuse the wave-private transpose region for [tile][quartet][row].
#pragma unroll
        for (int i=0;i<T;++i) {
            f4 v=sum[i];
            if constexpr (R==8) {
#pragma unroll
                for (int j=0;j<4;++j) v[j]+=__shfl_xor(v[j],40,64);
            }
            if (lane<32 && (R==16 || !(lane&8)))
                tmp[2*R*i+(lane>>4)*R+lane%R]=v;
        }
    }
};

// Split whole row tiles as evenly as possible over the requested grid.
// A short group instantiates a shorter inner loop, with no dummy W reads.
template<int L,int R,int T>
__global__ __launch_bounds__(L==64 || (R==16 && T>=4) ? 768 : 1024)
void project(const f4* __restrict__ w,const f4* __restrict__ x,
             const bf* bias,bf* y,int pitch,int m) {
    extern __shared__ f4 buf[];
    int lane=threadIdx.x&63;
    int wave=__builtin_amdgcn_readfirstlane(threadIdx.x>>6);
    int waves=blockDim.x/64, groups=gridDim.x, g=blockIdx.x;
    int tiles=(m+R-1)/R;
    int first=tiles*g/groups, count=tiles*(g+1)/groups-first;
    int row=first*R;
    int offset=(lane/L)*pitch+lane%L;
    Wave<L,R> a{x+offset,w+size_t(min(row,m-R))*pitch+offset,buf+wave*R*L,
                lane,pitch,waves*L};
    const f4* last=w+size_t(min(row+(count-1)*R,m-R))*pitch+offset;
    if (count==T) a.template accumulate<T>(wave*L,last);
    else a.template accumulate<T-1>(wave*L,last);
    __syncthreads();

    // Consecutive lanes own adjacent rows, one quartet of requests each.
    // Issue independent LDS reads in fours before adding bias and rounding.
    for (int i=wave;i<count;i+=waves) {
        int base=row+i*R, r=min(base,m-R)+lane%R;
        if (lane<2*R && r>=base) {
            const f4* parts=buf+2*R*i+lane;
            float shift=bias ? __bfloat162float(bias[r]) : 0.f;
            f4 total={};
            int j=0;
#pragma clang loop unroll(disable)
            for (;j+4<=waves;j+=4) {
                f4 group[4];
#pragma unroll
                for (int h=0;h<4;++h) group[h]=parts[(j+h)*R*L];
#pragma unroll
                for (int h=0;h<4;++h) total+=group[h];
            }
            for (;j<waves;++j) total+=parts[j*R*L];
#pragma unroll
            for (int j=0;j<4;++j)
                y[(4*(lane/R)+j)*m+r]=__float2bfloat16(total[j]+shift);
        }
    }
}

struct Plan { int waves,groups,bytes; };
template<int L,int R,int T>
int launch(Plan p,hipStream_t stream,const f4* w,const f4* x,
           const bf* bias,bf* y,int m,int k) {
    hipLaunchKernelGGL((project<L,R,T>),p.groups,p.waves*64,p.bytes,stream,
                       w,x,bias,y,k/8,m);
    return int(hipGetLastError());
}
using Run=decltype(&launch<64,8,2>);
struct Config { int l,r,t; Run run; };
#define ITEM(L,R,T) {L,R,T,launch<L,R,T>}
constexpr Config configs[]={
    ITEM(64,8,2),ITEM(64,8,3),ITEM(64,8,4),ITEM(64,8,5),ITEM(64,8,6),
    ITEM(16,8,2),ITEM(16,8,3),ITEM(16,8,4),ITEM(16,8,5),ITEM(16,8,6),
    ITEM(16,16,2),ITEM(16,16,3),ITEM(16,16,4),ITEM(16,16,5),
    ITEM(16,16,6),ITEM(16,16,7),ITEM(16,16,8)
};
#undef ITEM
int limit=65536;
int up(int a,int b) { return (a+b-1)/b; }
bool shape(int k,int m,int b) {
    return b==8 && k>0 && k<=32768 && k%512==0 && m>=16 && m<=152064;
}
Run plan(int k,int m,int l,int r,int waves,int groups,Plan& p) {
    if ((l!=16 && l!=64) || (r!=8 && r!=16) ||
        waves<1 || waves>(l==64 ? 12 : 16) || waves>k/(8*l) ||
        groups<1 || groups>up(m,r)) return nullptr;
    int bytes=waves*r*l*16;
    if (bytes>limit) return nullptr;
    int t=std::max(2,up(up(m,r),groups));
    for (const auto& c:configs)
        if (l==c.l && r==c.r && t==c.t) {
            if (r==16 && t>=4 && waves>12) return nullptr;
            p={waves,groups,bytes};
            return c.run;
        }
    return nullptr;
}
} // namespace

// Optional. Without setup the selector stays within 64 KiB on both targets.
extern "C" int ck_setup() {
    int dev,bytes;
    hipError_t e=hipGetDevice(&dev);
    if (e==hipSuccess)
        e=hipDeviceGetAttribute(&bytes,hipDeviceAttributeMaxSharedMemoryPerBlock,dev);
    if (e==hipSuccess) limit=std::min(163840,bytes);
    return int(e);
}

extern "C" int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap) {
    if (!out || cap<=0) return 0;
    *out=0;
    if (!shape(K,M,B) || (gfx!=942 && gfx!=950) || cus<1 || cus>512) return 0;
    bool wide=K>8192;
    if (gfx==950 && !wide) return 0;
    int n=0;
    char* start=out;
    auto offer=[&](int l,int r,int waves,int groups) {
        Plan p;
        if (n>=24 || !plan(K,M,l,r,waves,groups,p) ||
            (gfx==942 && p.bytes>65536)) return;
        char name[64];
        int len=snprintf(name,sizeof name,"b8k%d-r%d-w%d-g%d-s1\n",l*8,r,waves,groups);
        if (len>=cap || strstr(start,name)) return;
        memcpy(out,name,len+1);
        out+=len;
        cap-=len;
        ++n;
    };
    if (wide) {
        for (int g:{cus,2*cus}) {
            if (gfx==950) {
                for (int w:{9,10,12,8,6}) offer(64,8,w,g);
            } else {
                for (int w:{8,6,4}) offer(64,8,w,g);
            }
            for (int w:{8,12,16}) {
                offer(16,8,w,g);
                offer(16,16,w,g);
            }
            if (K==18944 && g==cus) {
                offer(16,8,10,g);
                offer(16,8,15,g);
            }
        }
        if (gfx==950 && M==3584 && cus==128) {
            offer(64,8,10,112);
            offer(64,8,8,112);
            offer(64,8,10,224);
        }
    } else if (M>8192) {
        // Choose integral rounds of groups on the enabled mask.
        int rounds=up(up(M,128),cus);
        for (int d=0;d<4;++d) {
            int g=(rounds+d)*cus;
            for (int w:{8,K==3584 ? 7 : 10,12,4})
                offer(16,16,w,g);
        }
        int g=up(up(M,48),cus)*cus;
        for (int w:{8,4}) offer(16,8,w,g);
        offer(64,8,K==3584 ? 7 : 5,g);
    } else {
        for (int g:{cus,2*cus}) {
            for (int w:{K==3584 ? 14 : 10,8,16,K==3584 ? 7 : 5}) {
                offer(16,8,w,g);
                offer(16,16,w,g);
            }
            offer(64,8,K==3584 ? 7 : 5,g);
        }
    }
    return n;
}

extern "C" int ck_run(void* stream,const char* cfg,const void* A,const void* X,
                      const void* bias,void* Y,int M,int K,int B,void*,size_t) {
    if (!cfg || !A || !X || !Y || !shape(K,M,B)) return -1;
    int k,r,w,g,s;
    char extra;
    if (sscanf(cfg,"b8k%3d-r%2d-w%2d-g%5d-s%1d%c",&k,&r,&w,&g,&s,&extra)!=5 ||
        s!=1 || (k!=128 && k!=512)) return -2;
    Plan p;
    Run run=plan(K,M,k/8,r,w,g,p);
    if (!run) return -2;
    return run(p,(hipStream_t)stream,(const f4*)A,(const f4*)X,
               (const bf*)bias,(bf*)Y,M,K);
}
