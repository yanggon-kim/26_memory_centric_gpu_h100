// DIAG2 p3 vector-only stream. All K reductions are local.
// One window = U contiguous 1 KiB wave loads. Device pitch and k offsets
// are in 16-byte packets. No global state on device.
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
#pragma clang loop unroll(disable)
    for (int row=(first+wave)*8;row<end*8;row+=stride*8) {
        int base=min(row,m-8);
        const f4* a=w+size_t(base)*pitch;
        Stripe<8,U> s;
        s.template issue<false>(a,pitch,lane,tmp);
        f4 sum={};
        int k=0;
#pragma clang loop unroll(disable)
        for (;k+128<pitch;k+=128) {
#pragma unroll
            for (int j=0;j<2;++j) {
                int p=k+j*64;
                s.template issue<true>(a+p+64,pitch,lane,tmp);
                sum=apply8<false>(tmp,buf+p,pitch,lane,sum);
            }
        }
        if (k+64<pitch) {
            s.template issue<true>(a+k+64,pitch,lane,tmp);
            sum=apply8<false>(tmp,buf+k,pitch,lane,sum);
            k+=64;
        }
        s.drain(lane,tmp);
        sum=fold(apply8<false>(tmp,buf+k,pitch,lane,sum));
        int r=base+(lane&7);
        if (lane<32 && !(lane&8) && r>=row) write4(sum,bias,y,m,r,(lane>>4)*4);
    }
}

// Quotient/remainder assignment to groups. Each group owns 1..8 tiles.
// Unroll over named accumulators. X is transposed once for all the tiles
// in a K iteration.
template<int U>
__global__ __launch_bounds__(512)
void local8(const f4* __restrict__ w,const f4* __restrict__ x,
            const bf* bias,bf* y,int m,int pitch,bool cyclic) {
    extern __shared__ f4 buf[];
    int lane=threadIdx.x&63,waves=blockDim.x/64;
    int wave=__builtin_amdgcn_readfirstlane(threadIdx.x>>6);
    f4* tmp=buf+512*wave;
    int g=blockIdx.x,groups=gridDim.x, tiles=(m+7)/8;
    int first=cyclic ? g : g*tiles/groups, stride=cyclic ? groups : 1;
    int n=cyclic ? 1+(tiles-1-g)/groups : (g+1)*tiles/groups-first;
    f4 sum[8]={};
    int step=waves*64;
    Stripe<8,U> s;
    int start=wave*64;
    s.template issue<false,false>(x+start,pitch,lane,tmp);
#pragma clang loop unroll(disable)
    for (int k=start;k<pitch;k+=step) {
        f4 z[8];
        const f4* a=w+size_t(min(first*8,m-8))*pitch+k;
        s.template issue<true>(a,pitch,lane,tmp);
#pragma unroll
        for (int j=0;j<8;++j) z[j]=tmp[64*(lane&7)+(packet(lane,j)^(lane&7))];
        exchange();
#pragma unroll
        for (int i=0;i<8;++i) {
            if (i+1==n || i==7) {
                // Publish the last W while starting the next X stripe.
                if (k+step<pitch) s.template issue<true,false>(x+k+step,pitch,lane,tmp);
                else s.drain(lane,tmp);
                sum[i]=apply8<true>(tmp,z,0,lane,sum[i]);
                break;
            }
            const f4* b=w+size_t(min(8*(first+(i+1)*stride),m-8))*pitch+k;
            s.template issue<true>(b,pitch,lane,tmp);
            sum[i]=apply8<true>(tmp,z,0,lane,sum[i]);
        }
    }
    int index=(lane>>4)*8+(lane&7);
#pragma unroll
    for (int i=0;i<8;++i) {
        if (i<n) {
            f4 v=fold(sum[i]);
            if (lane<32 && !(lane&8)) tmp[i*16+index]=v;
        }
    }
    __syncthreads();
    for (int i=wave;i<n;i+=waves) {
        int row=8*(first+i*stride),r=min(row,m-8)+(lane&7);
        if (lane<16 && r>=row) {
            const f4* part=buf+16*i+lane;
            f4 total=part[0];
            int j=1;
            if (waves>=4) {
                f4 a=part[512],b=part[1024],c=part[1536];
                total+=a; total+=b; total+=c;
                j=4;
            }
            if (waves==8) {
                f4 a=part[2048],b=part[2560],c=part[3072],d=part[3584];
                total+=a; total+=b; total+=c; total+=d;
            } else {
#pragma unroll
                for (int h=0;h<3;++h)
                    if (j+h<waves) total+=part[(j+h)*512];
            }
            write4(total,bias,y,m,r,(lane>>3)*4);
        }
    }
}

// For the shared path, get this stripe's X reads into the queue ahead
// of the next W. Avoid waiting on a younger W load to publish X.
template<int N,bool Share>
struct Panel {
    f4 raw[4*N];
    D void start(const f4* x,int pitch,int lane,int wave) {
        if constexpr (Share) {
#pragma unroll
            for (int b=0;b<N;++b)
#pragma unroll
                for (int r=0;r<4;++r)
                    raw[4*b+r]=x[(16*b+wave*4+r)*pitch+lane];
            __builtin_amdgcn_sched_barrier(0);
        }
    }
};

// Full 16-row tile for larger batches. Keep transposed W in registers
// across panels of 16 requests. For tall M four waves own different rows
// and share one X panel. For wide K they own disjoint stripes of one tile.
template<int N,bool Share>
D void panels(const Panel<N,Share>& panel,const f4* x,int pitch,f4* buf,f4* tmp,int lane,int wave,
              f4 (&acc)[N]) {
    f4 weights[16];
    int col=lane&15,q=lane>>4;
#pragma unroll
    for (int j=0;j<16;++j) weights[j]=tmp[64*col+((4*j+q)^col)];
    exchange();
#pragma unroll
    for (int b=0;b<N;++b) {
        constexpr int rows=Share ? 4 : 16;
        int start=Share ? wave*4 : 0;
        f4 raw[rows];
#pragma unroll
        for (int r=0;r<rows;++r) {
            if constexpr (Share) raw[r]=panel.raw[b*4+r];
            else raw[r]=x[(16*b+r)*pitch+lane];
        }
#pragma unroll
        for (int r=0;r<rows;++r) tmp[64*r+(lane^(start+r))]=raw[r];
        if constexpr (Share) __syncthreads();
        else exchange();
        const f4* part=Share ? buf+(col/4)*1024+(col%4)*64 : tmp+64*col;
#pragma unroll
        for (int j=0;j<16;++j)
            acc[b]=dot(part[(4*j+q)^col],weights[j],acc[b]);
        if constexpr (Share) __syncthreads();
        else exchange();
    }
}

template<int N,int U,bool Share>
__global__ __launch_bounds__(256)
void large(const f4* __restrict__ w,const f4* __restrict__ x,
           const bf* bias,bf* y,int m,int pitch) {
    extern __shared__ f4 buf[];
    int lane=threadIdx.x&63, waves=blockDim.x/64;
    int wave=__builtin_amdgcn_readfirstlane(threadIdx.x>>6);
    f4* tmp=buf+1024*wave;
    constexpr int rows=Share ? 64 : 16;
    int step=Share ? 64 : waves*64;
#pragma clang loop unroll(disable)
    for (int base=blockIdx.x*rows;base<m;base+=gridDim.x*rows) {
        int row=base+(Share ? wave*16 : 0);
        const f4* a=w+size_t(min(row,m-16))*pitch;
        int k=Share ? 0 : wave*64;
        Stripe<16,U> s;
        s.template issue<false>(a+k,pitch,lane,tmp);
        f4 acc[N]={};
        Panel<N,Share> panel;
        // Alternate W register sets across the shared loop back edge.
        if constexpr (Share) {
#pragma clang loop unroll(disable)
            for (;k+2*step<pitch;k+=2*step) {
#pragma unroll
                for (int j=0;j<2;++j) {
                    int pos=k+j*step;
                    panel.start(x+pos,pitch,lane,wave);
                    s.template issue<true>(a+pos+step,pitch,lane,tmp);
                    panels<N,Share>(panel,x+pos,pitch,buf,tmp,lane,wave,acc);
                }
            }
        }
#pragma clang loop unroll(disable)
        for (;k+step<pitch;k+=step) {
            panel.start(x+k,pitch,lane,wave);
            s.template issue<true>(a+k+step,
                                   pitch,lane,tmp);
            panels<N,Share>(panel,x+k,pitch,buf,tmp,lane,wave,acc);
        }
        panel.start(x+k,pitch,lane,wave);
        s.drain(lane,tmp);
        panels<N,Share>(panel,x+k,pitch,buf,tmp,lane,wave,acc);
        if constexpr (!Share) {
#pragma unroll
            for (int b=0;b<N;++b) tmp[64*b+lane]=acc[b];
            __syncthreads();
        }
#pragma unroll
        for (int b=0;b<N;++b) {
            if (Share || b%waves==wave) {
                f4 v=acc[b];
                if constexpr (!Share) {
                    v=buf[64*b+lane];
#pragma unroll
                    for (int j=1;j<4;++j)
                        if (j<waves) v+=buf[1024*j+64*b+lane];
                }
                int r=min(row,m-16)+(lane&15);
                if (r>=row) write4(v,bias,y,m,r,16*b+4*(lane>>4));
            }
        }
        if constexpr (!Share) __syncthreads();
    }
}

int limit=65536;
struct Plan { int b,u,waves,groups,bytes; char path; };
bool shape(int k,int m,int b) {
    return (b==8 || b==32 || b==64) && k>=512 && k<=32768 &&
           k%512==0 && m>=16 && m<=152064;
}
bool plan(int k,int m,Plan& p) {
    if (p.u!=4 && (p.b!=8 || p.u!=2)) return false;
    if (p.groups<=0 || p.groups>65535 || p.waves<1 || p.waves>8) return false;
    if (p.b!=8) {
        p.bytes=p.waves*16384;
        if (p.bytes>limit || p.waves>4) return false;
        if (p.path=='m') return p.waves==4 && p.groups<=(m+63)/64;
        return p.path=='k' && p.waves<=k/512;
    }
    int tiles=(m+7)/8;
    p.bytes=p.waves*8192;
    if (p.path=='x' || p.path=='c') {
        p.bytes+=k*16;
        if (p.groups>tiles) return false;
    } else if (p.path=='k' || p.path=='y') {
        if (p.waves>k/512 || p.groups>tiles || p.groups*8<tiles) return false;
    } else return false;
    return p.bytes<=limit;
}
template<int U>
int launch(Plan p,hipStream_t stream,const f4* w,const f4* x,const bf* bias,
           bf* y,int m,int k) {
    if (p.b!=8) {
#define LARGE(N,S) hipLaunchKernelGGL((large<N,4,S>),p.groups,p.waves*64, \
                         p.bytes,stream,w,x,bias,y,m,k/8)
        if (p.b==32) {
            if (p.path=='m') LARGE(2,true);
            else LARGE(2,false);
        } else {
            if (p.path=='m') LARGE(4,true);
            else LARGE(4,false);
        }
#undef LARGE
    } else if (p.path=='x' || p.path=='c')
        hipLaunchKernelGGL((resident<U>),p.groups,p.waves*64,p.bytes,stream,
                           w,x,bias,y,m,k/8,p.path=='c');
    else
        hipLaunchKernelGGL((local8<U>),p.groups,p.waves*64,p.bytes,stream,
                           w,x,bias,y,m,k/8,p.path=='y');
    return int(hipGetLastError());
}
} // namespace

extern "C" int ck_setup() {
    int dev,bytes;
    hipError_t e=hipGetDevice(&dev);
    if (e==hipSuccess)
        e=hipDeviceGetAttribute(&bytes,hipDeviceAttributeMaxSharedMemoryPerBlock,dev);
    if (e==hipSuccess) limit=std::min(bytes,163840);
    return int(e);
}

extern "C" int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap) {
    if (!out || cap<=0) return 0;
    *out=0;
    if (!shape(K,M,B) || (gfx!=942 && gfx!=950) || cus<1 || cus>512) return 0;
    int count=0;
    char* start=out;
    auto offer=[&](char path,int waves,int groups) {
        Plan p{B,4,waves,groups,0,path};
        if (!plan(K,M,p) || (gfx==942 && p.bytes>65536)) return;
        for (int u:{4,2}) {
            if (B!=8 && u==2) continue;
            char name[64];
            int n=snprintf(name,sizeof name,"b%d%c-u%d-w%d-g%d-d0\n",B,path,u,waves,groups);
            if (n>=cap || count>=24 || strstr(start,name)) return;
            memcpy(out,name,n+1);
            out+=n;
            cap-=n;
            ++count;
        }
    };
    if (B!=8) {
        if (K<=8192) {
            offer('m',4,cus);
            offer('m',4,2*cus);
        }
        for (int g:{cus,2*cus})
            if (g==cus || g<=(M+15)/16)
                for (int w:{4,2}) offer('k',w,g);
    } else if (K>8192) {
        for (int g:{cus,2*cus})
            for (int w:{8,6,4}) offer('k',w,g);
        offer('y',4,2*cus);
        offer('y',8,cus);
    } else {
        if (gfx==950) {
            offer('c',8,cus);
            offer('x',8,cus);
            offer('c',4,cus);
            offer('x',4,cus);
            offer('x',4,2*cus);
        }
        int rounds=(M+64*cus-1)/(64*cus);
        offer('y',4,((rounds+1)/2)*2*cus);
        for (int j=0;j<2;++j) {
            int groups=(rounds+j)*cus;
            offer('k',K==3584?7:5,groups);
            offer('k',K==3584?4:8,groups);
            offer('k',K==3584?6:4,groups);
        }
    }
    return count;
}

extern "C" int ck_run(void* stream,const char* cfg,const void* A,const void* X,
                      const void* bias,void* Y,int M,int K,int B,void*,size_t) {
    if (!cfg || !A || !X || !Y || !shape(K,M,B)) return -1;
    Plan p{};
    char extra;
    int d;
    if (sscanf(cfg,"b%2d%c-u%1d-w%2d-g%5d-d%1d%c",&p.b,&p.path,&p.u,&p.waves,
               &p.groups,&d,&extra)!=6 || d!=0 || p.b!=B || !plan(K,M,p)) return -2;
    auto fn=p.u==2 ? launch<2> : launch<4>;
    return fn(p,(hipStream_t)stream,(const f4*)A,(const f4*)X,
              (const bf*)bias,(bf*)Y,M,K);
}
