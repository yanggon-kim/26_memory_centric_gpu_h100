// Round 12 diagnostic. Only -all computes a projection.
// Pitch and offsets are in 16-byte packets. Keep the block size, grid
// and dynamic LDS reservation fixed even for the read-only controls.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
namespace {
using bf=__hip_bfloat16;
using f4=float __attribute__((vector_size(16)));
#define D __device__ __forceinline__

enum Mode { All, NoMF, NoLDSW, NoX, Raw, NoStore, RawLinear };
#if defined(__gfx942__)
constexpr bool residentX=false;
#else
constexpr bool residentX=true;
#endif

// Opaque use of all 128 bits, with one real XOR in the dependency chain.
D f4 checksum(f4 acc,f4 w) {
    asm volatile("" : "+v"(acc) : "v"(w));
    acc[0]=__int_as_float(__float_as_uint(acc[0])^__float_as_uint(w[0]));
    return acc;
}
D void consume(f4 v) { asm volatile("" :: "v"(v)); }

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
template<Mode M,int U>
struct Stripe {
    static constexpr int R=8;
    f4 w[R],direct[R];
    // PublishX is true only when the retiring packet belongs to X.
    template<bool Publish,bool NT=true,bool PublishX=false>
    D void issue(const f4* a,int pitch,int lane,f4* tmp) {
        static_assert(R%U==0);
        // Prevent the outer K loop hoisting a pointer for every W row.
        asm volatile("" : "+s"(pitch));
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
                for (int j=0;j<U;++j) {
                    if constexpr (M==NoLDSW && !PublishX) {
                        // Preserve the U-wide retirement point. Without
                        // a use here LLVM can join the next two windows.
                        consume(w[i+j]);
                        direct[i+j]=w[i+j];
                    } else tmp[(i+j)*64+(lane^(i+j))]=w[i+j];
                }
                __builtin_amdgcn_sched_barrier(0);
            }
#pragma unroll
            for (int j=0;j<U;++j) w[i+j]=incoming[j];
        }
        if constexpr (Publish && (M!=NoLDSW || PublishX)) exchange();
    }
    template<bool PublishX=false>
    D void drain(int lane,f4* tmp) {
#pragma unroll
        for (int i=0;i<R;++i) {
            if constexpr (M==NoLDSW && !PublishX) direct[i]=w[i];
            else tmp[i*64+(lane^i)]=w[i];
        }
        if constexpr (M!=NoLDSW || PublishX) exchange();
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
template<bool Cached,Mode M,int U>
D f4 apply8(const Stripe<M,U>& stripe,const f4* tmp,const f4* x,int pitch,int lane,f4 s) {
    int col=lane&7;
#pragma unroll
    for (int i=0;i<8;++i) {
        int p=packet(lane,i)^col;
        f4 a,b;
        if constexpr (M==NoX) {
            float v=__int_as_float(0x3f803f80);
            a=f4{v,v,v,v};
        } else a=Cached ? x[i] : x[col*pitch+p];
        if constexpr (M==NoLDSW) b=stripe.direct[i];
        else b=tmp[64*col+p];
        if constexpr (M==NoMF) {
            consume(a);
            s=checksum(s,b);
        } else s=dot(a,b,s);
    }
    if constexpr (M!=NoLDSW || !Cached) exchange();
    return s;
}

template<Mode M,int U>
__global__ __launch_bounds__(512)
void resident(const f4* __restrict__ w,const f4* __restrict__ x,
              const bf* bias,bf* y,int m,int pitch,bool contiguous) {
    extern __shared__ f4 buf[];
    int tid=threadIdx.x,lane=tid&63,waves=blockDim.x/64;
    int wave=__builtin_amdgcn_readfirstlane(tid>>6);
    int threads=blockDim.x;
    if constexpr (residentX && M!=NoX) {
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
    }
    f4* tmp=buf+(residentX ? pitch*8 : 0)+wave*512;
    int tiles=(m+7)/8,g=blockIdx.x,groups=gridDim.x;
    int first=contiguous ? g*tiles/groups : g*waves;
    int end=contiguous ? (g+1)*tiles/groups : tiles;
    int stride=contiguous ? waves : groups*waves;
#pragma clang loop unroll(disable)
    for (int row=(first+wave)*8;row<end*8;row+=stride*8) {
        int base=min(row,m-8);
        const f4* a=w+size_t(base)*pitch;
        Stripe<M,U> s;
        // On gfx942 the 80 KiB X panel alone exceeds LDS. Reuse the
        // wave's 8 KiB between W exchanges, retaining X in registers.
        f4 z[8];
        Stripe<M,U> xs;
        auto stage=[&]() __attribute__((always_inline)) {
            if constexpr (!residentX && M!=NoX) {
                xs.template drain<true>(lane,tmp);
#pragma unroll
                for (int i=0;i<8;++i)
                    z[i]=tmp[64*(lane&7)+(packet(lane,i)^(lane&7))];
                exchange();
            }
        };
        auto issue=[&](int p) __attribute__((always_inline)) {
            // Put X in front of W so publishing it doesn't drain W.
            if constexpr (!residentX && M!=NoX)
                xs.template issue<false,false>(x+p,pitch,lane,tmp);
        };
        auto apply=[&](int p,f4 v) __attribute__((always_inline)) {
            if constexpr (residentX) return apply8<false>(s,tmp,buf+p,pitch,lane,v);
            else return apply8<true>(s,tmp,z,0,lane,v);
        };
        issue(0);
        s.template issue<false>(a,pitch,lane,tmp);
        f4 sum={};
        int k=0;
#pragma clang loop unroll(disable)
        for (;k+128<pitch;k+=128) {
#pragma unroll
            for (int j=0;j<2;++j) {
                int p=k+j*64;
                stage();
                issue(p+64);
                s.template issue<true>(a+p+64,pitch,lane,tmp);
                sum=apply(p,sum);
            }
        }
        if (k+64<pitch) {
            stage();
            issue(k+64);
            s.template issue<true>(a+k+64,pitch,lane,tmp);
            sum=apply(k,sum);
            k+=64;
        }
        stage();
        s.drain(lane,tmp);
        sum=fold(apply(k,sum));
        int r=base+(lane&7);
        if constexpr (M==NoStore) consume(sum);
        else if (lane<32 && !(lane&8) && r>=row) write4(sum,bias,y,m,r,(lane>>4)*4);
    }
}

// Quotient/remainder assignment to groups. Each group owns 1..8 tiles.
// Unroll over named accumulators. X is transposed once for all the tiles
// in a K iteration.
template<Mode M,int U>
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
    Stripe<M,U> s;
    int start=wave*64;
    if constexpr (M!=NoX) s.template issue<false,false>(x+start,pitch,lane,tmp);
#pragma clang loop unroll(disable)
    for (int k=start;k<pitch;k+=step) {
        f4 z[8];
        const f4* a=w+size_t(min(first*8,m-8))*pitch+k;
        if constexpr (M==NoX) s.template issue<false>(a,pitch,lane,tmp);
        else {
            s.template issue<true,true,true>(a,pitch,lane,tmp);
#pragma unroll
            for (int j=0;j<8;++j) z[j]=tmp[64*(lane&7)+(packet(lane,j)^(lane&7))];
            exchange();
        }
#pragma unroll
        for (int i=0;i<8;++i) {
            if (i+1==n || i==7) {
                // Publish the last W while starting the next X stripe.
                if (M!=NoX && k+step<pitch) s.template issue<true,false>(x+k+step,pitch,lane,tmp);
                else s.drain(lane,tmp);
                sum[i]=apply8<true>(s,tmp,z,0,lane,sum[i]);
                break;
            }
            const f4* b=w+size_t(min(8*(first+(i+1)*stride),m-8))*pitch+k;
            s.template issue<true>(b,pitch,lane,tmp);
            sum[i]=apply8<true>(s,tmp,z,0,lane,sum[i]);
        }
    }
    int index=(lane>>4)*8+(lane&7);
#pragma unroll
    for (int i=0;i<8;++i) {
        if (i<n) {
            f4 v=fold(sum[i]);
            if constexpr (M==NoStore) consume(v);
            else if (lane<32 && !(lane&8)) tmp[i*16+index]=v;
        }
    }
    if constexpr (M==NoStore) return;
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


// Identical machine code for raw and rawlinear. Spacing within a window,
// between windows and between stripes is uniform for a wave round.
// Consume the old U only after issuing the next U, as in Stripe::issue.
template<int U> struct Read {
    f4 w[8];
    f4 acc={};
    template<bool Refill>
    D void issue(const f4* a,int slot,int window) {
        asm volatile("" : "+s"(slot));
#pragma unroll
        for (int i=0;i<8;i+=U) {
            f4 fresh[U];
#pragma unroll
            for (int j=0;j<U;++j)
                fresh[j]=__builtin_nontemporal_load(a+(i/U)*window+j*slot);
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (Refill) {
#pragma unroll
                for (int j=0;j<U;++j) acc=checksum(acc,w[i+j]);
                __builtin_amdgcn_sched_barrier(0);
            }
#pragma unroll
            for (int j=0;j<U;++j) w[i+j]=fresh[j];
        }
    }
    D void finish() {
#pragma unroll
        for (int i=0;i<8;++i) acc=checksum(acc,w[i]);
        consume(acc);
    }
};

template<bool Tall>
__global__ __launch_bounds__(512)
void readOnly(const f4* w,int m,int pitch,bool linear) {
    constexpr int U=Tall ? 4 : 2;
    int g=blockIdx.x, groups=gridDim.x, tiles=m/8, waves=blockDim.x/64;
    int wave=__builtin_amdgcn_readfirstlane(threadIdx.x>>6);
    int lane=threadIdx.x&63;
    // Tall groups have a contiguous tile range, wide groups own g+i*G.
    // prefix counts all tiles of preceding groups under either assignment.
    int prefix=Tall ? g*tiles/groups : g*(tiles/groups)+min(g,tiles%groups);
    int n=Tall ? (g+1)*tiles/groups-prefix : 1+(tiles-1-g)/groups;
    int rounds=Tall ? n : pitch/64;
    int length=Tall ? pitch/64 : n;
#pragma clang loop unroll(disable)
    for (int r=0;r+wave<rounds;r+=waves) {
        // Pack the short last round using only waves with work. Both
        // modes drain at exactly the same tile or K-stripe boundaries.
        int active=min(waves,rounds-r);
        int offset=Tall ? (prefix+r+wave)*8*pitch : g*8*pitch+(r+wave)*64;
        int slot=linear ? 64 : pitch;
        int window=linear ? active*U*64 : U*pitch;
        int delta=linear ? active*8*64 : (Tall ? 64 : groups*8*pitch);
        if (linear) offset=prefix*8*pitch+r*length*8*64+wave*U*64;
        const f4* a=w+offset+lane;
        Read<U> s;
        s.template issue<false>(a,slot,window);
        if constexpr (Tall) {
            int i=1;
#pragma clang loop unroll(disable)
            for (;i+1<length;i+=2) {
                s.template issue<true>(a+i*delta,slot,window);
                s.template issue<true>(a+(i+1)*delta,slot,window);
            }
            if (i<length) s.template issue<true>(a+i*delta,slot,window);
        } else {
#pragma unroll
            for (int i=1;i<8;++i) {
                if (i>=length) break;
                s.template issue<true>(a+i*delta,slot,window);
            }
        }
        s.finish();
    }
}

constexpr const char* modes[]={"all","noMF","noLDSW","noX","raw","noStore","rawlinear"};
constexpr int grids[]={128,152,256,304};
int tallBytes=0;
bool shape(int k,int m,int b) {
    return b==8 && ((k==5120 && m==55296) || (k==27648 && m==5120));
}
int name(char* buf,int k,int grid,int mode) {
    return snprintf(buf,64,"b8%c-u%d-w8-g%d-d0-%s",k==5120?'c':'y',
                    k==5120 ? 4 : 2,grid,modes[mode]);
}

template<Mode M>
int launch(int groups,hipStream_t stream,const f4* w,const f4* x,const bf* bias,
           bf* y,int m,int k) {
    bool tall=k==5120;
    int bytes=tall ? tallBytes : 65536;
    if (!bytes) return -3;
    if constexpr (M==Raw || M==RawLinear) {
        if (tall) hipLaunchKernelGGL((readOnly<true>),groups,512,bytes,stream,w,m,k/8,M==RawLinear);
        else hipLaunchKernelGGL((readOnly<false>),groups,512,bytes,stream,w,m,k/8,M==RawLinear);
    } else {
        if (tall) hipLaunchKernelGGL((resident<M,4>),groups,512,bytes,stream,w,x,bias,y,m,k/8,true);
        else hipLaunchKernelGGL((local8<M,2>),groups,512,bytes,stream,w,x,bias,y,m,k/8,true);
    }
    return int(hipGetLastError());
}
} // namespace

// Before capture on the selected device, as in ckPre. gfx942 uses the
// wave-private X stage and gfx950 the original 144 KiB reservation.
extern "C" int ck_setup() {
    int dev,limit;
    tallBytes=0;
    hipDeviceProp_t props{};
    hipError_t e=hipGetDevice(&dev);
    if (e==hipSuccess) e=hipGetDeviceProperties(&props,dev);
    if (e==hipSuccess)
        e=hipDeviceGetAttribute(&limit,hipDeviceAttributeMaxSharedMemoryPerBlock,dev);
    if (e!=hipSuccess) return int(e);
    if (!strncmp(props.gcnArchName,"gfx942",6)) tallBytes=65536;
    if (!strncmp(props.gcnArchName,"gfx950",6)) tallBytes=147456;
    if (limit<tallBytes) tallBytes=0;
    return tallBytes ? 0 : -3;
}

extern "C" int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap) {
    if (!out || cap<=0) return 0;
    *out=0;
    if (!shape(K,M,B) || (gfx!=942 && gfx!=950)) return 0;
    for (int g:grids) if (g==cus) {
        int count=0;
        for (int mode=All;mode<=RawLinear;++mode) {
            char cfg[64];
            int len=name(cfg,K,g,mode);
            if (len+2>cap) break;
            memcpy(out,cfg,len);
            out[len]='\n';
            out[len+1]=0;
            out+=len+1;
            cap-=len+1;
            ++count;
        }
        return count;
    }
    return 0;
}

extern "C" int ck_run(void* st,const char* cfg,const void* A,const void* X,
                      const void* bias,void* Y,int M,int K,int B,void*,size_t) {
    if (!cfg || !A || !X || !Y || !shape(K,M,B)) return -1;
    for (int g:grids) {
        for (int mode=All;mode<=RawLinear;++mode) {
            char key[64];
            name(key,K,g,mode);
            if (strcmp(cfg,key)) continue;
#define GO(V) case V: return launch<V>(g,(hipStream_t)st,(const f4*)A,(const f4*)X, \
                                        (const bf*)bias,(bf*)Y,M,K)
            switch (mode) {
                GO(All); GO(NoMF); GO(NoLDSW); GO(NoX); GO(Raw); GO(NoStore); GO(RawLinear);
            }
#undef GO
        }
    }
    return -2;
}
