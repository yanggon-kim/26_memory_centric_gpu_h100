// Round 18. 128 groups of 28 rows, exact equal K for every wave.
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
    template<bool Publish,bool NT=true,int In=R,int Out=R>
    D void issue(const f4* a,int pitch,int lane,f4* tmp) {
        static_assert(R%U==0);
        // Prevent the outer K loop hoisting a pointer for every W row.
        if constexpr (R==8) asm volatile("" : "+s"(pitch));
#pragma unroll
        for (int i=0;i<R;i+=U) {
            f4 incoming[U]={};
#pragma unroll
            for (int j=0;j<U;++j) if (i+j<In) {
                const f4* p=a+(i+j)*pitch+lane;
                if constexpr (NT) incoming[j]=__builtin_nontemporal_load(p);
                else incoming[j]=*p;
            }
            __builtin_amdgcn_sched_barrier(0);
            if constexpr (Publish) {
#pragma unroll
                for (int j=0;j<U;++j) if (i+j<Out) tmp[(i+j)*64+(lane^(i+j))]=w[i+j];
                __builtin_amdgcn_sched_barrier(0);
            }
#pragma unroll
            for (int j=0;j<U;++j) w[i+j]=incoming[j];
        }
        if constexpr (Publish) exchange();
    }
    template<int Out=R> D void drain(int lane,f4* tmp) const {
#pragma unroll
        for (int i=0;i<Out;++i) tmp[i*64+(lane^i)]=w[i];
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
template<bool Half>
D f4 apply8(const f4* tmp,const f4* x,int lane,f4 s) {
    int col=lane&(Half?3:7);
#pragma unroll
    for (int i=0;i<8;++i) {
        int p=packet(lane,i)^col;
        s=dot(x[i],tmp[64*col+p],s);
    }
    exchange();
    return s;
}

// Place one NT W window ahead of the X burst, then immediately issue
// the other W windows. No consumer between the three load sequences.
template<int U>
D void start(Stripe<8,U>& s,Stripe<8,U>& raw,const f4* w,const f4* x,
             int pitch,int lane,f4* tmp) {
#pragma unroll
    for (int i=0;i<8;i+=U) {
#pragma unroll
        for (int j=0;j<U;++j)
            s.w[i+j]=__builtin_nontemporal_load(w+(i+j)*pitch+lane);
        __builtin_amdgcn_sched_barrier(0);
        if (!i) raw.template issue<false,false>(x,pitch,lane,tmp);
    }
}

D void readX(f4 (&z)[8],f4* tmp,int lane) {
#pragma unroll
    for (int j=0;j<8;++j)
        z[j]=tmp[64*(lane&7)+(packet(lane,j)^(lane&7))];
    exchange();
}

struct Rows {
    int g,pitch;
    bool cyclic;
    D int row(int t) const {
        if (!cyclic) return g*28+8*t;
        return t==3 ? 3072+4*g : t*1024+8*g;
    }
    D const f4* addr(const f4* w,int t) const { return w+row(t)*pitch; }
};

D void publish(f4 v,int t,int lane,f4* tmp) {
    v=fold(v);
    if (lane<32 && !(lane&8))
        tmp[t*16+(lane>>4)*8+(lane&7)]=v;
}
D f4 reduce(const f4* p,int waves) {
    f4 v=(p[0]+p[512])+(p[1024]+p[1536]);
#pragma unroll
    for (int j=4;j<8;++j)
        if (j<waves) v+=p[j*512];
    return v;
}

// The short front panel consists of Q 64-column subtiles per wave.
// A lane loads the exact packet MFMA needs directly. For each of the
// eight rows, the eight lanes with that low 3-bit ID cover 128 B.
// XOR 40 at the end folds the two 32-column halves as for full stripes.
template<int Q>
struct Front {
    f4 v[Q];
    template<bool NT,bool Half=false>
    D void load(const f4* a,int pitch,int lane) {
        int off=(lane&(Half?3:7))*pitch+(lane>>4)+((lane&8)>>1);
#pragma unroll
        for (int j=0;j<Q;++j) {
            const f4* p=a+off+8*j;
            if constexpr (Half) v[j]=(lane&4)?f4{}:__builtin_nontemporal_load(p);
            else if constexpr (NT) v[j]=__builtin_nontemporal_load(p);
            else v[j]=*p;
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    D f4 multiply(const Front& w) const {
        f4 acc={};
#pragma unroll
        for (int j=0;j<Q;++j) acc=dot(v[j],w.v[j],acc);
        return acc;
    }
};

// Each wave owns equal K. The inner row loop is straight-line for
// the exact number of tiles in this group, including shorter groups.
template<int T,int U,int Q>
D void stream(const f4* w,const f4* x,Rows r,int lane,int wave,int waves,f4* tmp) {
    int pitch=r.pitch,step=waves*64;
    int k=waves*Q*8+wave*64;
    Stripe<8,U> s,raw;
    f4 sums[T]={};
    if constexpr (Q) {
        Front<Q> a,b;
        int offset=wave*Q*8;
        b.template load<true>(r.addr(w,0)+offset,pitch,lane);
        a.template load<false>(x+offset,pitch,lane);
#pragma unroll
        for (int i=0;i<T-1;++i) {
            Front<Q> next;
            if (i==2) next.template load<true,true>(r.addr(w,3)+offset,pitch,lane);
            else next.template load<true>(r.addr(w,i+1)+offset,pitch,lane);
            sums[i]=a.multiply(b);
            b=next;
        }
        start(s,raw,r.addr(w,0)+k,x+k,pitch,lane,tmp);
        sums[T-1]=a.multiply(b);
    } else start(s,raw,r.addr(w,0)+k,x+k,pitch,lane,tmp);

    auto panel=[&](bool more) __attribute__((always_inline)) {
        raw.drain(lane,tmp);
        f4 z[8];
        readX(z,tmp,lane);
#pragma unroll
        for (int i=0;i<T-1;++i) {
            if (i==2) s.template issue<true,true,4>(r.addr(w,3)+k,pitch,lane,tmp);
            else s.template issue<true>(r.addr(w,i+1)+k,pitch,lane,tmp);
            sums[i]=apply8<false>(tmp,z,lane,sums[i]);
        }
        // Next X and first W both get ahead of this panel's last MFMA.
        if (more) {
            raw.template issue<false,false>(x+k+step,pitch,lane,tmp);
            s.template issue<true,true,8,4>(r.addr(w,0)+k+step,pitch,lane,tmp);
        } else s.template drain<4>(lane,tmp);
        sums[T-1]=apply8<true>(tmp,z,lane,sums[T-1]);
    };
#pragma clang loop unroll(disable)
    for (;k+step<pitch;k+=step) panel(true);
    panel(false);
#pragma unroll
    for (int i=0;i<T;++i) publish(sums[i],i,lane,tmp);
}

template<int W,int U>
__global__ __launch_bounds__(W*64)
void equal28(const f4* __restrict__ w,const f4* __restrict__ x,const bf* bias,
             bf* y,bool cyclic) {
    constexpr int pitch=18944/8, Q=(18944/(64*W))%8;
    extern __shared__ f4 buf[];
    int lane=threadIdx.x%64,wave=__builtin_amdgcn_readfirstlane(threadIdx.x/64);
    Rows rows{int(blockIdx.x),pitch,cyclic};
    int r=rows.row(wave)+(lane&7);
    bool active=wave<4 && lane<16 && (wave!=3 || !(lane&4));
    unsigned shift=0;
    if (bias && active) shift=__builtin_bit_cast(unsigned short,bias[r]);
    __builtin_amdgcn_sched_barrier(0);
    stream<4,U,Q>(w,x,rows,lane,wave,W,buf+512*wave);
    __syncthreads();
    if (active) {
        f4 v=reduce(buf+16*wave+lane,W);
        asm volatile("" : "+v"(shift));
        float b=__uint_as_float(shift<<16);
#pragma unroll
        for (int j=0;j<4;++j) y[(4*(lane/8)+j)*3584+r]=__float2bfloat16(v[j]+b);
    }
}

template<int W,int U>
int launch(hipStream_t stream,const f4* a,const f4* x,const bf* bias,bf* y,bool cyclic) {
    hipLaunchKernelGGL((equal28<W,U>),128,W*64,W*8192,stream,a,x,bias,y,cyclic);
    return int(hipGetLastError());
}

struct Config {
    const char* name;
    bool cyclic;
    decltype(&launch<4,2>) run;
};
#define ITEM(W,U) {"b8k-u" #U "-w" #W "-g128",false,launch<W,U>}, \
                  {"b8y-u" #U "-w" #W "-g128",true,launch<W,U>}
constexpr Config configs[]={ITEM(8,4),ITEM(8,2),ITEM(4,4),ITEM(4,2)};
#undef ITEM
bool valid(int k,int m,int b) { return k==18944 && m==3584 && b==8; }
} // namespace

extern "C" int ck_setup() { return 0; }

extern "C" int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap) {
    if (!out || cap<=0) return 0;
    *out=0;
    if (!valid(K,M,B) || cus<1 || (gfx!=942 && gfx!=950)) return 0;
    int count=0;
    for (auto& c:configs) {
        int n=strlen(c.name);
        if (n+2>cap) break;
        memcpy(out,c.name,n);
        out[n]='\n'; out[n+1]=0;
        out+=n+1; cap-=n+1; ++count;
    }
    return count;
}

extern "C" int ck_run(void* st,const char* cfg,const void* A,const void* X,
                      const void* bias,void* Y,int M,int K,int B,void*,size_t) {
    if (!cfg || !A || !X || !Y || !valid(K,M,B)) return -1;
    for (auto& c:configs) if (!strcmp(cfg,c.name))
        return c.run((hipStream_t)st,(const f4*)A,(const f4*)X,(const bf*)bias,(bf*)Y,c.cyclic);
    return -2;
}
