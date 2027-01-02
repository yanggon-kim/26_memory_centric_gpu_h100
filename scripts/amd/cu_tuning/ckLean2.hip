// ckLean2, B=8. Each group owns its rows through the final store.
// Pitch and offsets are in 16-byte packets. No cross-group state.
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
    int m,pitch,first,stride;
    D int row(int t) const { return (first+t*stride)*8; }
    D const f4* addr(const f4* w,int t) const {
        return w+size_t(min(row(t),m-8))*pitch;
    }
    D void output(f4 v,int t,int lane,const bf* bias,bf* y) const {
        int base=row(t),r=min(base,m-8)+(lane&7);
        if (r>=base) write4(v,bias,y,m,r,(lane>>3)*4);
    }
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
    template<bool NT>
    D void load(const f4* a,int pitch,int lane) {
        int off=(lane&7)*pitch+(lane>>4)+((lane&8)>>1);
#pragma unroll
        for (int j=0;j<Q;++j) {
            const f4* p=a+off+8*j;
            if constexpr (NT) v[j]=__builtin_nontemporal_load(p);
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
            next.template load<true>(r.addr(w,i+1)+offset,pitch,lane);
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
            s.template issue<true>(r.addr(w,i+1)+k,pitch,lane,tmp);
            sums[i]=apply8<true>(tmp,z,0,lane,sums[i]);
        }
        // Next X and first W both get ahead of this panel's last MFMA.
        if (more) {
            raw.template issue<false,false>(x+k+step,pitch,lane,tmp);
            s.template issue<true>(r.addr(w,0)+k+step,pitch,lane,tmp);
        } else s.drain(lane,tmp);
        sums[T-1]=apply8<true>(tmp,z,0,lane,sums[T-1]);
    };
    if constexpr (Q && T==1) {
        // Two sets of weight registers keep a one-tile group from
        // copying a pending load back into its own input at every step.
#pragma clang loop unroll(disable)
        while (k+2*step<pitch) {
            panel(true);
            k+=step;
            panel(true);
            k+=step;
        }
        if (k+step<pitch) {
            panel(true);
            k+=step;
        }
    } else {
#pragma clang loop unroll(disable)
        for (;k+step<pitch;k+=step) panel(true);
    }
    panel(false);
#pragma unroll
    for (int i=0;i<T;++i) publish(sums[i],i,lane,tmp);
}

template<int N,int U,int Q>
__global__ __launch_bounds__(512)
void local(const f4* __restrict__ w,const f4* __restrict__ x,const bf* bias,bf* y,
           int m,int pitch,bool cyclic) {
    extern __shared__ f4 buf[];
    int lane=threadIdx.x&63, waves=blockDim.x/64;
    int wave=__builtin_amdgcn_readfirstlane(threadIdx.x>>6);
    int tiles=(m+7)/8,g=blockIdx.x,groups=gridDim.x;
    int first=cyclic ? g : g*tiles/groups;
    int count=cyclic ? 1+(tiles-1-g)/groups : (g+1)*tiles/groups-first;
    Rows r{m,pitch,first,cyclic ? groups : 1};
    f4* tmp=buf+512*wave;
    // One 16-lane subgroup per output tile. Bring bias in with
    // the initial burst instead of starting a read after the join.
    int i=wave+(lane>>4)*waves;
    int row=r.row(i),out=min(row,m-8)+(lane&7);
    bool active=i<count && out>=row;
    unsigned shift=0;
    if (bias && active) shift=__builtin_bit_cast(unsigned short,bias[out]);
    __builtin_amdgcn_sched_barrier(0);
    if (count==N) stream<N,U,Q>(w,x,r,lane,wave,waves,tmp);
    else stream<N-1,U,Q>(w,x,r,lane,wave,waves,tmp);
    __syncthreads();
    if (active) {
        f4 v=reduce(buf+i*16+(lane&15),waves);
        // Keep the BF16 expansion after the reduction. Otherwise LLVM
        // hoists the shift to the load and drains VMEM before the first W.
        asm volatile("" : "+v"(shift));
        float b=__uint_as_float(shift<<16);
#pragma unroll
        for (int j=0;j<4;++j)
            y[(4*((lane>>3)&1)+j)*m+out]=__float2bfloat16(v[j]+b);
    }
}

// Large M. Keep one (3584) or two (5120) X stripes per wave live
// across the entire static row range. No VMEM drain at the LDS joins.
D void syncLDS() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}
template<int U,int P>
__global__ __launch_bounds__(448)
void tall(const f4* __restrict__ w,const f4* __restrict__ x,const bf* bias,bf* y,
          int m,int pitch,bool cyclic) {
    extern __shared__ f4 buf[];
    constexpr int waves=P==1 ? 7 : 5;
    constexpr int batch=P==1 ? 4 : 8;
    int lane=threadIdx.x&63;
    int wave=__builtin_amdgcn_readfirstlane(threadIdx.x>>6);
    int tiles=(m+7)/8,g=blockIdx.x,groups=gridDim.x;
    int first=cyclic ? g : g*tiles/groups;
    int n=cyclic ? 1+(tiles-1-g)/groups : (g+1)*tiles/groups-first;
    Rows r{m,pitch,first,cyclic ? groups : 1};
    f4* tmp=buf+512*wave;
    const f4* a=w+wave*64;
    Stripe<8,U> s,raw[P];
    start(s,raw[0],r.addr(a,0),x+wave*64,pitch,lane,tmp);
    if constexpr (P==2)
        raw[1].template issue<false,false>(x+(wave+waves)*64,pitch,lane,tmp);
    f4 z[P][8];
#pragma unroll
    for (int j=0;j<P;++j) {
        raw[j].drain(lane,tmp);
        readX(z[j],tmp,lane);
    }

    f4* partial=buf+512*waves;
    f4* mine=partial+16*wave*batch;
    auto tile=[&](int t,int slot,bool last) __attribute__((always_inline)) {
        f4 v={};
        if constexpr (P==2) {
            s.template issue<true>(r.addr(a,t)+waves*64,pitch,lane,tmp);
            v=apply8<true>(tmp,z[0],0,lane,v);
        }
        if (last) s.drain(lane,tmp);
        else s.template issue<true>(r.addr(a,t+1),pitch,lane,tmp);
        publish(apply8<true>(tmp,z[P-1],0,lane,v),slot,lane,mine);
    };
    auto join=[&](int base,int count) __attribute__((always_inline)) {
        syncLDS();
        for (int i=wave;i<count;i+=waves) {
            if (lane<16) {
                const f4* p=partial+i*16+lane;
                f4 total=p[0];
#pragma unroll
                for (int j=1;j<waves;++j) total+=p[j*batch*16];
                r.output(total,base+i,lane,bias,y);
            }
        }
        if (base+count<n) syncLDS();
    };
    int t=0,slot=0;
#pragma clang loop unroll(disable)
    for (;t+2<n;t+=2) {
        tile(t,slot,false);
        tile(t+1,slot+1,false);
        slot+=2;
        if (slot==batch) {
            join(t+2-slot,slot);
            slot=0;
        }
    }
    if (t+1<n) {
        tile(t,slot,false);
        ++slot;
        ++t;
    }
    tile(t,slot,true);
    join(t-slot,slot+1);
}

struct Plan {
    int u,waves,groups,bytes,n,q;
    bool cyclic;
};
bool shape(int k,int m,int b) {
    return b==8 && m>=8 && m<=152064 &&
           (k==3584 || k==5120 || k==18944 || k==27648);
}
bool plan(Plan& p,int k,int m,char path,int u,int waves,int groups) {
    int tiles=(m+7)/8;
    if (groups<1 || groups>tiles || groups>1024 || (u!=2 && u!=4)) return false;
    int bytes=8192*waves;
    int n=std::max(2,(tiles+groups-1)/groups),q=0;
    if (path=='a' || path=='b') {
        if (k==3584 && waves==7) bytes+=waves*1024;
        else if (k==5120 && waves==5) bytes+=waves*2048;
        else return false;
        n=0;
    } else if (path=='k' || path=='y') {
        if (waves<4 || waves>8 || k%(64*waves)) return false;
        int chunks=k/(64*waves);
        if (chunks<8) return false;
        q=chunks%8;
        if (q==0) { if (n>8) return false; }
        else if (q==5 || q==2) { if (n>4) return false; }
        else if (q==6) { if (n>5) return false; }
        else return false;
    } else return false;
    p={u,waves,groups,bytes,n,q,path=='y' || path=='b'};
    return true;
}

template<int U>
int launch(Plan p,hipStream_t stream,const f4* w,const f4* x,const bf* bias,bf* y,
           int m,int pitch) {
#define GO(...) hipLaunchKernelGGL((__VA_ARGS__),p.groups,p.waves*64,p.bytes,stream, \
                                    w,x,bias,y,m,pitch,p.cyclic)
#define CASE(Q,T) case 10*Q+T: GO(local<T,U,Q>); break
#define COMMON(Q) CASE(Q,2); CASE(Q,3); CASE(Q,4)
    if (!p.n) {
        if (p.waves==7) GO(tall<U,1>);
        else GO(tall<U,2>);
    } else switch (10*p.q+p.n) {
        COMMON(0); CASE(0,5); CASE(0,6); CASE(0,7); CASE(0,8);
        COMMON(2);
        COMMON(5);
        COMMON(6); CASE(6,5);
        default: return -2;
    }
#undef COMMON
#undef CASE
#undef GO
    return int(hipGetLastError());
}
} // namespace

extern "C" int ck_setup() { return 0; }

extern "C" int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap) {
    if (!out || cap<=0) return 0;
    *out=0;
    if (!shape(K,M,B) || (gfx!=942 && gfx!=950) || cus<1 || cus>512) return 0;
    char* start=out;
    int count=0,tiles=(M+7)/8;
    auto offer=[&](bool cached,int w,int g) {
        for (char path: {cached?'a':'k',cached?'b':'y'}) {
            for (int u:{4,2}) {
                Plan p;
                if (!plan(p,K,M,path,u,w,g)) continue;
                char name[64];
                int len=snprintf(name,sizeof name,"b8%c-u%d-w%d-g%d\n",path,u,w,g);
                if (count>=24 || len>=cap || strstr(start,name)) continue;
                memcpy(out,name,len+1);
                out+=len; cap-=len; ++count;
            }
        }
    };
    // Smallest grid preserving the ceiling on tiles per group.
    // Rounding down would give 149 groups one four-tile straggler
    // for 448 tiles. With 150 groups the maximum stays at three.
    int depth=(tiles+cus-1)/cus;
    int fit=(tiles+depth-1)/depth;
    if (K==27648) {
        for (int g:{cus,fit,128,160,107}) {
            offer(false,6,g);
            offer(false,8,g);
        }
    } else if (K==18944) {
        for (int g:{cus,fit,112,150,128}) {
            offer(false,8,g);
            offer(false,4,g);
        }
    } else {
        int w=K==3584 ? 7 : 5;
        if (M>8192) {
            offer(true,w,cus);
            if (M==37888) {
                for (int g:{148,128,160,296,256,152}) offer(true,w,g);
            } else {
                for (int g:{fit,128,160,256,304}) offer(true,w,g);
            }
        } else {
            for (int g:{cus,fit,128,160}) offer(false,w,g);
            offer(true,w,cus);
            offer(false,w,2*cus);
        }
    }
    return count;
}

extern "C" int ck_run(void* st,const char* cfg,const void* A,const void* X,
                      const void* bias,void* Y,int M,int K,int B,void*,size_t) {
    if (!cfg || !A || !X || !Y || !shape(K,M,B)) return -1;
    char path,extra;
    int u,w,g;
    Plan p;
    if (sscanf(cfg,"b8%c-u%1d-w%1d-g%4d%c",&path,&u,&w,&g,&extra)!=4 ||
        !plan(p,K,M,path,u,w,g)) return -2;
    return (u==2 ? launch<2> : launch<4>)(p,(hipStream_t)st,(const f4*)A,(const f4*)X,
                                          (const bf*)bias,(bf*)Y,M,K/8);
}
