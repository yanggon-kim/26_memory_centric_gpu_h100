// Persistent M16 and slab-streaming M16. Both use wave-level FP32 partials.
// Run ck_setup on the selected device before enumeration and capture.
// One device, serial launches per library instance, as for ckX.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <cstddef>

namespace {
using bf = __hip_bfloat16;
using f4 = float __attribute__((vector_size(16)));
using b4 = __bf16 __attribute__((vector_size(8)));
union Pack { f4 v; b4 h[2]; int bits[4]; };
#define D __device__ __forceinline__

constexpr int maxSlices=128, maxRows=152064;
struct Workspace {
    unsigned ticket[maxSlices][32]; // separate lines for independent queues
    unsigned arrived[maxRows/4];
    f4 part[(272u<<20)/sizeof(f4)];
};
Workspace* workspace=nullptr;
int blockLimit=65536;

D void exchange() {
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

D f4 dot(Pack x, Pack w, f4 s) {
    s = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(x.h[0],w.h[0],s,0,0,0);
    return __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(x.h[1],w.h[1],s,0,0,0);
}

// One wave owns one tile. Partial layout [tile][slice][request quartet][row].
// Each tile occupies exactly rows * B * splits floats, including short
// tiles at the end of the guided queue. No other tile touches this range.
struct Output {
    Workspace* ws;
    const bf* bias;
    bf* y;
    int m, row, slice, splits, lane, tiles;
    bool dynamic;
    unsigned next=0;

    // Get in the VMEM queue behind the last W window. Its operands can
    // become ready even while this single-lane atomic is outstanding.
    D void request() {
        if (dynamic && !lane)
            next=atomicInc(&ws->ticket[slice][0],unsigned(tiles-1));
        __builtin_amdgcn_sched_barrier(0);
    }

    template<int Rows> D void write(f4 a,int index) const {
        int r=min(row,m-Rows)+index%Rows;
        if (r<row) return;
        float off=bias ? __bfloat162float(bias[r]) : 0.f;
#pragma unroll
        for (int j=0;j<4;++j)
            y[(4*(index/Rows)+j)*m+r]=__float2bfloat16(a[j]+off);
    }

    template<int B,int Rows,int Active,int N>
    D void commit(f4 (&v)[N]) const {
        constexpr int size=B*Rows/4;
        static_assert(N*Active==size);
        if (splits==1) {
            if (lane<Active) {
#pragma unroll
                for (int i=0;i<N;++i) write<Rows>(v[i],i*Active+lane);
            }
            return;
        }
        f4* parts=ws->part+row*(B/4)*splits;
        if (lane<Active) {
#pragma unroll
            for (int i=0;i<N;++i) parts[slice*size+i*Active+lane]=v[i];
        }
        // All stores are from this wave. UC storage on every die.
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __scoped_atomic_thread_fence(__ATOMIC_SEQ_CST,__MEMORY_SCOPE_WRKGRP);
        unsigned old=0;
        if (!lane) old=atomicInc(ws->arrived+row/4,unsigned(splits-1));
        if (__builtin_amdgcn_readfirstlane(old)!=unsigned(splits-1)) return;
        asm volatile("" ::: "memory");

        // Use all lanes in the winning wave for the larger tiles.
        // Issue independent UC reads before consuming the results.
        for (int i=lane;i<size;i+=64) {
            f4 s={};
            int j=0;
#pragma clang loop unroll(disable)
            for (;j+8<=splits;j+=8) {
                f4 p[8];
#pragma unroll
                for (int a=0;a<8;++a) p[a]=parts[(j+a)*size+i];
#pragma unroll
                for (int a=0;a<8;++a) s+=p[a];
            }
            f4 tail[7];
#pragma unroll
            for (int a=0;a<7;++a) tail[a]=j+a<splits ? parts[(j+a)*size+i] : f4{};
#pragma unroll
            for (int a=0;a<7;++a) s+=tail[a];
            write<Rows>(s,i);
        }
    }
};

template<int R,int U,bool Linear> struct Window {
    Pack data[R][U];

    D void load(const f4* a, int pitch) {
#pragma unroll
        for (int t = 0; t < R; ++t)
#pragma unroll
            for (int i = 0; i < U; ++i) {
                int offset = i*16;
                data[t][i].v = __builtin_nontemporal_load(a + t*4*pitch + offset);
            }
        __builtin_amdgcn_sched_barrier(0);
    }

    D void apply(const f4* x, int stride, int lane, f4 (&sum)[R][2]) const {
        int r = lane&3, q = lane>>2;
        Pack z[U][2];
#pragma unroll
        for (int i = 0; i < U; ++i)
#pragma unroll
            for (int b = 0; b < 2; ++b)
                z[i][b].v = x[(4*b+r)*stride + (q ^ (Linear ? 4*b+r : 2*r)) + i*16];
#pragma unroll
        for (int t = 0; t < R; ++t) {
#pragma unroll
            for (int i = 0; i < U; ++i) {
                Pack a;
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    a.bits[j] = __builtin_amdgcn_ds_bpermute(4*(16*r+q),data[t][i].bits[j]);
#pragma unroll
                for (int b = 0; b < 2; ++b) sum[t][b] = dot(z[i][b],a,sum[t][b]);
            }
        }
    }
};

// Guided uses eight then four rows. Tail uses eight after M16 and
// retains M16's X swizzle through the Linear specialization.
template<int R,int U,bool Linear=false>
D void quad(const f4* w,int pitch,const f4* x,int width,Output& out) {
    int lane=out.lane;
    const f4* a=w+size_t(min(out.row,out.m-4*R))*pitch;
    f4 sums[R][2]={};
    {
        a+=(lane>>4)*pitch+(lane&15);
        constexpr int step=U*16;
        int d=0;
        if (width>=step) {
            Window<R,U,Linear> first,second;
            first.load(a,pitch);
#pragma clang loop unroll(disable)
            for (;d+3*step<=width;d+=2*step) {
                second.load(a+d+step,pitch);
                first.apply(x+d,width,lane,sums);
                first.load(a+d+2*step,pitch);
                second.apply(x+d+step,width,lane,sums);
            }
            bool two=d+2*step<=width;
            if (two) second.load(a+d+step,pitch);
            out.request();
            if (two) {
                first.apply(x+d,width,lane,sums);
                second.apply(x+d+step,width,lane,sums);
                d+=2*step;
            } else {
                first.apply(x+d,width,lane,sums);
                d+=step;
            }
        } else out.request();
        // All slices have a whole number of 128-column runs.
#pragma clang loop unroll(disable)
        for (;d<width;d+=16) {
            Window<R,1,Linear> last;
            last.load(a+d,pitch);
            last.apply(x+d,width,lane,sums);
        }
    }
    f4 v[2*R];
#pragma unroll
    for (int t=0;t<R;++t)
#pragma unroll
        for (int b=0;b<2;++b) {
            f4 s=sums[t][b];
#pragma unroll
            for (int i=0;i<4;++i) {
                float z=s[i];
                z+=__builtin_amdgcn_mov_dpp(z,0x104,15,15,1);
                z+=__builtin_amdgcn_mov_dpp(z,0x108,15,15,1);
                z+=__shfl_xor(z,16,64);
                z+=__shfl_xor(z,32,64);
                s[i]=z;
            }
            v[b*R+t]=s;
        }
    out.commit<8,4*R,4>(v);
}

// Same four 256-byte runs per load for all modes. Words is the
// number of dwords transposed per LDS pass. X stays in its own region.
template<int B,int Words,bool Deep> struct Matrix {
    static constexpr int N=(B+15)/16, step=16;
    f4 data[4];
    D void load(const f4* a,int pitch) {
#pragma unroll
        for (int j=0;j<4;++j)
            data[j]=__builtin_nontemporal_load(a+4*j*pitch);
        __builtin_amdgcn_sched_barrier(0);
    }
    D void apply(const f4* x,int width,f4* tmp,int lane,f4 (&s)[N]) const {
        int col=lane&15, q=lane>>4, req=col%B;
        if constexpr (Words==4) {
#pragma unroll
            for (int j=0;j<4;++j) {
                int r=q+4*j;
                tmp[16*r+(col^r)]=data[j];
            }
            exchange();
#pragma unroll
            for (int j=0;j<4;++j) {
                Pack w;
                w.v=tmp[16*col+((4*j+q)^col)];
#pragma unroll
                for (int b=0;b<N;++b) {
                    Pack z;
                    z.v=x[(req+16*b)*width+((4*j+q)^req)];
                    s[b]=dot16(z,w,s[b]);
                }
            }
            exchange();
            return;
        }
        using Piece=int __attribute__((ext_vector_type(Words)));
        Piece* buf=reinterpret_cast<Piece*>(tmp);
        Pack w[4];
#pragma unroll
        for (int part=0;part<4/Words;++part) {
#pragma unroll
            for (int j=0;j<4;++j) {
                int r=q+4*j;
                Pack a;
                a.v=data[j];
                Piece v;
#pragma unroll
                for (int i=0;i<Words;++i) v[i]=a.bits[part*Words+i];
                buf[16*r+(col^r)]=v;
            }
            exchange();
#pragma unroll
            for (int j=0;j<4;++j) {
                Piece v=buf[16*col+((4*j+q)^col)];
#pragma unroll
                for (int i=0;i<Words;++i) w[j].bits[part*Words+i]=v[i];
            }
            exchange();
        }
#pragma unroll
        for (int j=0;j<4;++j)
#pragma unroll
            for (int b=0;b<N;++b) {
                Pack z;
                z.v=x[(req+16*b)*width+((4*j+q)^req)];
                s[b]=dot16(z,w[j],s[b]);
            }
    }
    D static void compute(const f4* w,int pitch,const f4* x,int width,f4* tmp,Output& out) {
        int lane=out.lane;
        const f4* a=w+size_t(min(out.row,out.m-16)+lane/16)*pitch+lane%16;
        Matrix first,second;
        f4 s[N]={};
        first.load(a,pitch);
        int k=0;
        // Maintain two prefetched windows ahead of the one in use.
        if constexpr (Deep) {
            if (width>=3*step) {
                Matrix third;
                second.load(a+step,pitch);
#pragma clang loop unroll(disable)
                for (; k+4*step<width; k+=3*step) {
                    third.load(a+k+2*step,pitch);
                    first.apply(x+k,width,tmp,lane,s);
                    first.load(a+k+3*step,pitch);
                    second.apply(x+k+step,width,tmp,lane,s);
                    second.load(a+k+4*step,pitch);
                    third.apply(x+k+2*step,width,tmp,lane,s);
                }
                // One extra resident window. Hand the rest to the drain.
                first.apply(x+k,width,tmp,lane,s);
                first=second;
                k+=step;
            }
        }
#pragma clang loop unroll(disable)
        for (;k+2*step<width;k+=2*step) {
            second.load(a+k+step,pitch);
            first.apply(x+k,width,tmp,lane,s);
            first.load(a+k+2*step,pitch);
            second.apply(x+k+step,width,tmp,lane,s);
        }
        if (k+step<width) second.load(a+k+step,pitch);
        out.request();
        if (k+step<width) {
            first.apply(x+k,width,tmp,lane,s);
            second.apply(x+k+step,width,tmp,lane,s);
        } else first.apply(x+k,width,tmp,lane,s);
        out.commit<B,16,B==8?32:64>(s);
    }
};

enum Kind { M16, Guided, Half, Quarter, Deep, Tail };
__host__ __device__ constexpr int words(Kind k) {
    return k==Guided ? 0 : k==Quarter ? 1 : k==Half || k==Tail ? 2 : 4;
}
template<int B,Kind K,int W>
__global__ __launch_bounds__(W*64) void team(
    const f4* __restrict__ w,const f4* __restrict__ x,const bf* __restrict__ bias,
    bf* __restrict__ y,Workspace* ws,int pitch,int m,int splits,int cut,bool dynamic) {
    extern __shared__ f4 shared[];
    constexpr int unit=16; // eight BF16s per pack
    constexpr bool matrix=K!=Guided;
    constexpr int rows=matrix ? 16 : 8;
    int tid=threadIdx.x, lane=tid&63;
    __builtin_assume(tid<64*W);
    int wave=__builtin_amdgcn_readfirstlane(tid>>6);
    int g=blockIdx.x, groups=gridDim.x;
    int slice=g%splits, rank=g/splits;
    int workers=((groups-1-slice)/splits+1)*W;
    int units=pitch/unit;
    int start=(units*slice/splits)*unit;
    int width=(units*(slice+1)/splits)*unit-start;
    // Load X only once. The low four pack bits are swizzled, so
    // subtracting a 128-column run from the address preserves the map.
    constexpr int threads=W*64;
    for (int p=tid;p<B*width;p+=4*threads) {
        f4 z[4];
#pragma unroll
        for (int j=0;j<4;++j) {
            int i=p+j*threads;
            int b=(i>>4)%B, k=i/(16*B)*16+(i&15);
            if (i<B*width) z[j]=x[b*pitch+start+k];
        }
#pragma unroll
        for (int j=0;j<4;++j) {
            int i=p+j*threads;
            int b=(i>>4)%B, k=i/(16*B)*16+(i&15);
            int mask=matrix ? b&15 : (b&3)*2;
            if (i<B*width) shared[b*width+(k^mask)]=z[j];
        }
    }
    __syncthreads();
    f4* tmp=matrix ? shared+B*width+64*words(K)*wave : nullptr;
    constexpr int last=(K==Guided || K==Tail) ? rows/2 : rows;
    int tiles=cut+(m-rows*cut+last-1)/last;
    int tile=rank*W+wave;
#pragma clang loop unroll(disable)
    while (tile<tiles) {
        int row=tile<cut ? rows*tile : rows*cut+(tile-cut)*last;
        Output out{ws,bias,y,m,row,slice,splits,lane,tiles,dynamic};
        if constexpr (K==Guided) {
            if (tile<cut) quad<2,2>(w+start,pitch,shared,width,out);
            else quad<1,4>(w+start,pitch,shared,width,out);
        } else if constexpr (K==Tail) {
            if (tile<cut) Matrix<B,2,false>::compute(w+start,pitch,shared,width,tmp,out);
            else quad<2,2,true>(w+start,pitch,shared,width,out);
        } else Matrix<B,words(K),K==Deep>::compute(w+start,pitch,shared,width,tmp,out);
        tile=workers+(dynamic ? int(__builtin_amdgcn_readfirstlane(out.next)) : tile);
    }
}

// For larger batches, keep the same wave output layout but divide the
// slice into cooperative X slabs. This cuts the number of UC splits.
// 16 rows per tile. XOR the low four pack bits with the row.
template<int B,int T> struct Stripe {
    static constexpr int L=16;
    static constexpr int rows=16*T, step=L, temp=16*L, batches=(B+15)/16;
    static constexpr int lines=64/L, loads=16/lines;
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
    D void apply(const f4* xs,int stride,f4* tmp,int lane,Acc& acc) const {
        int col=lane&15, q=lane>>4, req=col%B;
        // Reuse X from registers across tiles where there is room for
        // it alongside both W windows and the FP32 accumulators.
        constexpr bool reuse=T>1 && B==32;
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

template<bool More,class Op,int Width>
D void consume(Op& first,const f4* a,int pitch,const f4* page,f4* tmp,int lane,
               typename Op::Acc& sum) {
    constexpr int steps=Width/Op::step;
    Op second;
#pragma unroll
    for (int i=0;i<steps;++i) {
        int next=(i+1)*Op::step;
        Op& curr=i%2 ? second : first;
        Op& after=i%2 ? first : second;
        if (i+1<steps || More) after.load(a+next,pitch);
        curr.apply(page+i*Op::step,Width,tmp,lane,sum);
    }
    if constexpr (More && steps%2) first=second;
}

template<int B,int W,int T,int C>
__global__ __launch_bounds__(64*W) void streamTiles(
    const f4* __restrict__ w,const f4* __restrict__ x,const bf* __restrict__ bias,
    bf* __restrict__ y,Workspace* ws,int pitch,int m,int splits) {
    using Op=Stripe<B,T>;
    using Stage=XSlab<Op,B,W,C>;
    constexpr int width=Stage::width,size=Stage::size;
    extern __shared__ f4 buf[];
    int tid=threadIdx.x,lane=tid&63;
    __builtin_assume(tid<64*W);
    int wave=__builtin_amdgcn_readfirstlane(tid>>6);
    int slice=blockIdx.x, block=blockIdx.y;
    int slabs=pitch/width;
    int start=slabs*slice/splits*width, end=slabs*(slice+1)/splits*width;
    int row=(block*W+wave)*Op::rows;
    const f4* a=w+size_t(min(row,m-Op::rows))*pitch+Op::offset(lane,pitch);
    f4* tmp=buf+2*size+wave*Op::temp;
    typename Op::Acc sum={};
    Stage next;
    Op first;
    next.fetch(x+start,pitch,tid);
    first.load(a+start,pitch);
    next.publish(buf,tid);
    __syncthreads();
    int k=start,page=0;
#pragma clang loop unroll(disable)
    for (;k+width<end;k+=width) {
        next.fetch(x+k+width,pitch,tid);
        consume<true,Op,width>(first,a+k,pitch,buf+page,tmp,lane,sum);
        page^=size;
        next.publish(buf+page,tid);
        __syncthreads();
    }
    consume<false,Op,width>(first,a+k,pitch,buf+page,tmp,lane,sum);
    if (row>=m) return;
#pragma unroll
    for (int t=0;t<T;++t) {
        Output out{ws,bias,y,m,row+t*16,slice,splits,lane,0,false};
        out.commit<B,16,B==8?32:64>(sum.s[t]);
    }
}

struct Launch {
    int groups,splits,lds,cut;
    bool dynamic;
};
template<int B, Kind K,int W>
int launch(Launch p,hipStream_t stream,const f4* a,const f4* x,const bf* bias,
           bf* y,int m,int k) {
    hipLaunchKernelGGL((team<B,K,W>),p.groups,W*64,p.lds,stream,
                       a,x,bias,y,workspace,k/8,m,p.splits,p.cut,p.dynamic);
    return int(hipGetLastError());
}
template<int B,int W,int T,int C>
int streamLaunch(Launch p,hipStream_t stream,const f4* a,const f4* x,const bf* bias,
                 bf* y,int m,int k) {
    hipLaunchKernelGGL((streamTiles<B,W,T,C>),dim3(p.splits,p.groups),W*64,p.lds,stream,
                       a,x,bias,y,workspace,k/8,m,p.splits);
    return int(hipGetLastError());
}

struct Config {
    const char* name;
    int b;
    Kind kind;
    int waves,tiles,slab;
    decltype(&launch<8,M16,8>) run;
};
#define ITEM(B,K,W) {"b" #B #K "w" #W,B,K,W,0,0,launch<B,K,W>}
#define SLAB(B,W,T,C) {"b" #B "Slabw" #W "t" #T "c" #C,B,M16,W,T,C,streamLaunch<B,W,T,C>}
constexpr Config configs[]={
    ITEM(8,M16,8), ITEM(8,Guided,8), ITEM(8,Guided,16),
    ITEM(8,M16,4), ITEM(8,M16,12), ITEM(8,M16,16),
    ITEM(8,Half,4), ITEM(8,Half,8), ITEM(8,Half,12), ITEM(8,Half,16),
    ITEM(8,Quarter,8), ITEM(8,Quarter,16),
    ITEM(8,Deep,8), ITEM(8,Deep,12), ITEM(8,Tail,8), ITEM(8,Tail,12),
    SLAB(8,4,1,512), SLAB(8,8,1,512), SLAB(8,4,1,1024),
    ITEM(32,M16,8), ITEM(32,Half,8), ITEM(32,Deep,8),
    SLAB(32,4,1,256), SLAB(32,4,2,256), SLAB(32,8,1,256), SLAB(32,8,2,256),
    SLAB(32,8,1,512), SLAB(32,8,2,512),
    ITEM(64,M16,8), ITEM(64,Half,8), ITEM(64,Deep,8),
    SLAB(64,4,1,128), SLAB(64,4,2,128), SLAB(64,8,1,128), SLAB(64,8,2,128),
    SLAB(64,8,1,256), SLAB(64,8,2,256)
};
#undef ITEM
#undef SLAB
int ceilDiv(int a,int b) { return (a+b-1)/b; }
bool plan(const Config& c,int k,int m,int b,int groups,int slices,bool dyn,Launch& p) {
    int u=c.slab?c.slab:128;
    if (b!=c.b || k<=0 || k>32768 || k%u || m<16 || m>maxRows ||
        groups<1 || groups>65535 || slices<1 || slices>maxSlices ||
        slices>k/u || (slices>1 &&
        size_t(ceilDiv(m,16)*16)*b*slices*sizeof(float)>sizeof(Workspace::part))) return false;
    int bytes,cut=0;
    if (c.slab) {
        if (dyn || (c.tiles>1 && m%32) || groups!=ceilDiv(m,16*c.tiles*c.waves)) return false;
        bytes=4*b*c.slab+c.waves*4096;
    } else {
        if (slices>groups || groups>1024) return false;
        bytes=ceilDiv(k/u,slices)*u*b*2+c.waves*words(c.kind)*1024;
        if (c.kind==Guided || c.kind==Tail) {
            int small=c.kind==Guided ? 4 : 8;
            int tail=std::min(m/2,small*c.waves*ceilDiv(groups,slices));
            cut=(m-tail)/(small*2);
        }
    }
    if (bytes>blockLimit) return false;
    p={groups,slices,bytes,cut,dyn};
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
    void* p=nullptr;
    e=hipExtMallocWithFlags(&p,sizeof(Workspace),hipDeviceMallocUncached);
    if (e!=hipSuccess) return int(e);
    e=hipMemset(p,0,offsetof(Workspace,part));
    if (e==hipSuccess) e=hipDeviceSynchronize();
    if (e!=hipSuccess) { (void)hipFree(p); return int(e); }
    blockLimit=limit;
    workspace=static_cast<Workspace*>(p);
    return 0;
}

extern "C" int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap) {
    if (!out || cap<=0) return 0;
    *out=0;
    if ((gfx!=942 && gfx!=950) || cus<1 || cus>512 || K<=0 || K>32768) return 0;
    int count=0;
    if (M<16 || M>maxRows) return 0;
    int lds=std::min(blockLimit,gfx==942?65536:163840);
    bool wide=K>=16384;
    for (const auto& c:configs) {
        if (B!=c.b) continue;
        auto offer=[&](int groups,int slices,bool dyn) {
            Launch p;
            if (!plan(c,K,M,B,groups,slices,dyn,p) || p.lds>lds) return;
            char buf[64];
            int n=snprintf(buf,sizeof buf,"%s-g%d-s%d-%c\n",c.name,groups,slices,dyn?'d':'f');
            if (count==24 || n>=cap) return;
            memcpy(out,buf,n+1);
            out+=n; cap-=n; ++count;
        };
        if (c.slab) {
            int blocks=ceilDiv(M,16*c.tiles*c.waves);
            // Test both sides of the first scheduling boundary where
            // rounding down still uses at least 70% of the CUs.
            int s=ceilDiv(cus,blocks);
            int below=cus/blocks;
            bool near=below<s && 10*below*blocks>=7*cus;
            if (B==8) {
                if ((wide || M>=16384) && (c.waves==8 || c.slab==(K%1024 ? 512 : 1024)))
                    offer(blocks,near?below:s,false);
            } else {
                if (!wide && M>=16384) offer(blocks,1,false);
                else {
                    offer(blocks,s,false);
                    if (near && wide) offer(blocks,below,false);
                    int twice=std::max(s+1,2*cus/blocks);
                    offer(blocks,twice,false);
                    if (wide && c.waves==8 && c.tiles==1)
                        offer(blocks,std::max(twice+1,ceilDiv(K,2048)),false);
                }
            }
            continue;
        }
        int w=c.waves, tmp=1024*w*words(c.kind);
        auto need=[&](int g) {
            int available=std::min(lds,(gfx==942?65536:163840)/g)-tmp;
            int fit=available/(256*B);
            return fit>0 ? ceilDiv(K/128,fit) : maxSlices+1;
        };
        if (c.kind==Guided) {
            int g=w==16 ? 1 : 2;
            int s=std::max(need(g),wide?(gfx==942?8:4):1);
            offer(g*cus,s,true);
            offer(g*cus,s,false);
            continue;
        }
        int s=need(1);
        if (c.kind==M16 && w==8) {
            int control=std::max(s,(wide && B==8)?(gfx==942?8:4):1);
            offer(cus,control,true);
            offer(cus,control,false);
            if (control!=s) offer(cus,s,true);
        } else offer(cus,s,true);
        if (B==8 && w==8 && (c.kind==Half || c.kind==Quarter || c.kind==M16))
            offer(2*cus,need(2),true);
        if (B==8 && w==4 && c.kind==M16 && gfx==942)
            offer(2*cus,need(2),true);
        // At identical split count, isolate the extra LDS passes.
        if (B==8 && w==8 && c.kind==Half && gfx==942 && s!=ceilDiv(K,2048))
            offer(cus,ceilDiv(K,2048),true);
    }
    return count;
}

extern "C" int ck_run(void* stream,const char* cfg,const void* A,const void* X,
                      const void* bias,void* Y,int M,int K,int B,void*,size_t) {
    if (!workspace) return -3;
    if (!cfg || !A || !X || !Y) return -1;
    for (const auto& c:configs) {
        size_t n=strlen(c.name);
        if (strncmp(cfg,c.name,n)) continue;
        int groups,slices;
        char mode,end;
        Launch p;
        if (sscanf(cfg+n,"-g%5d-s%3d-%c%c",&groups,&slices,&mode,&end)!=3 ||
            (mode!='f' && mode!='d') || !plan(c,K,M,B,groups,slices,mode=='d',p)) return -2;
        return c.run(p,(hipStream_t)stream,(const f4*)A,(const f4*)X,
                     (const bf*)bias,(bf*)Y,M,K);
    }
    return -2;
}
