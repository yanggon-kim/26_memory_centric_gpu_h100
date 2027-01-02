// FP32 accumulation, one resident X slice per persistent workgroup.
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
    // Worst case is B64, 152064 rows and 20 splits on gfx942.
    // Only counters are initialized. Plan checks every allocation bound.
    f4 part[maxRows*64/4*20];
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

template<int R,int U> struct Window {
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
                z[i][b].v = x[(4*b+r)*stride + (q ^ (2*r)) + i*16];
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

// P3, two 1-KiB loads per issue group. Publish rows 0,1 while 2,3
// are pending, then launch the next pair before publishing rows 2,3.
struct Pair {
    f4 lo,hi;
    D void load(const f4* a,int pitch) {
        lo = __builtin_nontemporal_load(a);
        hi = __builtin_nontemporal_load(a+pitch);
        __builtin_amdgcn_sched_barrier(0);
    }
    template<int J> D void write(f4* tmp,int lane) const {
        tmp[64*J+(lane^(2*J))] = lo;
        tmp[64*(J+1)+(lane^(2*(J+1)))] = hi;
        __builtin_amdgcn_sched_barrier(0);
    }
};

D void pairs(const f4* a,int pitch,const f4* xs,int width,
             f4* tmp,Output& out,f4 (&sum)[1][2]) {
    int lane=out.lane, r=lane&3, q=lane>>2, d=0;
    Pair first,second;
    first.load(a+d,pitch);
    // Separate the drain to keep a uniform steady-state backedge.
    auto consume = [&](int pos, bool more) __attribute__((always_inline)) {
        Pack z[4][2];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int b = 0; b < 2; ++b)
                z[i][b].v = xs[(b*4+r)*width+pos+(q^(r*2))+16*i];
        second.load(a+pos+2*pitch,pitch);
        first.write<0>(tmp,lane);
        if (more) first.load(a+pos+64,pitch);
        else out.request();
        second.write<2>(tmp,lane);
        exchange();
#pragma unroll
        for (int i=0;i<4;++i) {
            int col=(q^(r*2))+16*i;
            Pack w;
            w.v=tmp[64*r+col];
#pragma unroll
            for (int b=0;b<2;++b) sum[0][b]=dot(z[i][b],w,sum[0][b]);
        }
        exchange();
    };
#pragma clang loop unroll(disable)
    for (; d+64 < width; d += 64) consume(d,true);
    consume(d,false);
}

// Four or eight rows. The late guided tickets use four rows, without
// changing the X layout. Contiguous loads use a two-load issue group.
template<int R,int U,bool Pairs>
D void quad(const f4* w,int pitch,const f4* x,int width,f4* tmp,Output& out) {
    int lane=out.lane;
    const f4* a=w+size_t(min(out.row,out.m-4*R))*pitch;
    f4 sums[R][2]={};
    if constexpr (Pairs) {
        pairs(a+lane,pitch,x,width,tmp,out,sums);
    } else {
        a+=(lane>>4)*pitch+(lane&15);
        constexpr int step=U*16;
        int d=0;
        if (width>=step) {
            Window<R,U> first,second;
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
            Window<R,1> last;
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

// L=16 uses the ckX LDS transpose. L=4 covers 16 rows per load
// and permutes within registers, freeing the entire LDS for X.
template<int B,int L> struct Matrix {
    static constexpr int N=(B+15)/16;
    // A half window keeps the B=64 accumulators and X fragments in VGPRs.
    static constexpr int U=(B==64 && L==4) ? 2 : 4, step=4*U;
    f4 data[U];
    D void load(const f4* a,int pitch) {
#pragma unroll
        for (int j=0;j<U;++j)
            data[j]=__builtin_nontemporal_load(a+(L==4 ? 4*j : 4*j*pitch));
        __builtin_amdgcn_sched_barrier(0);
    }
    D void apply(const f4* x,int width,f4* tmp,int lane,f4 (&s)[N]) const {
        int col=lane&15, q=lane>>4, req=col%B;
        if constexpr (L==16) {
#pragma unroll
            for (int j=0;j<U;++j) {
                int r=q+4*j;
                tmp[16*r+(col^r)]=data[j];
            }
            exchange();
        }
#pragma unroll
        for (int j=0;j<U;++j) {
            Pack w;
            if constexpr (L==16) w.v=tmp[16*col+((4*j+q)^col)];
            else {
                Pack a;
                a.v=data[j];
#pragma unroll
                for (int h=0;h<4;++h)
                    w.bits[h]=__builtin_amdgcn_ds_bpermute(4*(4*col+q),a.bits[h]);
            }
#pragma unroll
            for (int b=0;b<N;++b) {
                Pack z;
                z.v=x[(req+16*b)*width+((4*j+q)^(req&(step-1)))];
                s[b]=dot16(z,w,s[b]);
            }
        }
        if constexpr (L==16) exchange();
    }
    D static void compute(const f4* w,int pitch,const f4* x,int width,f4* tmp,Output& out) {
        int lane=out.lane;
        const f4* a=w+size_t(min(out.row,out.m-16)+lane/L)*pitch+lane%L;
        Matrix first,second;
        f4 s[N]={};
        first.load(a,pitch);
        int k=0;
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

enum Kind { BP, Guided, Pair2, M4, M16, Wide };
template<int B,Kind K,int W>
__global__ __launch_bounds__(W*64) void team(
    const f4* __restrict__ w,const f4* __restrict__ x,const bf* __restrict__ bias,
    bf* __restrict__ y,Workspace* ws,int pitch,int m,int splits,int cut,bool dynamic) {
    extern __shared__ f4 shared[];
    constexpr int unit=K==Pair2 ? 64 : 16; // eight BF16s per pack
    constexpr bool matrix=K==M4 || K==M16;
    constexpr int rows=matrix ? 16 : 4;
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
            int mask=matrix ? b&((B==64 && K==M4) ? 7 : 15) : (b&3)*2;
            if (i<B*width) shared[b*width+(k^mask)]=z[j];
        }
    }
    __syncthreads();
    f4* tmp=(K==Pair2 || K==M16) ? shared+B*width+256*wave : nullptr;
    int tiles=cut+(m-8*cut+rows-1)/rows;
    int tile=rank*W+wave;
    // Hand out the first workers tiles without atomics. Each processed
    // tile requests one successor, even when the result is out of range.
    // Exactly tiles increments per slice => atomicInc wraps to zero.
#pragma clang loop unroll(disable)
    while (tile<tiles) {
        int row=tile<cut ? 8*tile : 8*cut+(tile-cut)*rows;
        Output out{ws,bias,y,m,row,slice,splits,lane,tiles,dynamic};
        if constexpr (matrix)
            Matrix<B,K==M16?16:4>::compute(w+start,pitch,shared,width,tmp,out);
        else if constexpr (K==Pair2)
            quad<1,2,true>(w+start,pitch,shared,width,tmp,out);
        else if constexpr (K==Guided || K==Wide) {
            if (tile<cut) quad<2,K==Wide?4:2,false>(w+start,pitch,shared,width,tmp,out);
            else quad<1,4,false>(w+start,pitch,shared,width,tmp,out);
        } else quad<1,4,false>(w+start,pitch,shared,width,tmp,out);
        tile=workers+(dynamic ? int(__builtin_amdgcn_readfirstlane(out.next)) : tile);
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
struct Config {
    const char* name;
    int b;
    Kind kind;
    int waves;
    decltype(&launch<8,BP,8>) run;
};
#define ITEM(B,K,W) {"b" #B #K "w" #W,B,K,W,launch<B,K,W>}
constexpr Config configs[]={
    ITEM(8,Guided,16), ITEM(8,BP,16), ITEM(8,M4,16), ITEM(8,M16,16),
    ITEM(8,Wide,8), ITEM(8,Guided,8), ITEM(8,BP,8), ITEM(8,M4,8), ITEM(8,M16,8),
    ITEM(8,Pair2,8), ITEM(8,Pair2,16),
    ITEM(32,M4,16), ITEM(32,M4,8), ITEM(32,M16,8),
    ITEM(64,M4,16), ITEM(64,M4,8), ITEM(64,M16,8)
};
#undef ITEM

int ceilDiv(int a,int b) { return (a+b-1)/b; }
int extra(const Config& c) {
    return (c.kind==Pair2 || c.kind==M16) ? c.waves*4096 : 0;
}
int unit(const Config& c) { return c.kind==Pair2 ? 512 : 128; }
bool plan(const Config& c,int k,int m,int b,int groups,int slices,bool dyn,Launch& p) {
    int u=unit(c);
    if (b!=c.b || k<=0 || k>32768 || k%u || m<16 || m>maxRows ||
        groups<1 || groups>1024 || slices<1 || slices>maxSlices ||
        slices>groups || slices>k/u) return false;
    int bytes=ceilDiv(k/u,slices)*u*b*2+extra(c);
    if (bytes>blockLimit || (slices>1 &&
        size_t(ceilDiv(m,16)*16)*b*slices*sizeof(float)>sizeof(Workspace::part))) return false;
    // Same tile boundaries on all slices, even with unequal team counts.
    int tail=std::min(m/2,4*c.waves*ceilDiv(groups,slices));
    int cut=(c.kind==Guided || c.kind==Wide) ? (m-tail)/8 : 0;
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
    for (int g : {1,2}) {
        int budget=std::min(blockLimit,(gfx==942 ? 65536 : 163840)/g);
        for (const auto& c:configs) {
            if (B!=c.b || (g==2 && c.waves!=8) || extra(c)>=budget) continue;
            if (gfx==942 && c.kind==Pair2) continue;
            // Above 128 VGPRs/lane, two eight-wave groups cannot co-reside.
            if (g==2 && (c.kind==Wide || (B==64 && c.kind==M16))) continue;
            int u=unit(c), fit=(budget-extra(c))/(2*B*u);
            if (!fit) continue;
            int s=ceilDiv(K/u,fit);
            if (B==8 && K>=16384) s=std::max(s,gfx==942 ? 8 : 4);
            for (bool dyn : {true,false}) {
                if (!dyn && (c.waves!=16/g || (c.kind!=Guided && c.kind!=M4))) continue;
                Launch p;
                if (!plan(c,K,M,B,cus*g,s,dyn,p)) continue;
                char buf[64];
                int n=snprintf(buf,sizeof buf,"%s-g%d-s%d-%c\n",c.name,p.groups,s,dyn?'d':'f');
                if (count==24 || n>=cap) return count;
                memcpy(out,buf,n+1);
                out+=n; cap-=n; ++count;
            }
        }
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
        if (sscanf(cfg+n,"-g%4d-s%3d-%c%c",&groups,&slices,&mode,&end)!=3 ||
            (mode!='f' && mode!='d') || !plan(c,K,M,B,groups,slices,mode=='d',p)) return -2;
        return c.run(p,(hipStream_t)stream,(const f4*)A,(const f4*)X,
                     (const bf*)bias,(bf*)Y,M,K);
    }
    return -2;
}
