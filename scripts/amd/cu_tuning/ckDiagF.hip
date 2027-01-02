// Round 3. Diagnostic only! Only "all" produces a projection. Each path
// uses the same kernel for one tile/block and for the cyclic grid.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdio>
#include <cstring>

namespace {
using bf = __hip_bfloat16;
using f4 = float __attribute__((vector_size(16)));
using b4 = __bf16 __attribute__((vector_size(8)));
union Pack { f4 v; b4 h[2]; int bits[4]; };
#define D __device__ __forceinline__

enum Mode { All, NoMF, NoW, NoX, NoWX, Raw };
template<Mode M> constexpr bool readX = M != NoX && M != NoWX && M != Raw;
template<Mode M> constexpr bool moveW = M != NoW && M != NoWX && M != Raw;

// Keep both full operands and the accumulator live even when MFMA is
// removed. The empty asm is an opaque identity. One real VALU instruction
// carries a data-dependent checksum through to the store.
D f4 checksum(Pack x,Pack w,f4 s) {
    asm volatile("" : "+v"(s) : "v"(x.v), "v"(w.v));
    s[0] += w.v[0];
    return s;
}
D f4 constantX(int b) {
    // Packed BF16 ones and twos. Distinct inputs prevent folding the
    // two sets of four requests into a single MFMA chain.
    float v = __int_as_float(b ? 0x40004000 : 0x3f803f80);
    return f4{v,v,v,v};
}
template<Mode M> D f4 dot4(Pack x,Pack w,f4 s) {
    if constexpr (M == NoMF || M == Raw) return checksum(x,w,s);
    s = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(x.h[0],w.h[0],s,0,0,0);
    return __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(x.h[1],w.h[1],s,0,0,0);
}
template<Mode M> D f4 dot16(Pack x,Pack w,f4 s) {
    if constexpr (M == NoMF || M == Raw) return checksum(x,w,s);
#if defined(__gfx950__)
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(x.v,w.v,s,0,0,0);
#else
    s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(x.h[0],w.h[0],s,0,0,0);
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(x.h[1],w.h[1],s,0,0,0);
#endif
}
D void exchange() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
}

// ckFlow, R=2, one wave per eight output rows. The raw addresses are
// identical across modes. Only the consumer of each vector changes.
template<Mode M,int U> struct FWindow {
    Pack data[2][U];
    D void load(const f4* a,int pitch) {
#pragma unroll
        for (int t=0;t<2;++t)
#pragma unroll
            for (int i=0;i<U;++i)
                data[t][i].v = __builtin_nontemporal_load(a+(t*4+i)*pitch);
        __builtin_amdgcn_sched_barrier(0);
    }
    D void apply(const f4* x,int stride,f4* tmp,int lane,f4 (&sum)[2][2]) const {
        int r=lane&3, q=lane>>2;
        Pack z[U][2];
#pragma unroll
        for (int i=0;i<U;++i)
#pragma unroll
            for (int b=0;b<2;++b)
                z[i][b].v = readX<M> ? x[(4*b+r)*stride+(q^(2*r))+i*16] : constantX(b);
#pragma unroll
        for (int t=0;t<2;++t) {
            if constexpr (U == 4 && moveW<M>) {
#pragma unroll
                for (int j=0;j<4;++j) tmp[64*j+(lane^(2*j))]=data[t][j].v;
                exchange();
            }
#pragma unroll
            for (int i=0;i<U;++i) {
                Pack a;
                if constexpr (!moveW<M>) a=data[t][i];
                else if constexpr (U == 4) a.v=tmp[64*r+(q^(2*r))+i*16];
                else {
#pragma unroll
                    for (int j=0;j<4;++j)
                        a.bits[j]=__builtin_amdgcn_ds_bpermute(4*(16*r+q),data[t][i].bits[j]);
                }
#pragma unroll
                for (int b=0;b<2;++b) sum[t][b]=dot4<M>(z[i][b],a,sum[t][b]);
            }
            if constexpr (U == 4 && moveW<M>) exchange();
        }
    }
};

template<int W, int C> struct Slab {
    static constexpr int copies = (C + W*64-1)/(W*64);
    static constexpr int width = C/8;
    f4 reg[copies];
    D void fetch(const f4* x, int k, int pitch, int tid) {
#pragma unroll
        for (int i = 0; i < copies; ++i) {
            int p = tid + i*W*64;
            // Whole waves load one request, including the final slab.
            static_assert(width%64 == 0 && C%(W*64) == 0);
            int request=__builtin_amdgcn_readfirstlane(p/width);
            reg[i] = x[request*pitch + min(k+p%width,pitch-1)];
        }
    }
    D void publish(f4* xs, int tid) const {
#pragma unroll
        for (int i = 0; i < copies; ++i) {
            int p = tid + i*W*64;
            if (p < C) xs[p ^ ((p/width & 3)*2)] = reg[i];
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

template<Mode M>
D void pairs(const f4* a,int pitch,const f4* xs,int width,int n,
             f4* tmp,int lane,f4 (&sum)[2][2]) {
    int r=lane&3, q=lane>>2;
    Pair first,second;
    first.load(a,pitch);
    auto consume = [&](int pos,bool more) __attribute__((always_inline)) {
        Pack z[4][2];
#pragma unroll
        for (int i=0;i<4;++i)
#pragma unroll
            for (int b=0;b<2;++b)
                z[i][b].v=readX<M> ? xs[(b*4+r)*width+pos+(q^(r*2))+16*i] : constantX(b);
#pragma unroll
        for (int t=0;t<2;++t) {
            second.load(a+pos+(t*4+2)*pitch,pitch);
            Pair saved=first;
            if constexpr (moveW<M>) first.write<0>(tmp,lane);
            if (t == 0) first.load(a+pos+4*pitch,pitch);
            else if (more) first.load(a+pos+64,pitch);
            if constexpr (moveW<M>) {
                second.write<2>(tmp,lane);
                exchange();
            }
#pragma unroll
            for (int i=0;i<4;++i) {
                Pack v;
                if constexpr (moveW<M>) v.v=tmp[64*r+(q^(2*r))+16*i];
                else v.v=i==0 ? saved.lo : i==1 ? saved.hi : i==2 ? second.lo : second.hi;
#pragma unroll
                for (int b=0;b<2;++b) sum[t][b]=dot4<M>(z[i][b],v,sum[t][b]);
            }
            if constexpr (moveW<M>) exchange();
        }
    };
    int d=0;
#pragma clang loop unroll(disable)
    for (;d+64<n;d+=64) consume(d,true);
    consume(d,false);
}

// Restrict to complete tiles in the two requested shapes. U=1 is
// p1w8r2u1c1024d1, U=2 the paired p3 path, U=4 p3w8r2u4c1536d0.
template<Mode M,int W,int U,int C>
__global__ __launch_bounds__(W*64)
void flow(
    const f4* __restrict__ w,const f4* __restrict__ x,const bf* __restrict__ bias,
    bf* __restrict__ y,int m,int pitch,float* __restrict__ sink) {
    constexpr int width=C/8;
    // Reserve a little additional LDS where dropping X would otherwise
    // admit more workgroups than the register-limited reference.
#if defined(__gfx950__)
    constexpr int padding = W==2 ? 64 : 0;
#else
    constexpr int padding = U==1 ? 256 : 0;
#endif
    __shared__ f4 xs[C+(U==1 ? 0 : W*256)+padding];
    // Anchor the entire static allocation in all modes for equal LDS limits.
    asm volatile("" :: "v"(xs));
    int tid=threadIdx.x, lane=tid&63;
    __builtin_assume(tid<W*64);
    int wave=__builtin_amdgcn_readfirstlane(tid>>6);
    int r=lane&3, quad=lane>>2;
    f4* tmp=U==1 ? nullptr : xs+C+wave*256;
    int off=U==1 ? (lane>>4)*pitch+(lane&15) : lane;
#pragma clang loop unroll(disable)
    for (int tile=blockIdx.x;tile<m/(8*W);tile+=gridDim.x) {
        int row=(tile*W+wave)*8;
        const f4* a=w+size_t(row)*pitch+off;
        Slab<W,C> slab;
        if constexpr (readX<M>) slab.fetch(x,0,pitch,tid);
        f4 sums[2][2]={};
#pragma clang loop unroll(disable)
        for (int k=0;k<pitch;k+=width) {
            if constexpr (readX<M>) {
                if (k || tile!=blockIdx.x) __syncthreads();
                slab.publish(xs,tid);
                __syncthreads();
                if (k+width<pitch) slab.fetch(x,k+width,pitch,tid);
            }
            int n=min(width,pitch-k);
            if constexpr (U==2) {
                pairs<M>(a+k,pitch,xs,width,n,tmp,lane,sums);
            } else if constexpr (U==1) {
                FWindow<M,1> first,second;
                first.load(a+k,pitch);
                int d=0;
#pragma clang loop unroll(disable)
                for (;d+32<n;d+=32) {
                    second.load(a+k+d+16,pitch);
                    first.apply(xs+d,width,tmp,lane,sums);
                    first.load(a+k+d+32,pitch);
                    second.apply(xs+d+16,width,tmp,lane,sums);
                }
                // Both K=5120 and the slab length are multiples of 256.
                second.load(a+k+d+16,pitch);
                first.apply(xs+d,width,tmp,lane,sums);
                second.apply(xs+d+16,width,tmp,lane,sums);
            } else {
                FWindow<M,4> window;
#pragma clang loop unroll(disable)
                for (int d=0;d<n;d+=64) {
                    window.load(a+k+d,pitch);
                    window.apply(xs+d,width,tmp,lane,sums);
                }
            }
        }
        if constexpr (M==Raw) {
            sink[tile*W*64+tid]=sums[0][0][0]+sums[1][0][0];
            continue;
        }
#pragma unroll
        for (int t=0;t<2;++t)
#pragma unroll
            for (int b=0;b<2;++b) {
                f4 v=sums[t][b];
#pragma unroll
                for (int j=0;j<4;++j) {
                    float z=v[j];
                    z+=__builtin_amdgcn_mov_dpp(z,0x104,15,15,1);
                    z+=__builtin_amdgcn_mov_dpp(z,0x108,15,15,1);
                    z+=__shfl_xor(z,16,64);
                    z+=__shfl_xor(z,32,64);
                    v[j]=z;
                }
                int out=row+4*t+r;
                if (!quad) {
                    float offset=bias ? __bfloat162float(bias[out]) : 0.f;
#pragma unroll
                    for (int j=0;j<4;++j)
                        y[(b*4+j)*m+out]=__float2bfloat16(v[j]+offset);
                }
            }
    }
}

// ckFlowK. The wide-K configurations load wave-local X in the same
// windows as W. NoW bypasses only W transpose, retaining the X exchange.
template<Mode M,int L,bool Local> struct KWindow {
    static constexpr int rows=64/L, loads=16/rows;
    f4 a[loads], x[8/rows];
    D void load(const f4* w,const f4* in,int pitch) {
#pragma unroll
        for (int j=0;j<loads;++j)
            a[j]=__builtin_nontemporal_load(w+j*rows*pitch);
        if constexpr (Local && readX<M>) {
#pragma unroll
            for (int j=0;j<8/rows;++j) x[j]=in[j*rows*pitch];
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    D void apply(f4* tmp,const f4* sharedX,int stride,int lane,f4& sum) const {
        int col=lane&15, q=lane>>4, req=col&7;
        int src=lane/L, pack=lane%L;
        Pack z[loads];
        if constexpr (Local && readX<M>) {
#pragma unroll
            for (int j=0;j<8/rows;++j) {
                int r=src+j*rows;
                tmp[r*L+(pack^r)]=x[j];
            }
            exchange();
#pragma unroll
            for (int i=0;i<loads;++i) z[i].v=tmp[req*L+((4*i+q)^req)];
            exchange();
        }
        if constexpr (moveW<M>) {
#pragma unroll
            for (int j=0;j<loads;++j) {
                int r=src+j*rows;
                tmp[r*L+(pack^r)]=a[j];
            }
            exchange();
        }
#pragma unroll
        for (int i=0;i<loads;++i) {
            Pack w,v;
            w.v=moveW<M> ? tmp[col*L+((4*i+q)^col)] : a[i];
            if constexpr (!readX<M>) v.v=constantX(0);
            else if constexpr (Local) v=z[i];
            else v.v=sharedX[req*stride+((4*i+q)^req)];
            sum=dot16<M>(v,w,sum);
        }
        if constexpr (moveW<M>) exchange();
    }
};

template<Mode M,int W,int L,bool Local>
__global__ __launch_bounds__(W*64)
void flowK(
    const f4* __restrict__ w,const f4* __restrict__ x,const bf* __restrict__ bias,
    bf* __restrict__ y,int m,int pitch,float* __restrict__ sink) {
    constexpr int S=Local ? W : 1, width=Local ? 0 : 128, step=L*S;
    constexpr int threads=W*64, copies=8*width/threads;
#if defined(__gfx950__)
    constexpr int padding = !Local ? 64 : L==16 ? 1536 : 0;
#else
    constexpr int padding = 0;
#endif
    __shared__ f4 buf[8*width+W*16*L+padding];
    asm volatile("" :: "v"(buf));
    int tid=threadIdx.x, lane=tid&63;
    __builtin_assume(tid<threads);
    int wave=__builtin_amdgcn_readfirstlane(tid>>6);
    int group=wave/S, part=wave%S, off=(lane/L)*pitch+lane%L;
    f4* tmp=buf+8*width+wave*16*L;
#pragma clang loop unroll(disable)
    for (int tile=blockIdx.x;tile<m/(16*(W/S));tile+=gridDim.x) {
        int row=(tile*(W/S)+group)*16;
        const f4* a=w+size_t(row)*pitch+off;
        f4 sum={};
        f4 pending[Local ? 1 : copies];
        if constexpr (!Local && readX<M>) {
#pragma unroll
            for (int i=0;i<copies;++i) {
                int p=i*threads+tid;
                pending[i]=x[(p/width)*pitch+p%width];
            }
        }
        // The split reduction aliases the wave transpose area.
        if constexpr (Local && M!=Raw)
            if (tile!=blockIdx.x) __syncthreads();
        const int slab=Local ? pitch : width;
#pragma clang loop unroll(disable)
        for (int k=0;k<pitch;k+=slab) {
            if constexpr (!Local && readX<M>) {
                if (k || tile!=blockIdx.x) __syncthreads();
#pragma unroll
                for (int i=0;i<copies;++i) {
                    int p=i*threads+tid;
                    buf[p^(p/width)]=pending[i];
                }
                __syncthreads();
                if (k+width<pitch) {
#pragma unroll
                    for (int i=0;i<copies;++i) {
                        int p=i*threads+tid;
                        pending[i]=x[(p/width)*pitch+k+width+p%width];
                    }
                }
            }
            int d=part*L;
            KWindow<M,L,Local> first,second;
            const f4* in=Local ? x+off+k : x;
            first.load(a+k+d,in+d,pitch);
#pragma clang loop unroll(disable)
            for (;d+2*step<slab;d+=2*step) {
                second.load(a+k+d+step,in+d+step,pitch);
                first.apply(tmp,Local ? nullptr : buf+d,width,lane,sum);
                first.load(a+k+d+2*step,in+d+2*step,pitch);
                second.apply(tmp,Local ? nullptr : buf+d+step,width,lane,sum);
            }
            if (d+step<slab) {
                second.load(a+k+d+step,in+d+step,pitch);
                first.apply(tmp,Local ? nullptr : buf+d,width,lane,sum);
                second.apply(tmp,Local ? nullptr : buf+d+step,width,lane,sum);
            } else first.apply(tmp,Local ? nullptr : buf+d,width,lane,sum);
        }
        if constexpr (M==Raw) {
            sink[tile*threads+tid]=sum[0];
            continue;
        }
        if constexpr (Local) {
            __syncthreads();
            buf[tid]=sum;
            __syncthreads();
            if (part) continue;
#pragma unroll
            for (int p=1;p<S;++p) sum+=buf[64*p+lane];
        }
        if (lane<32) {
            int r=row+(lane&15);
            float offset=bias ? __bfloat162float(bias[r]) : 0.f;
#pragma unroll
            for (int i=0;i<4;++i)
                y[(4*(lane>>4)+i)*m+r]=__float2bfloat16(sum[i]+offset);
        }
    }
}

enum Path { F1, Fpair, Fwide, Fsmall, Kshared, K16, K32 };
constexpr const char* names[]={"F1","Fpair","Fwide","Fsmall","Kshared","K16","K32"};
constexpr const char* modes[]={"all","noMF","noW","noX","noWX","raw"};
constexpr int tileRows[]={64,64,64,16,64,16,16};
constexpr int waves[]={8,8,8,2,4,8,8};
bool shape(int k,int m,int b) {
    return b==8 && ((k==5120 && m==55296) || (k==27648 && m==5120));
}
bool wide(int path) {
    return path==Fwide || path==Fsmall || path==K16 || path==K32;
}

template<Mode M>
int launch(int path,int grid,hipStream_t stream,const f4* a,const f4* x,
           const bf* bias,bf* y,int m,int pitch,float* sink) {
#define RUN(P,...) case P: hipLaunchKernelGGL((__VA_ARGS__),grid,waves[P]*64,0,stream, \
                                    a,x,bias,y,m,pitch,sink); break
    switch (path) {
        RUN(F1,flow<M,8,1,1024>);
        RUN(Fpair,flow<M,8,2,2048>);
        RUN(Fwide,flow<M,8,4,1536>);
        RUN(Fsmall,flow<M,2,4,1536>);
        RUN(Kshared,flowK<M,4,16,false>);
        RUN(K16,flowK<M,8,16,true>);
        RUN(K32,flowK<M,8,32,true>);
        default: return -1;
    }
#undef RUN
    return int(hipGetLastError());
}
} // namespace

extern "C" int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap) {
    if (!out || cap<=0) return 0;
    *out=0;
    bool target=(gfx==942 && (cus==152 || cus==304)) ||
                (gfx==950 && (cus==128 || cus==256));
    if (!shape(K,M,B) || !target) return 0;
    // Keep the half-mask winners fixed when measuring the full mask.
    bool down=K==27648;
    int paths[]={down ? Fwide : gfx==942 ? F1 : Fpair,
                 down ? (gfx==942 ? K32 : K16) : Kshared, Fsmall};
    int count=0;
    for (int i=0;i<(down ? 3 : 2);++i) {
        int p=paths[i];
        int g=down ? 1 : (gfx==950 && cus==128 && p==Kshared ? 4 : 2);
        // Fwide has only 80 tiles. Spend its persistent slots on a
        // 320-tile version with the same per-wave work and slab width.
        for (int cyclic=0;cyclic<=(p!=Fwide);++cyclic) {
            for (int v=All;v<=Raw;++v) {
                if (p==Fsmall && v!=All && v!=NoX && v!=Raw) continue;
                char line[64];
                int n=snprintf(line,sizeof line,"%s-%s-g%d\n",names[p],modes[v],cyclic ? cus*g : 0);
                if (n+1>cap) return count;
                memcpy(out,line,n+1);
                out+=n; cap-=n; ++count;
            }
        }
    }
    return count;
}

extern "C" int ck_run(void* st,const char* cfg,const void* A,const void* X,
                      const void* bias,void* Y,int M,int K,int B,void* scratch,size_t bytes) {
    if (!cfg || !A || !X || !Y || !shape(K,M,B)) return -1;
    int path=-1, mode=-1, grid=0;
    for (int p=F1;p<=K32;++p) {
        size_t len=strlen(names[p]);
        if (!strncmp(cfg,names[p],len) && cfg[len]=='-') {
            path=p; cfg+=len+1; break;
        }
    }
    if (path<0 || wide(path)!=(K==27648)) return -2;
    for (int v=All;v<=Raw;++v) {
        size_t len=strlen(modes[v]);
        if (!strncmp(cfg,modes[v],len) && !strncmp(cfg+len,"-g",2)) {
            mode=v; cfg+=len+2; break;
        }
    }
    if (mode<0 || !*cfg) return -2;
    for (;*cfg;++cfg) {
        if (*cfg<'0' || *cfg>'9' || grid>1000) return -2;
        grid=grid*10+(*cfg-'0');
    }
    int tiles=M/tileRows[path];
    if (!grid) grid=tiles;
    if (grid>tiles) return -2;
    if (mode==Raw && (!scratch || bytes<size_t(tiles)*waves[path]*64*sizeof(float))) return -3;
#define GO(V) case V: return launch<V>(path,grid,(hipStream_t)st,(const f4*)A,(const f4*)X, \
                                      (const bf*)bias,(bf*)Y,M,K/8,(float*)scratch)
    switch (mode) {
        GO(All); GO(NoMF); GO(NoW); GO(NoX); GO(NoWX); GO(Raw);
        default: return -2;
    }
#undef GO
}
