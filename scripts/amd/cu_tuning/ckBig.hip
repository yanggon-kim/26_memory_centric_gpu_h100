// B=32,64 decode. One MFMA row tile per wave or per team of P waves.
// Call ck_setup once on the selected GPU before enumeration and capture.
// Split launches share UC storage and must run serially on that device.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstddef>

namespace {
using bf=__hip_bfloat16;
using f4=float __attribute__((vector_size(16)));
using f16=float __attribute__((vector_size(64)));
using b4=__bf16 __attribute__((vector_size(8)));
union Pack { f4 v; b4 h[2]; };
union Tile { f16 v; f4 quad[4]; };
#define D __device__ __forceinline__

constexpr int maxSplits=16, maxRows=152064;
struct Workspace {
    unsigned arrived[maxRows/16];
    alignas(16) f4 parts[(32u<<20)/sizeof(f4)];
};
Workspace* workspace=nullptr;
int blockLimit=65536;

D void exchange() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
}
D f4 dot(Pack x,Pack w,f4 s) {
#if defined(__gfx950__)
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(x.v,w.v,s,0,0,0);
#else
    s=__builtin_amdgcn_mfma_f32_16x16x16bf16_1k(x.h[0],w.h[0],s,0,0,0);
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(x.h[1],w.h[1],s,0,0,0);
#endif
}
D f16 dot(Pack x,Pack w,f16 s) {
#if defined(__gfx950__)
    return __builtin_amdgcn_mfma_f32_32x32x16_bf16(x.v,w.v,s,0,0,0);
#else
    s=__builtin_amdgcn_mfma_f32_32x32x8bf16_1k(x.h[0],w.h[0],s,0,0,0);
    return __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(x.h[1],w.h[1],s,0,0,0);
#endif
}

// In both MFMA layouts, quartet n of lane l is linear item 64*n+l
// in [request/4][row]. For 32x32 the four quartets per operand
// start at requests 0,8,16,24 (lanes 0:31) or 4,12,20,28 (32:63).
template<int B,int R> struct Acc {
    static constexpr int N=B*R/256;
    f4 v[N];
    D void update(int j,Pack x,Pack w) {
        if constexpr (R==16) v[j]=dot(x,w,v[j]);
        else {
            Tile s;
#pragma unroll
            for (int i=0;i<4;++i) s.quad[i]=v[4*j+i];
            s.v=dot(x,w,s.v);
#pragma unroll
            for (int i=0;i<4;++i) v[4*j+i]=s.quad[i];
        }
    }
    D void apply(const f4* x,int stride,int mask,int col,int pack,Pack w) {
        Pack a;
#pragma unroll
        for (int j=0;j<B/R;++j) {
            a.v=x[(j*R+col)*stride+(pack^(col&mask))];
            update(j,a,w);
        }
    }
};

struct Output {
    int m,row,base;
    const bf* bias;
    bf* y;
    template<int R> D void write(int i,f4 v) const {
        int r=base+i%R;
        if (r<row || r>=m) return;
        float b=bias?__bfloat162float(bias[r]):0.f;
#pragma unroll
        for (int j=0;j<4;++j) y[(4*(i/R)+j)*m+r]=__float2bfloat16(v[j]+b);
    }

    // Only the global split variants use this path. One wave produces
    // a complete partial tile. Drain all writers before signaling.
    template<int B,int R> D void merge(Acc<B,R>& a,int lane,int slice,int splits,
                                      Workspace* ws) const {
        constexpr int size=B*R/4;
        f4* p=ws->parts+row*(B/4)*splits;
#pragma unroll
        for (int j=0;j<size/64;++j) p[slice*size+j*64+lane]=a.v[j];
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __scoped_atomic_thread_fence(__ATOMIC_SEQ_CST,__MEMORY_SCOPE_WRKGRP);
        unsigned old=0;
        if (!lane) old=atomicInc(ws->arrived+row/R,unsigned(splits-1));
        if (__builtin_amdgcn_readfirstlane(old)!=unsigned(splits-1)) return;
        asm volatile("" ::: "memory");
#pragma clang loop unroll(disable)
        for (int i=lane;i<size;i+=128) {
            f4 s[2]={};
#pragma clang loop unroll(disable)
            for (int j=0;j<splits;j+=8) {
                f4 v[8][2];
#pragma unroll
                for (int k=0;k<8;++k)
#pragma unroll
                    for (int h=0;h<2;++h)
                        v[k][h]=j+k<splits?p[(j+k)*size+i+64*h]:f4{};
#pragma unroll
                for (int k=0;k<8;++k)
#pragma unroll
                    for (int h=0;h<2;++h) s[h]+=v[k][h];
            }
            write<R>(i,s[0]);
            write<R>(i+64,s[1]);
        }
    }
};

// R weight rows per tile, L consecutive lanes on a row. K stripes
// are interleaved across P waves. W and X share the same K packing.
// When P==W each wave loads its own X stripe and needs no slab barrier.
template<int B,int R,int L,int W,int P> struct Window {
    static constexpr int lines=64/L, loads=R/lines, copies=B*L*P/(W*64);
    static constexpr bool own=P==W;
    static constexpr bool compact=own && B==64 && R==32 && W*L==64;
    static constexpr int stored=compact ? B/2 : B;
    static constexpr int stageBytes=16*L*((own?1:2)*stored*P+W*R);
    static constexpr int reduceBytes=P==1?0:W*B*R*4;
    static constexpr int bytes=stageBytes>reduceBytes?stageBytes:reduceBytes;
    static_assert(B*L*P%(W*64)==0 && W%P==0 && R%lines==0);
    f4 x[copies], w[loads];
    D static int index(int tid,int i) {
        if constexpr (own) return (tid/64)*B*L+(tid&63)+i*64;
        return tid+i*W*64;
    }
    D void fetch(const f4* a,const f4* in,int pitch,int tid) {
#pragma unroll
        for (int j=0;j<copies;++j) {
            int i=index(tid,j);
            x[j]=in[(i/L%B)*pitch+(i/(L*B))*L+i%L];
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j=0;j<loads;++j) w[j]=__builtin_nontemporal_load(a+j*lines*pitch);
        __builtin_amdgcn_sched_barrier(0);
    }
    D void publish(f4* dest,int tid) const {
#pragma unroll
        for (int j=0;j<stored*L*P/(W*64);++j) {
            int i=compact ? (tid/64)*stored*L+j*64+(tid&63) : index(tid,j);
            dest[i^((i/L)&(L-1))]=x[j];
        }
        if constexpr (own) exchange();
        else __syncthreads();
    }
    D void consume(f4* tmp,const f4* xs,int lane,Acc<B,R>& acc) const {
#pragma unroll
        for (int i=0;i<loads;++i) {
            int r=lane/L+i*lines;
            tmp[r*L+((lane^r)&(L-1))]=w[i];
        }
        exchange();
        int col=lane%R, q=lane/R;
        Pack saved[loads];
#pragma unroll
        for (int i=0;i<loads;++i) {
            int k=q+i*(64/R);
            Pack v;
            v.v=tmp[col*L+(k^(col&(L-1)))];
            if constexpr (compact) {
                saved[i]=v;
                Pack z;
                z.v=xs[col*L+(k^(col&(L-1)))];
                acc.update(0,z,v);
            } else acc.apply(xs,L,L-1,col,k,v);
        }
        exchange();
        // W is live in VGPRs. Reuse its wave-private LDS range for
        // requests 32..63, so both transpose buffers fit in 64 KiB.
        if constexpr (compact) {
#pragma unroll
            for (int i=0;i<loads;++i) {
                int r=lane/L+i*lines;
                tmp[r*L+((lane^r)&(L-1))]=x[loads+i];
            }
            exchange();
#pragma unroll
            for (int i=0;i<loads;++i) {
                Pack z;
                z.v=tmp[col*L+((q+2*i)^(col&(L-1)))];
                acc.update(1,z,saved[i]);
            }
            exchange();
        }
    }
};

// Only write the contributions that another wave needs. Each wave
// keeps its own contribution for the quartets it will output.
template<int B,int R,int P>
D void localSum(Acc<B,R>& a,f4* buf,int wave,int lane,Output out) {
    constexpr int N=Acc<B,R>::N;
    int part=wave%P;
    __syncthreads();
#pragma unroll
    for (int j=0;j<N;++j)
        if (j%P!=part) buf[(wave*N+j)*64+lane]=a.v[j];
    __syncthreads();
    if (out.row>=out.m) return;
#pragma unroll
    for (int j=0;j<N;++j) if (j%P==part) {
        f4 v=a.v[j];
#pragma unroll
        for (int p=0;p<P;++p)
            if (p!=part) v+=buf[((wave-part+p)*N+j)*64+lane];
        out.write<R>(j*64+lane,v);
    }
}

template<int B,int R,int L,int W,int P,bool Split>
__global__ __launch_bounds__(W*64) void big(
    const f4* __restrict__ w,const f4* __restrict__ x,const bf* __restrict__ bias,
    bf* __restrict__ y,int m,int pitch,Workspace* ws) {
    static_assert(!Split || P==1);
    using Win=Window<B,R,L,W,P>;
    constexpr int stripe=Win::stored*L, page=stripe*P, pages=Win::own?1:2, step=L*P;
    extern __shared__ f4 buf[];
    int tid=threadIdx.x,lane=tid&63;
    __builtin_assume(tid<W*64);
    int wave=__builtin_amdgcn_readfirstlane(tid/64), part=wave%P;
    int row=(blockIdx.y*(W/P)+wave/P)*R;
    int base=min(row,m-R);
    int slice=blockIdx.x, splits=gridDim.x, windows=pitch/step;
    int k=Split ? windows*slice/splits*step : 0;
    int end=Split ? windows*(slice+1)/splits*step : pitch;
    const f4* a=w+size_t(base+lane/L)*pitch+lane%L+part*L;
    f4* tmp=buf+pages*page+wave*R*L;
    int offset=0;
    Acc<B,R> acc={};
    Win first,second;
    first.fetch(a+k,x+k,pitch,tid);
    first.publish(buf,tid);
#pragma clang loop unroll(disable)
    for (;k+2*step<end;k+=2*step) {
        second.fetch(a+k+step,x+k+step,pitch,tid);
        first.consume(tmp,buf+offset+part*stripe,lane,acc);
        offset^=pages==2?page:0;
        second.publish(buf+offset,tid);
        first.fetch(a+k+2*step,x+k+2*step,pitch,tid);
        second.consume(tmp,buf+offset+part*stripe,lane,acc);
        offset^=pages==2?page:0;
        first.publish(buf+offset,tid);
    }
    if (k+step<end) {
        second.fetch(a+k+step,x+k+step,pitch,tid);
        first.consume(tmp,buf+offset+part*stripe,lane,acc);
        offset^=pages==2?page:0;
        second.publish(buf+offset,tid);
        second.consume(tmp,buf+offset+part*stripe,lane,acc);
    } else first.consume(tmp,buf+offset+part*stripe,lane,acc);
    Output out{m,row,base,bias,y};
    if constexpr (P>1) localSum<B,R,P>(acc,buf,wave,lane,out);
    else if (row<m) {
        if constexpr (Split) out.merge(acc,lane,slice,splits,ws);
        else {
#pragma unroll
            for (int j=0;j<Acc<B,R>::N;++j) out.write<R>(j*64+lane,acc.v[j]);
        }
    }
}

template<int B,int R,int L,int W,int P>
int run(hipStream_t st,const f4* a,const f4* x,const bf* bias,bf* y,
        int m,int k,int splits,int bytes) {
    dim3 grid(splits,(m-1)/(R*W/P)+1);
    if (splits==1) {
        hipLaunchKernelGGL((big<B,R,L,W,P,false>),grid,W*64,bytes,st,a,x,bias,y,m,k/8,nullptr);
    } else if constexpr (P==1) {
        if (!workspace) return -3;
        hipLaunchKernelGGL((big<B,R,L,W,P,true>),grid,W*64,bytes,st,a,x,bias,y,m,k/8,workspace);
    } else return -2;
    return int(hipGetLastError());
}
struct Config {
    const char* name;
    int b,r,l,w,p,bytes;
    decltype(&run<32,32,8,4,4>) launch;
    int rows() const { return r*w/p; }
    bool valid(int k,int m,int batch,int s) const {
        if (batch!=b || m<r || m>maxRows || k<=0 || k>32768 || k%(8*l*p) ||
            bytes>blockLimit || s<1 || s>maxSplits || s>k/(8*l*p)) return false;
        return s==1 || (p==1 && size_t((m+r-1)/r*r)*b*s*sizeof(float)<=sizeof(Workspace::parts));
    }
};
#define ITEM(B,R,L,W,P) {"b" #B "r" #R "l" #L "w" #W "p" #P,B,R,L,W,P, \
                          Window<B,R,L,W,P>::bytes,run<B,R,L,W,P>}
#define BOTH(B) \
    ITEM(B,32,8,4,4), ITEM(B,32,8,8,8), ITEM(B,32,16,4,4), \
    ITEM(B,16,8,4,2), ITEM(B,16,16,4,2), ITEM(B,16,8,4,4), \
    ITEM(B,32,8,4,2), ITEM(B,32,8,8,4), ITEM(B,32,8,8,2), \
    ITEM(B,32,16,4,2), \
    ITEM(B,32,16,4,1), ITEM(B,32,8,4,1), ITEM(B,16,16,8,1), \
    ITEM(B,32,16,8,1), ITEM(B,16,16,4,1), ITEM(B,32,8,2,1)
constexpr Config configs[]={
    BOTH(32), ITEM(32,16,16,8,4), ITEM(32,16,16,8,2), ITEM(32,32,16,8,4),
    BOTH(64), ITEM(64,32,8,8,1), ITEM(64,16,8,8,2)
};
#undef BOTH
#undef ITEM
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
    e=hipMemset(p,0,offsetof(Workspace,parts));
    if (e==hipSuccess) e=hipDeviceSynchronize();
    if (e!=hipSuccess) { (void)hipFree(p); return int(e); }
    blockLimit=limit;
    workspace=static_cast<Workspace*>(p);
    return 0;
}

extern "C" int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap) {
    if (!out || cap<=0) return 0;
    *out=0;
    if ((gfx!=942 && gfx!=950) || cus<1 || cus>512 || M<16 || M>maxRows) return 0;
    int count=0;
    bool small=M<16384 && K<16384, wide=K>=16384;
    for (auto& c:configs) {
        if (B!=c.b || c.bytes>(gfx==942?65536:163840)) continue;
        if (small && gfx==950 && c.w==2) continue;
        int blocks=(M-1)/c.rows()+1;
        auto offer=[&](int s) {
            if (!c.valid(K,M,B,s)) return;
            char buf[64];
            int n=snprintf(buf,sizeof buf,"%s-s%d\n",c.name,s);
            if (n>=cap || count>=24) return;
            memcpy(out,buf,n+1);
            out+=n; cap-=n; ++count;
        };
        if (c.p>1) {
            if (small || (wide && c.rows()<=32) || (!wide && c.rows()>=64))
                offer(1);
            continue;
        }
        if (!small && !wide) { offer(1); continue; }
        int floor=cus/blocks,ceil=(cus+blocks-1)/blocks;
        if (floor>=1 && floor!=ceil) offer(floor);
        offer(ceil);
        if (wide && c.rows()==128) offer(std::max(ceil+1,2*cus/blocks));
    }
    return count;
}

extern "C" int ck_run(void* stream,const char* cfg,const void* A,const void* X,
                      const void* bias,void* Y,int M,int K,int B,void*,size_t) {
    if (!cfg || !A || !X || !Y) return -1;
    for (auto& c:configs) {
        size_t n=strlen(c.name);
        if (strncmp(cfg,c.name,n)) continue;
        int s;
        char end;
        if (sscanf(cfg+n,"-s%2d%c",&s,&end)!=1 || !c.valid(K,M,B,s)) return -2;
        return c.launch((hipStream_t)stream,(const f4*)A,(const f4*)X,
                        (const bf*)bias,(bf*)Y,M,K,s,c.bytes);
    }
    return -2;
}
