// B=8. Compare direct, four 256-byte runs and 1 KiB contiguous loads.
// The wave keeps R sets of four rows over all K slabs.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstring>

namespace {
using bf = __hip_bfloat16;
using f4 = float __attribute__((vector_size(16)));
using b4 = __bf16 __attribute__((vector_size(8)));
union Pack { f4 v; b4 h[2]; int bits[4]; };
#define D __device__ __forceinline__

D f4 dot(Pack x, Pack w, f4 s) {
    s = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(x.h[0],w.h[0],s,0,0,0);
    return __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(x.h[1],w.h[1],s,0,0,0);
}

// Wave-private LDS. Finish writes before peers read, and reads before
// reuse. The wait covers LDS only, leaving VMEM prefetches outstanding.
D void exchange() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
}

template<int P, int R, int U> struct Window {
    Pack data[R][U];

    D void load(const f4* a, int pitch) {
#pragma unroll
        for (int t = 0; t < R; ++t)
#pragma unroll
            for (int i = 0; i < U; ++i) {
                int offset = P == 3 ? i*pitch : i*16;
                data[t][i].v = __builtin_nontemporal_load(a + t*4*pitch + offset);
            }
        __builtin_amdgcn_sched_barrier(0);
    }

    D void apply(const f4* x, int stride, f4* tmp, int lane, f4 (&sum)[R][2]) const {
        int r = lane&3, q = lane>>2;
        Pack z[U][2];
#pragma unroll
        for (int i = 0; i < U; ++i)
#pragma unroll
            for (int b = 0; b < 2; ++b)
                z[i][b].v = x[(4*b+r)*stride + (q ^ (2*r)) + i*16];
#pragma unroll
        for (int t = 0; t < R; ++t) {
            if constexpr (P == 3) {
                static_assert(U == 4);
#pragma unroll
                for (int j = 0; j < 4; ++j) tmp[64*j + (lane ^ (2*j))] = data[t][j].v;
                exchange();
            }
#pragma unroll
            for (int i = 0; i < U; ++i) {
                Pack a;
                if constexpr (P == 3) {
                    a.v = tmp[64*r + (q ^ (2*r)) + i*16];
                } else if constexpr (P == 1) {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        a.bits[j] = __builtin_amdgcn_ds_bpermute(4*(16*r+q),data[t][i].bits[j]);
                } else a = data[t][i];
#pragma unroll
                for (int b = 0; b < 2; ++b) sum[t][b] = dot(z[i][b],a,sum[t][b]);
            }
            if constexpr (P == 3) exchange();
        }
    }
};

// XOR within each 16-pack group keeps the X stride free of padding.
template<int W, int C> struct Slab {
    static constexpr int copies = (C + W*64-1)/(W*64);
    static constexpr int width = C/8;
    f4 reg[copies];
    D void fetch(const f4* x, int k, int pitch, int tid) {
#pragma unroll
        for (int i = 0; i < copies; ++i) {
            int p = tid + i*W*64;
            if (p < C) reg[i] = x[(p/width)*pitch + min(k+p%width,pitch-1)];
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

template<int R,int S>
D void pairs(const f4* a,int pitch,const f4* xs,int width,int n,int part,
             f4* tmp,int lane,f4 (&sum)[R][2]) {
    int r = lane&3, q = lane>>2;
    int d = 64*part;
    if (d >= n) return;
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
#pragma unroll
        for (int t = 0; t < R; ++t) {
            second.load(a+pos+(t*4+2)*pitch,pitch);
            first.write<0>(tmp,lane);
            if (t+1 < R) first.load(a+pos+(t+1)*4*pitch,pitch);
            else if (more) first.load(a+pos+64*S,pitch);
            second.write<2>(tmp,lane);
            exchange();
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int col = (q^(r*2))+16*i;
                Pack w;
                w.v = tmp[64*r+col];
#pragma unroll
                for (int b = 0; b < 2; ++b)
                    sum[t][b] = dot(z[i][b],w,sum[t][b]);
            }
            exchange();
        }
    };
#pragma clang loop unroll(disable)
    for (; d+64*S < n; d += 64*S) consume(d,true);
    consume(d,false);
}

template<int P, int W, int R, int U, int C, int Pipe, int S = 1>
__global__ __launch_bounds__(W*64) void flow(
    const f4* __restrict__ w, const f4* __restrict__ x, const bf* __restrict__ bias,
    bf* __restrict__ y, int m, int pitch) {
    constexpr int width = C/8, step = U*16;
    static_assert(width % step == 0);
    __shared__ f4 xs[C + (P == 3 ? W*256 : 0)];
    int tid = threadIdx.x, lane = tid & 63;
    __builtin_assume(tid < W*64);
    int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    int row = (blockIdx.x*(W/S) + wave/S)*4*R, base = min(row,m-4*R);
    int r = lane&3, quad = lane>>2;
    int dr = P == 3 ? 0 : P == 1 ? lane>>4 : r;
    int dk = P == 3 ? lane : P == 1 ? lane&15 : quad;
    const f4* a = w + size_t(base+dr)*pitch + dk;
    f4* tmp = P == 3 ? xs + C + wave*256 : nullptr;
    Slab<W,C> slab;
    slab.fetch(x,0,pitch,tid);
    f4 sums[R][2] = {};
#pragma clang loop unroll(disable)
    for (int k = 0; k < pitch; k += width) {
        if (k) __syncthreads();
        slab.publish(xs,tid);
        __syncthreads();
        if (k+width < pitch) slab.fetch(x,k+width,pitch,tid);
        if (row >= m) continue;
        int n = min(width,pitch-k);
        if constexpr (P == 3 && U == 2) {
            pairs<R,S>(a+k,pitch,xs,width,n,wave%S,tmp,lane,sums);
        } else if constexpr (Pipe) {
            Window<P,R,U> first, second;
            first.load(a+k,pitch);
            int d = 0;
#pragma clang loop unroll(disable)
            for (; d + 2*step < n; d += 2*step) {
                second.load(a+k+d+step,pitch);
                first.apply(xs+d,width,tmp,lane,sums);
                first.load(a+k+d+2*step,pitch);
                second.apply(xs+d+step,width,tmp,lane,sums);
            }
            if (d+step < n) {
                second.load(a+k+d+step,pitch);
                first.apply(xs+d,width,tmp,lane,sums);
                second.apply(xs+d+step,width,tmp,lane,sums);
            } else first.apply(xs+d,width,tmp,lane,sums);
        } else {
            Window<P,R,U> first;
#pragma clang loop unroll(disable)
            for (int d = 0; d < n; d += step) {
                first.load(a+k+d,pitch);
                first.apply(xs+d,width,tmp,lane,sums);
            }
        }
    }
    // X is the first MFMA operand, so lane r owns weight row r and
    // element j holds request 4*b+j. Only quad zero needs the full sum.
    if (row >= m && S == 1) return;
#pragma unroll
    for (int t = 0; t < R; ++t) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            f4 v = sums[t][b];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float z = v[j];
                z += __builtin_amdgcn_mov_dpp(z, 0x104, 15, 15, 1); // row_shl4
                z += __builtin_amdgcn_mov_dpp(z, 0x108, 15, 15, 1); // row_shl8
                z += __shfl_xor(z,16,64);
                z += __shfl_xor(z,32,64);
                v[j] = z;
            }
            sums[t][b] = v;
        }
    }
    if constexpr (S > 1) {
        static_assert(S <= W && W%S == 0 && W*R*8 <= C);
        __syncthreads();
        if (!quad) {
#pragma unroll
            for (int t = 0; t < R; ++t)
#pragma unroll
                for (int b = 0; b < 2; ++b)
                    xs[((wave*R+t)*2+b)*4+r] = sums[t][b];
        }
        __syncthreads();
        if (wave%S || row >= m) return;
    }
    if (quad != 0) return;
#pragma unroll
    for (int t = 0; t < R; ++t) {
        int out = base + 4*t + r;
        float offset = bias ? __bfloat162float(bias[out]) : 0.f;
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            f4 v = sums[t][b];
#pragma unroll
            for (int p = 1; p < S; ++p)
                v += xs[(((wave+p)*R+t)*2+b)*4+r];
            if (out >= row) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    y[size_t(b*4+j)*m + out] = __float2bfloat16(v[j] + offset);
            }
        }
    }
}

// P is ckDiag mapping, D is the prefetch distance in windows.
#define CONFIGS(F) \
    F(0,8,3,2,1280,1) F(1,8,3,2,1280,1) F(1,8,3,2,1280,0) \
    F(1,8,2,1,1024,1) F(1,8,2,1,1024,0) \
    F(1,8,2,2,1024,1) F(1,8,2,2,1024,0) F(1,8,4,1,1792,1) \
    F(1,4,2,2,512,1) F(1,8,1,4,1024,1) F(1,16,4,1,3584,1) \
    F(3,8,1,4,1024,1) F(3,8,2,4,1536,1) F(3,8,2,4,1536,0)
#define NAME(P,W,R,U,C,L) "p" #P "w" #W "r" #R "u" #U "c" #C "d" #L
#define PAIRS(F) F(8,1,1024,1) F(8,2,2048,1) F(4,2,1024,1) F(8,2,2048,2) F(8,2,2048,4)
#define PNAME(W,R,C,S) "p3w" #W "r" #R "u2c" #C "s" #S
struct Config { const char* name; int p,w,r,u,c,d,s; };
#define ITEM(P,W,R,U,C,L) {NAME(P,W,R,U,C,L),P,W,R,U,C,L,1},
#define PITEM(W,R,C,S) {PNAME(W,R,C,S),3,W,R,2,C,1,S},
constexpr Config configs[] = {CONFIGS(ITEM) PAIRS(PITEM)};
#undef PITEM
#undef ITEM
bool valid(int k, int m, int b, int r, int u) {
    return b == 8 && m >= r*4 && k > 0 && k % (128*u) == 0;
}
} // namespace

extern "C" int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap) {
    if (!out || cap <= 0) return 0;
    *out = 0;
    if (cus <= 0 || (gfx != 942 && gfx != 950)) return 0;
    int count = 0;
    for (auto c : configs) {
        if (!valid(K,M,B,c.r,c.p == 3 ? 4 : c.u)) continue;
        bool narrow = M < 64LL*cus;
        bool full = cus > (gfx == 942 ? 152 : 128);
        if (narrow && c.r > 2) continue;
        if (!narrow && (c.s > 1 || (c.r == 1 && c.p != 3))) continue;
        if (c.p == 3 && c.r == 1 && gfx == 942 && !narrow) continue;
        if (c.p == 3 && c.u == 2 && c.w == 4 && gfx == 942) continue;
        if (c.w == 16 && (full || K != 3584)) continue;
        if (c.u == 1 && c.r == 2 && (full || narrow)) continue;
        if (c.w == 4 && c.p == 1 && !narrow && (full || gfx == 950)) continue;
        if (c.p == 3 && !c.d && full) continue;
        int n = strlen(c.name);
        if (n+2 > cap) break;
        memcpy(out,c.name,n);
        out[n] = '\n';
        out += n+1;
        cap -= n+1;
        *out = 0;
        ++count;
    }
    return count;
}

extern "C" int ck_run(void* stream,const char* cfg,const void* A,const void* X,
                      const void* bias,void* Y,int M,int K,int B,void*,size_t) {
    if (!cfg || !A || !X || !Y) return -1;
#define RUN(P,W,R,U,C,L) \
    if (!strcmp(cfg,NAME(P,W,R,U,C,L))) { \
        if (!valid(K,M,B,R,U)) return -2; \
        hipLaunchKernelGGL((flow<P,W,R,U,C,L>),(M-1)/(W*4*R)+1,W*64,0,(hipStream_t)stream, \
                           (const f4*)A,(const f4*)X,(const bf*)bias,(bf*)Y,M,K/8); \
        return int(hipGetLastError()); \
    }
    CONFIGS(RUN)
#undef RUN
#define PRUN(W,R,C,S) \
    if (!strcmp(cfg,PNAME(W,R,C,S))) { \
        if (!valid(K,M,B,R,4)) return -2; \
        hipLaunchKernelGGL((flow<3,W,R,2,C,1,S>),(M-1)/(W/S*4*R)+1,W*64,0,(hipStream_t)stream, \
                           (const f4*)A,(const f4*)X,(const bf*)bias,(bf*)Y,M,K/8); \
        return int(hipGetLastError()); \
    }
    PAIRS(PRUN)
#undef PRUN
    return -3;
}
