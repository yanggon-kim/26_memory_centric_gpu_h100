// 16x16 MFMA. S waves split K inside the block, final FP32 reduction
// reuses the transpose space. C=0 gives each wave its own X stream.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstring>

namespace {
using bf = __hip_bfloat16;
using f4 = float __attribute__((vector_size(16)));
using b4 = __bf16 __attribute__((vector_size(8)));
union Pack { f4 v; b4 h[2]; };
#define D __device__ __forceinline__
D f4 dot(Pack x, Pack w, f4 s) {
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

// L consecutive lanes per input row. A window spans 8L K columns.
// 16*L packs in wave-private LDS allow 4x256 B, 2x512 B or 1x1024 B loads.
// Swizzle the low four pack bits with the row on both sides of LDS.
template<int B, int T, int L, bool Local> struct Window {
    static constexpr int N = (B+15)/16;
    static constexpr int rows = 64/L, loads = 16/rows;
    static_assert(!Local || B == 8);
    f4 a[T][loads], x[Local ? 8/rows : 1];

    D void load(const f4* w, const f4* in, int pitch) {
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int j = 0; j < loads; ++j)
                a[t][j] = __builtin_nontemporal_load(w + (t*16+j*rows)*pitch);
        if constexpr (Local) {
#pragma unroll
            for (int j = 0; j < 8/rows; ++j) x[j] = in[j*rows*pitch];
        }
        __builtin_amdgcn_sched_barrier(0);
    }

    D void apply(f4* tmp, const f4* sharedX, int stride, int lane,
                 f4 (&s)[T][N]) const {
        int col = lane & 15, q = lane >> 4;
        int src = lane / L, pack = lane % L;
        int req = col % B;
        Pack z[L/4];
        if constexpr (Local) {
#pragma unroll
            for (int j = 0; j < 8/rows; ++j) {
                int r = src + j*rows;
                tmp[r*L+(pack^r)] = x[j];
            }
            exchange();
#pragma unroll
            for (int i = 0; i < L/4; ++i)
                z[i].v = tmp[req*L+((4*i+q)^req)];
            exchange();
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
#pragma unroll
            for (int j = 0; j < loads; ++j) {
                int r = src + j*rows;
                tmp[r*L+(pack^r)] = a[t][j];
            }
            exchange();
#pragma unroll
            for (int i = 0; i < L/4; ++i) {
                Pack w;
                w.v = tmp[col*L+((4*i+q)^col)];
#pragma unroll
                for (int n = 0; n < N; ++n) {
                    Pack v;
                    if constexpr (Local) v = z[i];
                    else v.v = sharedX[(req+16*n)*stride + ((4*i+q)^req)];
                    s[t][n] = dot(v,w,s[t][n]);
                }
            }
            exchange();
        }
    }
};

template<int B,int W,int S,int T,int L,int C>
__global__ __launch_bounds__(W*64) void flowK(
    const f4* __restrict__ w, const f4* __restrict__ x, const bf* __restrict__ bias,
    bf* __restrict__ y, int m, int pitch) {
    constexpr bool local = C == 0;
    constexpr int N = (B+15)/16, width = C/8, step = L*S, threads = W*64;
    constexpr int copies = (B*width+threads-1)/threads;
    constexpr int live = B*width + W*16*L, reduce = W*T*N*64;
    static_assert(W%S == 0 && width%step == 0 && (!local || W==S));
    __shared__ f4 buf[live > reduce ? live : reduce];
    int tid = threadIdx.x, lane = tid&63;
    __builtin_assume(tid < threads);
    int wave = __builtin_amdgcn_readfirstlane(tid>>6);
    int group = wave/S, part = wave%S;
    int row = (blockIdx.x*(W/S)+group)*16*T;
    // A partial group rereads its left neighbor and masks overlapping stores.
    int base = min(row,m-16*T);
    int off = (lane/L)*pitch + lane%L;
    const f4* a = w + size_t(base)*pitch + off;
    f4* tmp = buf + B*width + wave*16*L;
    f4 sum[T][N] = {};
    f4 pending[local ? 1 : copies];
    if constexpr (!local) {
#pragma unroll
        for (int i = 0; i < copies; ++i) {
            int p = i*threads+tid;
            if (p < B*width) pending[i] = x[(p/width)*pitch + min(p%width,pitch-1)];
        }
    }
    const int slab = local ? pitch : width;
#pragma clang loop unroll(disable)
    for (int k = 0; k < pitch; k += slab) {
        if constexpr (!local) {
            if (k) __syncthreads();
#pragma unroll
            for (int i = 0; i < copies; ++i) {
                int p = i*threads+tid;
                if (p < B*width) buf[p ^ ((p/width)&15)] = pending[i];
            }
            __syncthreads();
            if (k+width < pitch) {
#pragma unroll
                for (int i = 0; i < copies; ++i) {
                    int p = i*threads+tid;
                    if (p < B*width)
                        pending[i] = x[(p/width)*pitch + min(k+width+p%width,pitch-1)];
                }
            }
        }
        int n = min(slab,pitch-k);
        int d = part*L;
        if (row >= m || d >= n) continue;
        Window<B,T,L,local> first,second;
        // Local X uses the same coalesced mapping as W. Shared X uses a
        // different pitch in LDS and is reused by all row groups.
        const f4* in = local ? x+off+k : x;
        first.load(a+k+d,in+d,pitch);
#pragma clang loop unroll(disable)
        for (; d+2*step < n; d += 2*step) {
            second.load(a+k+d+step,in+d+step,pitch);
            first.apply(tmp,local ? nullptr : buf+d,width,lane,sum);
            first.load(a+k+d+2*step,in+d+2*step,pitch);
            second.apply(tmp,local ? nullptr : buf+d+step,width,lane,sum);
        }
        if (d+step < n) {
            second.load(a+k+d+step,in+d+step,pitch);
            first.apply(tmp,local ? nullptr : buf+d,width,lane,sum);
            second.apply(tmp,local ? nullptr : buf+d+step,width,lane,sum);
        } else first.apply(tmp,local ? nullptr : buf+d,width,lane,sum);
    }
    const int q = lane>>4, col = lane&15;
    if constexpr (S > 1) {
        __syncthreads();
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int j = 0; j < N; ++j)
                buf[((wave*T+t)*N+j)*64+lane] = sum[t][j];
        __syncthreads();
        if (part) return;
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int j = 0; j < N; ++j)
#pragma unroll
                for (int p = 1; p < S; ++p)
                    sum[t][j] += buf[(((wave+p)*T+t)*N+j)*64+lane];
    }
    if (row >= m || 4*q >= B) return;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        int r = base+t*16+col;
        if (r < row) continue;
        float offset = bias ? __bfloat162float(bias[r]) : 0.f;
#pragma unroll
        for (int j = 0; j < N; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                y[size_t(16*j+4*q+i)*m+r] = __float2bfloat16(sum[t][j][i]+offset);
    }
}

#define CONFIGS(F) \
    F(8,8,8,1,32,0) F(8,4,4,1,64,0) F(8,4,4,1,16,0) F(8,8,8,1,16,0) F(8,8,8,2,16,0) \
    F(8,8,1,1,16,2048) F(8,8,1,2,16,2048) F(8,4,1,1,16,1024) \
    F(8,8,4,1,16,2048) F(8,8,8,1,16,2048) \
    F(16,8,1,1,16,1024) F(16,8,1,2,16,1024) F(16,8,4,1,16,1024) \
    F(32,8,1,1,16,512) F(32,8,1,2,16,512) F(32,8,4,1,16,512) \
    F(64,8,1,1,16,256) F(64,8,1,2,16,256) F(64,8,2,1,16,256)
#define NAME(B,W,S,T,L,C) "b" #B "w" #W "s" #S "t" #T "l" #L "c" #C
struct Config { const char* name; int b,w,s,t,l,c; };
#define ITEM(B,W,S,T,L,C) {NAME(B,W,S,T,L,C),B,W,S,T,L,C},
constexpr Config configs[] = {CONFIGS(ITEM)};
#undef ITEM
bool valid(int k,int m,int b,int batch,int t,int l) {
    return b == batch && k > 0 && k%(8*l) == 0 && m >= 16*t;
}
} // namespace

extern "C" int ck_candidates(int K,int M,int B,int cus,int gfx,char* out,int cap) {
    if (!out || cap <= 0) return 0;
    *out = 0;
    if (cus <= 0 || (gfx != 942 && gfx != 950)) return 0;
    int count = 0;
    for (auto c : configs) {
        if (!valid(K,M,B,c.b,c.t,c.l)) continue;
        bool narrow = M < 64LL*cus;
        if (B == 8 && narrow && c.s == 1) continue;
        if (!narrow && c.s != 1) continue;
        if (c.t == 2 && M < 14LL*cus) continue;
        // On the full mask, favor more independent splits per row.
        if (c.s == 4 && c.c == 0 && c.l == 16 && cus > (gfx == 950 ? 128 : 152)) continue;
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
#define RUN(N,W,S,T,L,C) \
    if (!strcmp(cfg,NAME(N,W,S,T,L,C))) { \
        if (!valid(K,M,B,N,T,L)) return -2; \
        hipLaunchKernelGGL((flowK<N,W,S,T,L,C>),(M-1)/(W/S*16*T)+1,W*64,0, \
            (hipStream_t)stream,(const f4*)A,(const f4*)X,(const bf*)bias,(bf*)Y,M,K/8); \
        return int(hipGetLastError()); \
    }
    CONFIGS(RUN)
#undef RUN
    return -3;
}
