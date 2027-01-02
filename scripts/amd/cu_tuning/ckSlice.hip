// Grid-level split K for B=8. Each block reads its X slice once and
// writes disjoint FP32 output planes. A second graph node reduces them.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstring>

namespace {
using bf = __hip_bfloat16;
using f4 = float __attribute__((vector_size(16)));
using b4 = __bf16 __attribute__((vector_size(8)));
union Pack { f4 v; b4 h[2]; };

__device__ __forceinline__ f4 dot(Pack x, Pack w, f4 s) {
#if defined(__gfx950__)
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(x.v,w.v,s,0,0,0);
#else
    s = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(x.h[0],w.h[0],s,0,0,0);
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(x.h[1],w.h[1],s,0,0,0);
#endif
}

// U weight loads per window. At every boundary the next window of
// nontemporal W reads has already been issued. No global X reads here.
template<int U>
struct Window {
    Pack w[U];
    __device__ __forceinline__ void load(const f4* a) {
#pragma unroll
        for (int i = 0; i < U; ++i) w[i].v = __builtin_nontemporal_load(a + 4*i);
        __builtin_amdgcn_sched_barrier(0);
    }
    __device__ __forceinline__ void apply(const f4* x, f4& s) const {
#pragma unroll
        for (int i = 0; i < U; ++i) {
            Pack z;
            z.v = x[4*i];
            s = dot(z,w[i],s);
        }
    }
};

template<int W, int C, int U>
__global__ __launch_bounds__(W*64) void slices(
    const f4* __restrict__ w, const f4* __restrict__ x,
    float* __restrict__ partial, int m, int pitch) {
    constexpr int width = C/8, stride = width+1, step = 4*U;
    static_assert(C % (32*U) == 0);
    __shared__ f4 xs[8*stride];
    const int tid = threadIdx.x, lane = tid & 63;
    const int col = lane & 15, q = lane >> 4;
    const int row = (blockIdx.y*W + (tid>>6))*16 + col;
    const int start = blockIdx.x*width, n = min(width,pitch-start);

    // Fetch all the X packs before the first dependent LDS write.
    // Advance the start bank of each request by one 128-bit pack.
    constexpr int threads = W*64, copies = (8*width + threads-1)/threads;
    f4 pending[copies];
    __builtin_assume(tid < threads);
#pragma unroll
    for (int i = 0; i < copies; ++i) {
        int p = i*threads + tid;
        if (p < 8*width)
            pending[i] = x[(p/width)*pitch + start + min(p%width,n-1)];
    }
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int i = 0; i < copies; ++i) {
        int p = i*threads + tid;
        if (p < 8*width)
            xs[(p/width)*stride + p%width] = pending[i];
    }
    __syncthreads();
    if (row-col >= m) return;
    const f4* a = w + size_t(min(row,m-1))*pitch + start + q;
    const f4* b = xs + (col&7)*stride + q;
    f4 sum = {};
    if (n == width) {
        Window<U> windows[2];
        windows[0].load(a);
#pragma unroll
        for (int i = 0; i < width/step; ++i) {
            if (i+1 < width/step) windows[(i+1)&1].load(a + (i+1)*step);
            windows[i&1].apply(b + i*step,sum);
        }
    } else {
        // Last split only. No speculative W loads beyond its valid columns.
        int i = 0;
        for (; i + step <= n; i += step) {
            Window<U> tail;
            tail.load(a+i);
            tail.apply(b+i,sum);
        }
        for (; i < n; i += 4) {
            Window<1> last;
            last.load(a+i);
            last.apply(b+i,sum);
        }
    }
    if (q < 2 && row < m) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            partial[(blockIdx.x*8 + q*4+j)*m + row] = sum[j];
    }
}

// Each thread sums one output in split order. Bound the unroll by the
// actual split count to keep the small reductions inexpensive.
template<int Limit>
__global__ __launch_bounds__(128) void finish(const float* __restrict__ partial,
    const bf* __restrict__ bias, bf* __restrict__ y, int m, int splits) {
    int r = blockIdx.x*128 + threadIdx.x;
    if (r >= m) return;
    int idx = blockIdx.y*m + r;
    float p[Limit];
#pragma unroll
    for (int i = 0; i < Limit; ++i)
        p[i] = i < splits ? partial[i*(8*m)+idx] : 0.f;
    float s = p[0];
#pragma unroll
    for (int i = 1; i < Limit; ++i) s += p[i];
    if (bias) s += __bfloat162float(bias[r]);
    y[idx] = __float2bfloat16(s);
}

#define SLICE_CONFIGS(X) \
    X(4,1024,4) X(8,1024,8) X(8,1280,4) X(8,1280,8) \
    X(8,1536,4) X(8,1536,8) X(8,1792,4) X(8,1792,8)
#define NAME(W,C,U) "w" #W "c" #C "u" #U
struct Config { const char* name; int waves, chunk; };
#define ITEM(W,C,U) {NAME(W,C,U),W,C},
constexpr Config configs[] = { SLICE_CONFIGS(ITEM) };
#undef ITEM

int split_count(int k, int m, int b, int chunk, size_t bytes) {
    if (b != 8 || k <= 0 || k%32 != 0 || m <= 0) return 0;
    int s = (k-1)/chunk + 1;
    if (s < 2 || s > 32 || m > 65535*64) return 0;
    if (size_t(m) * 8 * s * sizeof(float) > bytes) return 0;
    return s;
}
} // namespace

extern "C" int ck_candidates(int K, int M, int B, int cus, int gfx, char* out, int cap) {
    if (!out || cap <= 0) return 0;
    *out = 0;
    if (cus <= 0 || (gfx != 942 && gfx != 950)) return 0;
    int count = 0;
    for (const auto& c : configs) {
        int splits = split_count(K,M,B,c.chunk,256u<<20);
        if (!splits) continue;
        // Compare two pipeline depths at the same slice length. A smaller
        // slice adds workgroups for grids with few output rows.
        const int preferred = K == 3584 ? 1792 : K == 5120 ? 1280 : 1536;
        if (c.chunk != preferred && c.chunk != 1024) continue;
        if (c.chunk == 1024 && (M > 64LL*cus || (c.waves == 4 && gfx == 942))) continue;
        const int len = strlen(c.name);
        if (len+2 > cap) break;
        memcpy(out,c.name,len);
        out[len] = '\n';
        out += len+1;
        cap -= len+1;
        *out = 0;
        ++count;
    }
    return count;
}

extern "C" int ck_run(void* stream, const char* cfg, const void* A, const void* X,
                      const void* bias, void* Y, int M, int K, int B, void* scratch, size_t bytes) {
    if (!cfg || !A || !X || !Y || !scratch) return -1;
    auto st = (hipStream_t)stream;
    auto part = (float*)scratch;
    int s = 0;
#define RUN(W,C,U) \
    if (!strcmp(cfg, NAME(W,C,U))) { \
        s = split_count(K,M,B,C,bytes); \
        if (!s) return -2; \
        hipLaunchKernelGGL((slices<W,C,U>), dim3(s,(M-1)/(16*W)+1), 64*W, 0, st, \
            (const f4*)A, (const f4*)X, part, M, K/8); \
    }
    SLICE_CONFIGS(RUN)
#undef RUN
    if (!s) return -3;
    if (auto status = hipGetLastError()) return int(status);
#define REDUCE(N) hipLaunchKernelGGL((finish<N>), dim3((M-1)/128+1,8), 128, 0, st, \
                                     part, (const bf*)bias, (bf*)Y, M, s)
    if (s <= 4) { REDUCE(4); }
    else if (s <= 8) { REDUCE(8); }
    else if (s <= 16) { REDUCE(16); }
    else { REDUCE(32); }
#undef REDUCE
    return int(hipGetLastError());
}
