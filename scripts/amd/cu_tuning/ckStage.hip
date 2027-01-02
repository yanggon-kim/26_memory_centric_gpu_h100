// B=8, K outermost. Share each X slab across 4*R*W rows. Each wave
// carries R tiles of four rows across slabs without writing partial sums.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstring>

namespace {
using bf = __hip_bfloat16;
using f4 = float __attribute__((vector_size(16)));
using b4 = __bf16 __attribute__((vector_size(8)));
union Pack { f4 v; b4 h[2]; };

__device__ __forceinline__ f4 dot(Pack a, Pack x, f4 s) {
    s = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a.h[0], x.h[0], s, 0, 0, 0);
    return __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a.h[1], x.h[1], s, 0, 0, 0);
}

// C in BF16 elements, pitch and offsets in groups of 8 BF16.
template<int W, int R, int U, int C>
__global__ __launch_bounds__(64*W) void staged_gemm(
    const f4* __restrict__ w, const f4* __restrict__ x, const bf* __restrict__ bias,
    bf* __restrict__ y, int m, int pitch) {
    constexpr int width = C / 8, stride = width + 2;
    constexpr int threads = W*64, copies = (8*width+threads-1)/threads;
    static_assert(C % (128*U) == 0);
    __shared__ f4 slab[8*stride];

    const int tid = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(tid >> 6), lane = tid & 63;
    const int r = lane & 3, quad = lane >> 2;
    const int row = (blockIdx.x * W + wave) * (4*R);
    // Shift a partial final tile back, then suppress its overlapping stores.
    const int base = min(row, m - 4*R);
    const f4* a = w + size_t(base + r)*pitch + quad;

    // Each lane stages contiguous packs of X with two packs of padding
    // per request in LDS so neighboring requests use different banks.
    f4 pending[copies];
#pragma unroll
    for (int i = 0; i < copies; ++i) {
        int p = tid + i*threads;
        if (p < 8*width)
            pending[i] = x[(p / width)*pitch + min(p % width, pitch-1)];
    }
    f4 sums[R][2] = {};
#pragma clang loop unroll(disable)
    for (int k = 0; k < pitch; k += width) {
        const int n = min(width, pitch - k);
        if (k != 0) __syncthreads(); // all readers finished with the old slab
#pragma unroll
        for (int i = 0; i < copies; ++i) {
            int p = tid + i*threads;
            if (p < 8*width)
                slab[(p / width)*stride + p % width] = pending[i];
        }
        __syncthreads();
        if (k + width < pitch) {
#pragma unroll
            for (int i = 0; i < copies; ++i) {
                int p = tid + i*threads;
                if (p < 8*width)
                    pending[i] = x[(p / width)*pitch + min(k + width + p % width, pitch-1)];
            }
        }

        // Keep idle waves in the staging protocol for a short final block.
        if (row >= m) continue;
#pragma clang loop unroll(disable)
        for (int d = 0; d < n; d += 16*U) {
            Pack weights[U][R];
#pragma unroll
            for (int i = 0; i < U; ++i)
#pragma unroll
                for (int t = 0; t < R; ++t)
                    weights[i][t].v = __builtin_nontemporal_load(a + t*4*pitch + k + d + i*16);
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < U; ++i) {
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    Pack z;
                    z.v = slab[(4*b+r)*stride + d + i*16 + quad];
#pragma unroll
                    for (int t = 0; t < R; ++t)
                        sums[t][b] = dot(z, weights[i][t], sums[t][b]);
                }
            }
        }
    }
    // X is the first MFMA operand, so lane r owns weight row r and
    // element j holds request 4*b+j. Only quad zero needs the full sum.
    if (row >= m) return;
#pragma unroll
    for (int t = 0; t < R; ++t) {
        int out = base + 4*t + r;
        float offset = bias ? __bfloat162float(bias[out]) : 0.f;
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
            if (quad == 0 && out >= row) {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    y[size_t(b*4+j)*m + out] = __float2bfloat16(v[j] + offset);
            }
        }
    }
}

#define STAGE_CONFIGS(X) \
    X(8,1,4,1536) X(4,1,4,512) X(8,2,2,1536) \
    X(8,3,2,1280) X(8,4,2,1792) X(16,4,1,3584) \
    X(16,6,1,2560) X(16,7,1,2560)
#define NAME(W,R,U,C) "w" #W "r" #R "u" #U "c" #C
struct Config { const char* name; int waves, rows, unroll, chunk; };
#define ITEM(W,R,U,C) {NAME(W,R,U,C),W,4*R,U,C},
constexpr Config configs[] = { STAGE_CONFIGS(ITEM) };
#undef ITEM

// C and K both end on a whole group of U slices. K need not be a multiple of C
// or fill the last workgroup's slab.
bool applicable(int k, int m, int b, int u, int rows) {
    return b == 8 && m >= rows && k > 0 && k % (128*u) == 0;
}
} // namespace

extern "C" int ck_candidates(int K, int M, int B, int cus, int gfx, char* out, int cap) {
    if (!out || cap <= 0) return 0;
    *out = 0;
    if (cus <= 0 || (gfx != 942 && gfx != 950)) return 0;
    int count = 0;
    for (const auto& c : configs) {
        if (!applicable(K,M,B,c.unroll,c.rows)) continue;
        int blocks = (M-1)/(c.waves*c.rows) + 1;
        // Skip very small grids. For wide projections, favor X reuse.
        if (blocks*4LL < cus*3LL && c.rows > 4) continue;
        if (M > 100LL*cus && c.rows < 12) continue;
        if (c.chunk == 3584 && K != 3584) continue;
        if (c.chunk == 2560 && K != 5120) continue;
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
                      const void* bias, void* Y, int M, int K, int B, void*, size_t) {
    if (!cfg || !A || !X || !Y) return -1;
#define RUN(W,R,U,C) \
    if (!strcmp(cfg, NAME(W,R,U,C))) { \
        if (!applicable(K,M,B,U,4*R)) return -2; \
        hipLaunchKernelGGL((staged_gemm<W,R,U,C>), (M-1)/(W*R*4)+1, 64*W, 0, \
            (hipStream_t)stream, (const f4*)A, (const f4*)X, (const bf*)bias, \
            (bf*)Y, M, K/8); \
        return int(hipGetLastError()); \
    }
    STAGE_CONFIGS(RUN)
#undef RUN
    return -3;
}
