// B=8. A block owns 16*T rows. Split the dot product among S waves,
// keeping X in the normal cache path and W on the nontemporal path.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstring>

namespace {
using bf = __hip_bfloat16;
using f4 = float __attribute__((vector_size(16)));
using b4 = __bf16 __attribute__((vector_size(8)));
union Pack { f4 v; b4 h[2]; };

__device__ __forceinline__ f4 dot(Pack x, Pack w, f4 acc) {
#if defined(__gfx950__)
    return __builtin_amdgcn_mfma_f32_16x16x32_bf16(x.v, w.v, acc, 0, 0, 0);
#else
    // The two calls partition the same 32 k values (4 lanes x 8).
    acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(x.h[0], w.h[0], acc, 0, 0, 0);
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(x.h[1], w.h[1], acc, 0, 0, 0);
#endif
}

template<int T, int U> struct Window {
    Pack w[T][U];

    __device__ __forceinline__ void load(const f4* a, int pitch) {
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int i = 0; i < U; ++i)
                w[t][i].v = __builtin_nontemporal_load(a + t * 16 * pitch + 4 * i);
    }

    // Issue current X before next W so consuming X need not drain those W loads.
    __device__ __forceinline__ void apply(const f4* b, f4 (&sum)[T],
        Window* next = nullptr, const f4* a = nullptr, int pitch = 0) const {
        Pack x[U];
#pragma unroll
        for (int i = 0; i < U; ++i)
            x[i].v = b[4 * i];
        __builtin_amdgcn_sched_barrier(0);
        if (next) {
            next->load(a, pitch);
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int i = 0; i < U; ++i)
#pragma unroll
            for (int t = 0; t < T; ++t)
                sum[t] = dot(x[i], w[t][i], sum[t]);
    }
};

template<int S, int T, int U>
__global__ __launch_bounds__(64*S) void wave_gemm(
    const f4* __restrict__ w, const f4* __restrict__ x, const bf* __restrict__ bias,
    bf* __restrict__ y, int m, int pitch) {
    const int lane = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int col = lane & 15, q = lane >> 4;
    const int row = blockIdx.x * (16*T) + col;
    // Invalid W rows still participate in the MFMA and the reduction.
    // The two-tile specialization is only dispatched for complete row tiles.
    const int base = min(row, m - 1);
    const f4* a = w + size_t(base) * pitch + q;
    const f4* b = x + (col & 7) * pitch + q;
    f4 sum[T] = {};
    constexpr int step = 4*U*S;
    const int end = pitch - 4*U;
    int k = 4*U*wave;
    if (k <= end) {
        Window<T,U> first, second;
        first.load(a + k, pitch);
#pragma clang loop unroll(disable)
        for (; k + 2*step <= end; k += 2*step) {
            first.apply(b + k, sum, &second, a + k + step, pitch);
            second.apply(b + k + step, sum, &first, a + k + 2*step, pitch);
        }
        if (k + step <= end) {
            first.apply(b + k, sum, &second, a + k + step, pitch);
            second.apply(b + k + step, sum);
        } else {
            first.apply(b + k, sum);
        }
    }
    // K is a multiple of 32. Assign any leftover 32-wide slices exactly once.
    for (int i = pitch - pitch % (4*U) + 4*wave; i < pitch; i += 4*S) {
        Window<T,1> tail;
        tail.load(a + i, pitch);
        tail.apply(b + i, sum);
    }

    // Operand X supplies the four adjacent requests per lane, W the row.
    // Requests 8..15 duplicate 0..7 and need no stores.
    if constexpr (S > 1) {
        __shared__ f4 partial[T][S][32];
        if (lane < 32) {
#pragma unroll
            for (int t = 0; t < T; ++t) partial[t][wave][lane] = sum[t];
        }
        __syncthreads();
        if (wave != 0 || lane >= 32) return;
#pragma unroll
        for (int t = 0; t < T; ++t) {
#pragma unroll
            for (int s = 1; s < S; ++s) sum[t] += partial[t][s][lane];
        }
    } else if (lane >= 32) return;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const int r = row + t*16;
        if (r < m) {
            const float offset = bias ? __bfloat162float(bias[r]) : 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                y[size_t(q*4+j)*m + r] = __float2bfloat16(sum[t][j] + offset);
        }
    }
}

struct Config { const char* name; int waves, tiles, unroll; };
#define WAVE_CONFIGS(X) \
    X(1,1,4) X(1,1,8) X(2,1,4) X(2,1,8) X(4,1,4) X(1,2,4) X(4,2,4) \
    X(8,1,4) X(8,1,8) X(16,1,4) X(16,1,5)
#define ITEM(S,T,U) {"s" #S "t" #T "u" #U, S,T,U},
constexpr Config configs[] = { WAVE_CONFIGS(ITEM) };
#undef ITEM

bool applicable(int k, int m, int b, int tiles) {
    return b == 8 && k > 0 && k % 32 == 0 && m > 0 &&
           (tiles == 1 || m % 32 == 0);
}
} // namespace

extern "C" int ck_candidates(int K, int M, int B, int cus, int gfx, char* out, int cap) {
    if (!out || cap <= 0) return 0;
    *out = 0;
    if (cus <= 0 || (gfx != 942 && gfx != 950)) return 0;
    int count = 0;
    for (const auto& c : configs) {
        if (!applicable(K,M,B,c.tiles)) continue;
        // Bracket the number of independent waves needed to cover the mask.
        const int groups = (M-1)/(16*c.tiles) + 1;
        const int waves = groups*c.waves;
        if (c.waves > 1 && waves > 64LL*cus) continue;
        if (c.waves < 16 && waves < 7LL*cus) continue;
        if (c.tiles == 2 && groups < 2LL*cus) continue;
        if (K < 32*c.unroll*c.waves) continue;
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
#define RUN(S,T,U) \
    if (!strcmp(cfg, "s" #S "t" #T "u" #U)) { \
        if (!applicable(K,M,B,T)) return -2; \
        hipLaunchKernelGGL((wave_gemm<S,T,U>), (M-1)/(16*T)+1, 64*S, 0, \
            (hipStream_t)stream, (const f4*)A, (const f4*)X, (const bf*)bias, \
            (bf*)Y, M, K/8); \
        return int(hipGetLastError()); \
    }
    WAVE_CONFIGS(RUN)
#undef RUN
    return -3;
}
