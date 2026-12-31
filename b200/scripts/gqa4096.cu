// Proposed by an external reviewer (Codex, b200/external_review/). Specialised to 7B shapes and exactly 4096 KV tokens.
// gqa4096.cu
//
// Example build:
// nvcc -O3 -std=c++17 -arch=sm_100 -Xptxas=-v \
//      -Xcompiler=-fPIC -shared gqa4096.cu -o libgqa4096.so
//
// C interface:
//   gqa_prepare(warps)
//   gqa_run(stream, q, k, v, page_table, out,
//           batch, page_table_stride,
//           page_stride, token_stride, head_stride,
//           scale, warps)
//
// All cache strides are in BF16 elements.
// page_table_stride is in int32 elements.
//
// Call gqa_prepare outside graph capture for each selected variant.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math_constants.h>  // added: CUDART_INF_F

namespace gqa4096 {

using u16 = unsigned short;
using u32 = unsigned int;
using i64 = long long;

constexpr unsigned FULL = 0xffffffffu;
constexpr int D = 128;
constexpr int HQ = 28;
constexpr int HKV = 4;
constexpr int GROUP = 7;
constexpr int LEN = 4096;
constexpr int PAGE = 64;
constexpr int TILES = LEN / 16;

// One warp holds a K tile and a V tile.
// Each tile is 16 tokens x 128 BF16 elements.
constexpr int TILE_BYTES = 16 * D * 2;
constexpr int WARP_BYTES = 2 * TILE_BYTES;

// Extra padding reduces shared-memory conflicts during final merge.
constexpr int PARTIAL_STRIDE = 132;

__device__ __forceinline__
u32 pack_bf16(float low, float high) {
    u32 a = static_cast<u32>(
        __bfloat16_as_ushort(__float2bfloat16_rn(low)));
    u32 b = static_cast<u32>(
        __bfloat16_as_ushort(__float2bfloat16_rn(high)));
    return a | (b << 16);
}

__device__ __forceinline__
float group_max(float x) {
#pragma unroll
    for (int d = 4; d <= 16; d <<= 1) {
        x = fmaxf(x, __shfl_xor_sync(FULL, x, d));
    }
    return x;
}

__device__ __forceinline__
float group_sum(float x) {
#pragma unroll
    for (int d = 4; d <= 16; d <<= 1) {
        x += __shfl_xor_sync(FULL, x, d);
    }
    return x;
}

__device__ __forceinline__
void mma_16x8x16(
    float4& c,
    const uint4& a,
    u32 b0,
    u32 b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},"
        "{%4,%5,%6,%7},"
        "{%8,%9},"
        "{%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
          "r"(b0), "r"(b1)
    );
}

// Return byte offset of one 16-byte vector in a swizzled tile.
// Logical tile layout is [16][128] BF16.
// Each row contains 16 vectors of 8 BF16 elements.
__device__ __forceinline__
u32 tile_offset(int row, int vec) {
    int swizzle = (row & 7) ^ (row >> 3);
    return static_cast<u32>(
        (row * 16 + (vec ^ swizzle)) * 16);
}

__device__ __forceinline__
void copy16_async(u32 dst, const u16* src) {
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;"
        :
        : "r"(dst), "l"(src)
        : "memory"
    );
}

__device__ __forceinline__
void commit_async() {
    asm volatile(
        "cp.async.commit_group;"
        :
        :
        : "memory"
    );
}

__device__ __forceinline__
void wait_one() {
    asm volatile(
        "cp.async.wait_group 1;"
        :
        :
        : "memory"
    );
}

__device__ __forceinline__
void wait_all() {
    asm volatile(
        "cp.async.wait_group 0;"
        :
        :
        : "memory"
    );
}

// One warp cooperatively copies 4096 bytes.
// The copy is committed separately for K and V.
__device__ __forceinline__
void issue_tile(
    u32 dst,
    const u16* src,
    i64 token_stride,
    int lane
) {
    int vec = lane & 15;
    int parity = lane >> 4;

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int row = 2 * i + parity;
        const u16* p =
            src + static_cast<i64>(row) * token_stride
                + vec * 8;
        copy16_async(dst + tile_offset(row, vec), p);
    }
}

// Load an A fragment of K.
//
// Logical MMA rows 0..7 contain even token numbers.
// Logical MMA rows 8..15 contain odd token numbers.
//
// This makes each pair of vertical MMA outputs correspond
// to adjacent tokens, simplifying the following P fragment.
__device__ __forceinline__
uint4 load_k_fragment(u32 base, int d16, int lane) {
    int row = 2 * (lane & 7) + ((lane >> 3) & 1);
    int vec = 2 * d16 + (lane >> 4);

    u32 addr = base + tile_offset(row, vec);
    uint4 a;

    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
        "{%0,%1,%2,%3}, [%4];"
        : "=r"(a.x), "=r"(a.y),
          "=r"(a.z), "=r"(a.w)
        : "r"(addr)
        : "memory"
    );

    return a;
}

// Load A = V^T, shape [16 output dimensions, 16 tokens].
//
// Each 8x8 tile is transposed during the shared-memory load.
__device__ __forceinline__
uint4 load_vt_fragment(u32 base, int d16, int lane) {
    int row = (lane & 7) + 8 * (lane >> 4);
    int vec = 2 * d16 + ((lane >> 3) & 1);

    u32 addr = base + tile_offset(row, vec);
    uint4 a;

    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
        "{%0,%1,%2,%3}, [%4];"
        : "=r"(a.x), "=r"(a.y),
          "=r"(a.z), "=r"(a.w)
        : "r"(addr)
        : "memory"
    );

    return a;
}

// Convert the score accumulator layout to a B fragment for V^T P.
//
// e holds the two adjacent-token probabilities of an even head.
// o holds the equivalent pair for the neighboring odd head.
__device__ __forceinline__
void probability_fragment(
    float p0,
    float p1,
    float p2,
    float p3,
    int lane,
    u32& b0,
    u32& b1
) {
    u32 e = pack_bf16(p0, p2);
    u32 o = pack_bf16(p1, p3);

    // Destination MMA-B lane owns head lane/4.
    // It needs token pairs 2*(lane%4) and 2*(lane%4)+8.
    int src = 4 * (lane & 3) + (lane >> 3);

    u32 e0 = __shfl_sync(FULL, e, src);
    u32 o0 = __shfl_sync(FULL, o, src);
    u32 e1 = __shfl_sync(FULL, e, src + 16);
    u32 o1 = __shfl_sync(FULL, o, src + 16);

    bool odd = (lane & 4) != 0;
    b0 = odd ? o0 : e0;
    b1 = odd ? o1 : e1;
}

// Tile index addresses 16 consecutive tokens.
// Every 16-token tile lies within one 64-token page.
__device__ __forceinline__
i64 cache_offset(
    const int* pages,
    int tile,
    int kv_head,
    i64 page_stride,
    i64 token_stride,
    i64 head_stride
) {
    int page = pages[tile >> 2];
    int token = (tile & 3) * 16;

    return static_cast<i64>(page) * page_stride
         + static_cast<i64>(token) * token_stride
         + static_cast<i64>(kv_head) * head_stride;
}

template<int WARPS>
__global__ __launch_bounds__(WARPS * 32, 2)
void gqaK(
    const u16* __restrict__ q,
    const u16* __restrict__ k,
    const u16* __restrict__ v,
    const int* __restrict__ page_table,
    u16* __restrict__ out,
    int page_table_stride,
    i64 page_stride,
    i64 token_stride,
    i64 head_stride,
    float scale
) {
    static_assert(WARPS == 4 || WARPS == 8,
                  "Supported CTA sizes are four and eight warps");

    static_assert(TILES % WARPS == 0,
                  "Each warp must own an equal number of tiles");

    constexpr int ITERATIONS = TILES / WARPS;

    extern __shared__ __align__(16) unsigned char smem[];

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    int b = blockIdx.x / HKV;
    int kh = blockIdx.x % HKV;

    const int* pages =
        page_table + static_cast<i64>(b) * page_table_stride;

    u32 warp_smem = static_cast<u32>(
        __cvta_generic_to_shared(smem + warp * WARP_BYTES));

    u32 ks = warp_smem;
    u32 vs = warp_smem + TILE_BYTES;

    // Start both input streams.
    i64 first = cache_offset(
        pages, warp, kh,
        page_stride, token_stride, head_stride);

    issue_tile(ks, k + first, token_stride, lane);
    commit_async();

    issue_tile(vs, v + first, token_stride, lane);
    commit_async();

    // Query is the B operand of K Q^T.
    // The eighth column is zero padding.
    int qh_in_group = lane >> 2;
    int qh = kh * GROUP + qh_in_group;

    const u16* qp = q;
    if (qh_in_group < GROUP) {
        qp = q + (static_cast<i64>(b) * HQ + qh) * D;
    }

    u32 qr[16];

#pragma unroll
    for (int d = 0; d < 8; ++d) {
        int offset = d * 16 + 2 * (lane & 3);

        qr[2 * d] = 0;
        qr[2 * d + 1] = 0;

        if (qh_in_group < GROUP) {
            qr[2 * d] =
                *reinterpret_cast<const u32*>(qp + offset);

            qr[2 * d + 1] =
                *reinterpret_cast<const u32*>(qp + offset + 8);
        }
    }

    float4 acc[8];

#pragma unroll
    for (int d = 0; d < 8; ++d) {
        acc[d] = make_float4(0.f, 0.f, 0.f, 0.f);
    }

    // MMA output columns owned by this lane.
    int h0 = 2 * (lane & 3);
    int h1 = h0 + 1;

    float m0 = -CUDART_INF_F;
    float m1 = -CUDART_INF_F;

    // Each lane owns part of the denominator.
    // The group reduction can be postponed until the end.
    float z0 = 0.f;
    float z1 = 0.f;

#pragma unroll 1
    for (int it = 0; it < ITERATIONS; ++it) {
        bool more = (it + 1 < ITERATIONS);

        i64 next = 0;

        if (more) {
            int tile = (it + 1) * WARPS + warp;
            next = cache_offset(
                pages, tile, kh,
                page_stride, token_stride, head_stride);
        }

        // K is the older outstanding async group.
        wait_one();
        __syncwarp();

        float4 score = make_float4(0.f, 0.f, 0.f, 0.f);

#pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint4 a = load_k_fragment(ks, d, lane);
            mma_16x8x16(
                score, a, qr[2 * d], qr[2 * d + 1]);
        }

        // All lanes have finished consuming this K tile.
        __syncwarp();

        if (more) {
            issue_tile(ks, k + next, token_stride, lane);
            commit_async();
        }

        score.x *= scale;
        score.y *= scale;
        score.z *= scale;
        score.w *= scale;

        float tile_m0 = group_max(fmaxf(score.x, score.z));
        float tile_m1 = group_max(fmaxf(score.y, score.w));

        float new_m0 = fmaxf(m0, tile_m0);
        float new_m1 = fmaxf(m1, tile_m1);

        float a0 = __expf(m0 - new_m0);
        float a1 = __expf(m1 - new_m1);

        float p0 = __expf(score.x - new_m0);
        float p1 = __expf(score.y - new_m1);
        float p2 = __expf(score.z - new_m0);
        float p3 = __expf(score.w - new_m1);

        z0 = z0 * a0 + (p0 + p2);
        z1 = z1 * a1 + (p1 + p3);

        m0 = new_m0;
        m1 = new_m1;

        u32 pb0;
        u32 pb1;

        probability_fragment(
            p0, p1, p2, p3, lane, pb0, pb1);

#pragma unroll
        for (int d = 0; d < 8; ++d) {
            acc[d].x *= a0;
            acc[d].y *= a1;
            acc[d].z *= a0;
            acc[d].w *= a1;
        }

        // V is now the oldest group.
        // On the final iteration there is no upcoming K group.
        if (more) {
            wait_one();
        } else {
            wait_all();
        }

        __syncwarp();

#pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint4 a = load_vt_fragment(vs, d, lane);
            mma_16x8x16(acc[d], a, pb0, pb1);
        }

        __syncwarp();

        if (more) {
            issue_tile(vs, v + next, token_stride, lane);
            commit_async();
        }
    }

    wait_all();

    z0 = group_sum(z0);
    z1 = group_sum(z1);

    // Reuse the KV staging space for warp partial outputs.
    __syncthreads();

    float* partial = reinterpret_cast<float*>(smem);

    float* maxima =
        partial + WARPS * 8 * PARTIAL_STRIDE;

    float* denom =
        maxima + WARPS * 8;

    int r = lane >> 2;

    float* dst0 =
        partial + (warp * 8 + h0) * PARTIAL_STRIDE;

    float* dst1 =
        partial + (warp * 8 + h1) * PARTIAL_STRIDE;

#pragma unroll
    for (int d = 0; d < 8; ++d) {
        int base = 16 * d + r;

        dst0[base]     = acc[d].x;
        dst1[base]     = acc[d].y;
        dst0[base + 8] = acc[d].z;
        dst1[base + 8] = acc[d].w;
    }

    if (r == 0) {
        maxima[warp * 8 + h0] = m0;
        maxima[warp * 8 + h1] = m1;

        denom[warp * 8 + h0] = z0;
        denom[warp * 8 + h1] = z1;
    }

    __syncthreads();

    // Merge the warp-local online softmax states.
    // Each output warp owns a complete query head.
    for (int h = warp; h < GROUP; h += WARPS) {
        float max_all = -CUDART_INF_F;

#pragma unroll
        for (int j = 0; j < WARPS; ++j) {
            max_all = fmaxf(
                max_all, maxima[j * 8 + h]);
        }

        float den_all = 0.f;
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);

#pragma unroll
        for (int j = 0; j < WARPS; ++j) {
            int idx = j * 8 + h;

            float a = __expf(maxima[idx] - max_all);

            den_all += a * denom[idx];

            const float* src =
                partial + idx * PARTIAL_STRIDE + lane * 4;

            float4 t =
                *reinterpret_cast<const float4*>(src);

            sum.x += a * t.x;
            sum.y += a * t.y;
            sum.z += a * t.z;
            sum.w += a * t.w;
        }

        float inv = 1.f / den_all;

        int global_h = kh * GROUP + h;

        u16* op = out
            + (static_cast<i64>(b) * HQ + global_h) * D
            + lane * 4;

        uint2 result = make_uint2(
            pack_bf16(sum.x * inv, sum.y * inv),
            pack_bf16(sum.z * inv, sum.w * inv));

        *reinterpret_cast<uint2*>(op) = result;
    }
}

} // namespace gqa4096

extern "C"
int gqa_prepare(int warps) {
    using namespace gqa4096;

    if (warps == 4) {
        return static_cast<int>(cudaSuccess);
    }

    if (warps == 8) {
        return static_cast<int>(
            cudaFuncSetAttribute(
                gqaK<8>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                8 * WARP_BYTES));
    }

    return -2;
}

extern "C"
int gqa_run(
    void* st,
    const void* q,
    const void* k,
    const void* v,
    const void* page_table,
    void* out,
    int batch,
    int page_table_stride,
    long long page_stride,
    long long token_stride,
    long long head_stride,
    float scale,
    int warps
) {
    using namespace gqa4096;

    if (!q || !k || !v || !page_table || !out) {
        return -2;
    }

    if (batch <= 0 || batch > 0x1fffffff ||
        page_table_stride < 64 ||
        page_stride <= 0 ||
        token_stride <= 0 ||
        head_stride <= 0 ||
        !(scale > 0.f)) {
        return -2;
    }

    if ((page_stride & 7LL) ||
        (token_stride & 7LL) ||
        (head_stride & 7LL)) {
        return -2;
    }

    if ((reinterpret_cast<uintptr_t>(q) & 3u) ||
        (reinterpret_cast<uintptr_t>(k) & 15u) ||
        (reinterpret_cast<uintptr_t>(v) & 15u) ||
        (reinterpret_cast<uintptr_t>(page_table) & 3u) ||
        (reinterpret_cast<uintptr_t>(out) & 7u)) {
        return -2;
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(st);

    dim3 grid(static_cast<unsigned>(batch * HKV));

    if (warps == 4) {
        gqaK<4><<<grid, 128, 4 * WARP_BYTES, stream>>>(
            static_cast<const u16*>(q),
            static_cast<const u16*>(k),
            static_cast<const u16*>(v),
            static_cast<const int*>(page_table),
            static_cast<u16*>(out),
            page_table_stride,
            page_stride,
            token_stride,
            head_stride,
            scale);
    } else if (warps == 8) {
        gqaK<8><<<grid, 256, 8 * WARP_BYTES, stream>>>(
            static_cast<const u16*>(q),
            static_cast<const u16*>(k),
            static_cast<const u16*>(v),
            static_cast<const int*>(page_table),
            static_cast<u16*>(out),
            page_table_stride,
            page_stride,
            token_stride,
            head_stride,
            scale);
    } else {
        return -2;
    }

    return static_cast<int>(cudaGetLastError());
}
