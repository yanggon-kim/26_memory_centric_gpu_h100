// Custom skinny GEMM y[B,M] = x[B,K] @ W[M,K]^T + bias, BF16, any B that is a multiple of 4 up to 64.
//
// Why: vLLM's wvSplitK stops at B = 5 and hipBLASLt's tiles are sized for large outputs, so at B = 8..64 neither exposes
// "how many independent weight streams are resident per CU" as a knob. Here it is explicit: `grid` workgroups, W waves each,
// every wave streams R = 4 weight rows over the whole K with U independent 1 KB loads in flight, and a workgroup keeps going
// through the rows until they are all done (persistent, cyclic assignment, so the grid can be any CU count).
// Arithmetic: one quad of lanes holds 4 weight rows x 8 consecutive k; x for 4 requests comes from LDS; 4x4x4 BF16 MFMA.
// LDS holds a K chunk of x for all B requests; waves advance through chunks together (barrier per chunk).
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
typedef unsigned short u16;
typedef __attribute__((__vector_size__(4 * sizeof(__bf16)))) __bf16 h4;
typedef __attribute__((__vector_size__(4 * sizeof(float)))) float f4;
union q16 { h4 h[2]; uint32_t i[4]; f4 f; };
#define F __device__ __forceinline__
F f4 mf(h4 a, h4 b, f4 c) { return __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(a, b, c, 0, 0, 0); }

// W waves of 64 lanes, N = B/4 request quads, U unroll (steps of 128 k), KC chunk of k held in LDS.
template <int W, int N, int U, int KC>
__global__ __launch_bounds__(W * 64) void k_sg(const u16* __restrict__ A, const u16* __restrict__ X, const u16* __restrict__ bias,
                                               u16* __restrict__ Y, int M, int K, int wv) {
  __shared__ __align__(16) q16 xs[N * 4 * (KC / 8)];      // [request][k/8]
  const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6, r = lane & 3, quad = lane >> 2;
  const int tiles = M / 4, step = gridDim.x * wv;
  if (wave >= wv) return;
  for (int base = 0; base < tiles; base += step) {
    const int t = base + blockIdx.x * wv + wave;          // row tile of this wave
    const bool on = t < tiles;
    if (base + (int)blockIdx.x * wv >= tiles) break;      // no wave of this workgroup has work left
    f4 acc[N];
#pragma unroll
    for (int n = 0; n < N; n++) acc[n] = f4{0, 0, 0, 0};
    const q16* w = (const q16*)(A + (size_t)(t * 4 + r) * K);
    for (int k0 = 0; k0 < K; k0 += KC) {
      const int kn = min(KC, K - k0);
      if (base == 0 || K > KC) {                          // (re)load this chunk of x
        __syncthreads();
        const int per = kn / 8, tot = N * 4 * per;
        for (int i = threadIdx.x; i < tot; i += wv * 64) xs[(i / per) * (KC / 8) + i % per] = *(const q16*)(X + (size_t)(i / per) * K + k0 + (i % per) * 8);
        __syncthreads();
      }
      if (!on) continue;
      int k = 0;
      for (; k + 128 * U <= kn; k += 128 * U) {
        q16 a[U];
#pragma unroll
        for (int u = 0; u < U; u++) a[u].f = __builtin_nontemporal_load(&w[(k0 + k) / 8 + u * 16 + quad].f);
#pragma unroll
        for (int u = 0; u < U; u++) {
          const int kk = k / 8 + u * 16 + quad;
#pragma unroll
          for (int n = 0; n < N; n++) {
            q16 b = xs[(n * 4 + r) * (KC / 8) + kk];
            acc[n] = mf(a[u].h[0], b.h[0], acc[n]);
            acc[n] = mf(a[u].h[1], b.h[1], acc[n]);
          }
        }
      }
      for (; k < kn; k += 128) {                          // tail: k not a multiple of 128*U, possibly a partial wave
        const int kk = k / 8 + quad;
        const bool in = kk * 8 < kn;
        q16 a;
        a.f = f4{0, 0, 0, 0};
        if (in) a.f = w[k0 / 8 + kk].f;
#pragma unroll
        for (int n = 0; n < N; n++) {
          q16 b;
          b.f = f4{0, 0, 0, 0};
          if (in) b = xs[(n * 4 + r) * (KC / 8) + kk];
          acc[n] = mf(a.h[0], b.h[0], acc[n]);
          acc[n] = mf(a.h[1], b.h[1], acc[n]);
        }
      }
    }
    if (!on) continue;
    // MFMA output: lane r of each quad holds, for its column, the 4 rows of the other operand. Sum the 16 quads.
#pragma unroll
    for (int n = 0; n < N; n++) {
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float s = acc[n][j];
#pragma unroll
        for (int d = 4; d < 64; d <<= 1) s += __shfl_xor(s, d, 64);
        acc[n][j] = s;
      }
      if (quad == 0)
#pragma unroll
        for (int j = 0; j < 4; j++) {
          // builtin(a, b, c)[j] on lane l = sum_k b_l[k] * a_j[k]: request = lane, row = j (verified against FP32 in the screen)
          float v = acc[n][j];
          if (bias) v += __bfloat162float(*(const __hip_bfloat16*)(bias + t * 4 + j));
          *(__hip_bfloat16*)(Y + (size_t)(n * 4 + r) * M + t * 4 + j) = __float2bfloat16(v);
        }
    }
  }
}

extern "C" int sg_run(void* st, const void* A, const void* X, const void* bias, void* Y, int M, int K, int B, int grid, int W, int U, int wv) {
  if (M % 4 || K % 8 || B % 4 || wv > W) return -2;
#define GO(W_, N_, U_, KC_) if (W == W_ && B == 4 * N_ && U == U_) { \
    hipLaunchKernelGGL((k_sg<W_, N_, U_, KC_>), grid, W_ * 64, 0, (hipStream_t)st, (const u16*)A, (const u16*)X, (const u16*)bias, (u16*)Y, M, K, wv); return (int)hipGetLastError(); }
  // LDS: B * KC * 2 bytes. One 16-wave group per CU may take 64 KB; two 8-wave groups 32 KB each; four 4-wave groups 16 KB each.
#define GW(N_, K16, K8, K4) GO(16, N_, 2, K16) GO(16, N_, 4, K16) GO(8, N_, 2, K8) GO(8, N_, 4, K8) GO(4, N_, 2, K4) GO(4, N_, 4, K4)
  GW(1, 4096, 4096, 2048) GW(2, 3072, 1536, 1024) GW(4, 1536, 768, 512) GW(8, 768, 512, 256) GW(16, 256, 256, 128)
  return -3;
}
