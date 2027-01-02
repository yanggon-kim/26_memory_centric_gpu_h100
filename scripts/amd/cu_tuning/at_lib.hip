// Single-launch grouped-query attention for one decode token per request: BF16, head dim 128, vLLM ROCm page layout
//   K [block][kv_head][16 chunks][16 tokens][8]    V [block][kv_head][128 dims][16 tokens]    (16-token blocks)
//
// Streaming online softmax, after the idea of b200/scripts/gqa_lib.cu, redesigned for AMD waves and MFMA:
//   - a wave processes one 16-token page tile at a time (4 KB K + 4 KB V) with U tiles of loads in flight;
//   - Q*K and P*V both use the 16x16x16 BF16 MFMA. The scores come out exactly in the operand layout P*V needs, so the
//     inner loop uses no LDS and no shuffles besides the max/sum over 4 rows;
//   - (B, kv_head) groups are divided over `split` workgroups of W waves. Waves merge in LDS, workgroups merge in the last
//     one to finish. vLLM's stock path launches a separate reduction kernel and holds 256-token partitions in registers.
// Any KV length per request, GROUP 5 (14B/32B), 6 (1.5B), 7 (7B).
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
typedef unsigned short u16;
typedef __attribute__((__vector_size__(4 * sizeof(__bf16)))) __bf16 h4;
typedef __attribute__((__vector_size__(4 * sizeof(float)))) float f4;
struct k16 { h4 h[2]; };
#define F __device__ __forceinline__
F f4 mf(h4 a, h4 b, f4 c) { return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, 0, 0, 0); }
F void __atomic_thread_fence_wg() { __scoped_atomic_thread_fence(__ATOMIC_SEQ_CST, __MEMORY_SCOPE_WRKGRP); }
constexpr float NINF = -3.0e38f;
constexpr int REC = 132;   // 128 sums, max, denominator, pad to 16 bytes
typedef float2 f2;

template <int W, int U, int G>
__global__ __launch_bounds__(W * 64) void k_gqa(const u16* __restrict__ q, const u16* __restrict__ K, const u16* __restrict__ V, const int* __restrict__ pt,
                                                const int* __restrict__ lens, u16* __restrict__ out, int hkv, int pts, long bs, long hs, float scale,
                                                int split, float* __restrict__ gp, int* __restrict__ cnt) {
  __shared__ __align__(16) float part[W * G * 128];
  __shared__ float mx[W * G], den[W * G];
  __shared__ int last;
  __shared__ float smx[64 * G], sdn[64 * G];            // split <= 64
  const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6, c = lane & 15, r = lane >> 4;
  const int grp = blockIdx.x / split, pi = blockIdx.x % split, b = grp / hkv, kh = grp % hkv;
  const int VW = split * W, vw = pi * W + wave, len = lens[b], T = (len + 15) >> 4;
  const int* pages = pt + (long)b * pts;
  const u16 *kb = K + (long)kh * hs, *vb = V + (long)kh * hs;
  k16 qr[4];
  const u16* qp = q + ((long)b * hkv * G + kh * G + c) * 128;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    qr[j].h[0] = qr[j].h[1] = h4{0, 0, 0, 0};
    if (c < G) qr[j] = *(const k16*)(qp + (r + 4 * j) * 8);
  }
  f4 acc[8];
#pragma unroll
  for (int m = 0; m < 8; m++) acc[m] = f4{0, 0, 0, 0};
  float M = NINF, Z = 0.f;
  for (int t0 = vw; t0 < T; t0 += VW * U) {
    k16 kk[U][4];
    h4 vv[U][8];
#pragma unroll
    for (int u = 0; u < U; u++) {                       // issue the loads of U tiles (past the end: reload the last valid page)
      const int t = min(t0 + u * VW, T - 1);
      const long o = (long)pages[t] * bs;
#pragma unroll
      for (int j = 0; j < 4; j++) kk[u][j] = *(const k16*)(kb + o + ((r + 4 * j) * 16 + c) * 8);
#pragma unroll
      for (int m = 0; m < 8; m++) vv[u][m] = *(const h4*)(vb + o + (m * 16 + c) * 16 + r * 4);
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int t = t0 + u * VW;
      if (t >= T) break;
      f4 s{0, 0, 0, 0};
#pragma unroll
      for (int j = 0; j < 4; j++) { s = mf(kk[u][j].h[0], qr[j].h[0], s); s = mf(kk[u][j].h[1], qr[j].h[1], s); }
      const int left = len - t * 16 - r * 4;            // valid tokens from this lane's first one on
      float m1 = M;
#pragma unroll
      for (int i = 0; i < 4; i++) { s[i] = i < left ? s[i] * scale : NINF; m1 = fmaxf(m1, s[i]); }
      m1 = fmaxf(m1, __shfl_xor(m1, 16, 64));
      m1 = fmaxf(m1, __shfl_xor(m1, 32, 64));
      const float a = __expf(M - m1);
      h4 p;
      float z = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) { float e = __expf(s[i] - m1); z += e; s[i] = e; }
      p = __builtin_convertvector(s, h4);
      Z = Z * a + z;
      M = m1;
#pragma unroll
      for (int m = 0; m < 8; m++) { acc[m] *= a; acc[m] = mf(vv[u][m], p, acc[m]); }
    }
  }
  Z += __shfl_xor(Z, 16, 64);
  Z += __shfl_xor(Z, 32, 64);
  if (c < G) {
    float* d = part + (wave * G + c) * 128;
#pragma unroll
    for (int m = 0; m < 8; m++) *(f4*)(d + m * 16 + r * 4) = acc[m];
    if (r == 0) { mx[wave * G + c] = M; den[wave * G + c] = Z; }
  }
  __syncthreads();
  // merge the waves of this workgroup; with split == 1 this is the result
  u16* o0 = out + (long)grp * G * 128;
  float* rec = gp + (long)blockIdx.x * G * REC;
  for (int i = threadIdx.x; i < G * 32; i += W * 64) {
    const int h = i >> 5, d = (i & 31) * 4;
    float mm = NINF, zz = 0.f;
    f4 s{0, 0, 0, 0};
    for (int w = 0; w < W; w++) mm = fmaxf(mm, mx[w * G + h]);
    for (int w = 0; w < W; w++) {
      const float a = __expf(mx[w * G + h] - mm);
      zz += a * den[w * G + h];
      s += a * *(const f4*)(part + (w * G + h) * 128 + d);
    }
    if (split == 1) *(h4*)(o0 + h * 128 + d) = __builtin_convertvector(s * (1.f / zz), h4);
    else {
      *(f4*)(rec + h * REC + d) = s;
      if (d == 0) { rec[h * REC + 128] = mm; rec[h * REC + 129] = zz; }
    }
  }
  if (split == 1) return;
  // gp and cnt are uncached device memory, so a completed store is visible to every die and no L2 write-back or invalidate is
  // needed. Only completion is ordered: every wave waits for its own stores, then the barrier, then one atomic. The explicit
  // wait is required: a workgroup-scope fence compiles to no vmcnt wait, so the atomic could pass the stores and the last
  // workgroup could merge stale partials (seen as changing tokens under memory load, design A19). (Agent fences cost ~0.07 us
  // per workgroup, serialized, and cancelled the gain from more splits.)
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __syncthreads();
  if (threadIdx.x == 0) {
    __atomic_thread_fence_wg();
    const int o = atomicAdd(cnt + grp, 1);
    last = o == split - 1;
    if (last) cnt[grp] = 0;
  }
  __syncthreads();
  if (!last) return;
  // Merge the workgroups. Partial results sit in other dies' caches or HBM (~1-2 us per dependent load), so every load is
  // issued before any is used: maxima and denominators go to LDS in parallel, sums are fetched MB at a time.
  const float* all = gp + (long)grp * split * G * REC;
  const int nrec = split * G;
  for (int i = threadIdx.x; i < nrec; i += W * 64) {
    const f2 v = *(const f2*)(all + (long)i * REC + 128);
    smx[i] = v.x;
    sdn[i] = v.y;
  }
  __syncthreads();
  constexpr int MB = 16;
  for (int i = threadIdx.x; i < G * 32; i += W * 64) {
    const int h = i >> 5, d = (i & 31) * 4;
    float mm = NINF, zz = 0.f;
    f4 s{0, 0, 0, 0};
    for (int j = 0; j < split; j++) mm = fmaxf(mm, smx[j * G + h]);
    for (int j0 = 0; j0 < split; j0 += MB) {
      f4 v[MB];
#pragma unroll
      for (int j = 0; j < MB; j++) v[j] = *(const f4*)(all + (min(j0 + j, split - 1) * G + h) * REC + d);
#pragma unroll
      for (int j = 0; j < MB; j++)
        if (j0 + j < split) {
          const float a = __expf(smx[(j0 + j) * G + h] - mm);
          zz += a * sdn[(j0 + j) * G + h];
          s += a * v[j];
        }
    }
    *(h4*)(o0 + h * 128 + d) = __builtin_convertvector(s * (1.f / zz), h4);
  }
}

// gp: B*hkv*split*G*132 floats. cnt: B*hkv ints, zero before first use.
extern "C" int gqa_run(void* st, const void* q, const void* K, const void* V, const void* pt, const void* lens, void* out, int B, int hkv, int g, int pts,
                       long bs, long hs, float scale, int w, int u, int split, void* gp, void* cnt) {
#define GO(W_, U_, G_) if (w == W_ && u == U_ && g == G_) { \
    hipLaunchKernelGGL((k_gqa<W_, U_, G_>), B * hkv * split, W_ * 64, 0, (hipStream_t)st, (const u16*)q, (const u16*)K, (const u16*)V, (const int*)pt, \
                       (const int*)lens, (u16*)out, hkv, pts, bs, hs, scale, split, (float*)gp, (int*)cnt); return (int)hipGetLastError(); }
#define GU(W_, U_) GO(W_, U_, 5) GO(W_, U_, 6) GO(W_, U_, 7)
#define GW(W_) GU(W_, 1) GU(W_, 2) GU(W_, 3)
  GW(4) GW(8) GW(16)
  return -3;
}
extern "C" int gqa_alloc(size_t bytes, void** p) { return (int)hipExtMallocWithFlags(p, bytes, hipDeviceMallocUncached); }
extern "C" int gqa_zero(void* p, size_t n) { hipError_t e = hipMemset(p, 0, n); return e ? (int)e : (int)hipDeviceSynchronize(); }
