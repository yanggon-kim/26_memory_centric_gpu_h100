// What limits HBM reads per CU (A24)? One contiguous 1 KB load per wave and slot, W waves per group, U slots per window, two windows in flight.
// mode 0 plain | 1 + scalar prefetch into L2, one dword per 128 B line, `dist` windows ahead | 2 same, every 64 B | 3 + atomic-or-0 prefetch (executes in L2)
// mode 4 touch only: one dword per 128 B line, vector loads | 5 touch only, scalar loads per 128 B | 6 touch only, scalar loads per 64 B | 7 touch only, atomics
// mode 8 dependent chase of single lines (idle latency)
#include <hip/hip_runtime.h>
#include <stdint.h>
typedef const __attribute__((address_space(4))) unsigned* sptr;
#define D __device__ __forceinline__
using v4 = unsigned __attribute__((vector_size(16)));
D unsigned touch_s(const char* p, int step) {          // one wave, 1 KB
  unsigned s = 0;
  sptr q = (sptr)p;
  for (int i = 0; i < 1024 / step; i++) s ^= q[i * step / 4];
  return s;
}
template <int M, int U>
__global__ void k_pf(const char* __restrict__ buf, size_t kb, int dist, int cyclic, uint32_t* out) {
  const int W = blockDim.x / 64, lane = threadIdx.x % 64, wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
  const size_t win = (size_t)W * U, G = gridDim.x, steps = kb / win / G;
  const size_t g = blockIdx.x;
  auto base = [&](size_t s) { return (cyclic ? (s * G + g) : (g * steps + s)) * win + wave * U; };
  v4 acc = {0, 0, 0, 0}, a[U], b[U];
  unsigned sc = 0, pend = 0;
  constexpr bool full = M <= 3;
  auto issue = [&](size_t s, v4* v) __attribute__((always_inline)) {
    const char* p = buf + base(s) * 1024;
#pragma unroll
    for (int u = 0; u < U; u++) {
      if constexpr (full) v[u] = __builtin_nontemporal_load((const v4*)(p + u * 1024) + lane);
      else if constexpr (M == 4) v[u][0] = (lane & 7) == wave % 8 ? __builtin_nontemporal_load((const unsigned*)(p + u * 1024 + (lane >> 3) * 128)) : 0;
    }
    __builtin_amdgcn_sched_barrier(0);
  };
  auto pre = [&](size_t s) __attribute__((always_inline)) {
    const char* p = buf + base(s) * 1024;
    if constexpr (M == 1 || M == 2 || M == 5 || M == 6) {
      sc ^= pend; pend = 0;                               // values of the previous window: already back, so this wait is short
#pragma unroll
      for (int u = 0; u < U; u++) pend ^= touch_s(p + u * 1024, M == 1 || M == 5 ? 128 : 64);
    } else if constexpr (M == 3 || M == 7) {
#pragma unroll
      for (int u = 0; u < U; u++)
        if ((lane & 7) == 0) asm volatile("global_atomic_or %0, %1, off" ::"v"(p + u * 1024 + lane * 16), "v"(0u) : "memory");   // the compiler turns fetch_or(0) into a load
    }
    __builtin_amdgcn_sched_barrier(0);
  };
  auto use = [&](v4* v) __attribute__((always_inline)) {
#pragma unroll
    for (int u = 0; u < U; u++) { if constexpr (full) acc ^= v[u]; else acc[0] ^= v[u][0]; }
  };
  if constexpr (M >= 5) {
    for (size_t s = 0; s < steps; s++) pre(s);
  } else {
    if constexpr (M >= 1 && M <= 3) for (int s = 0; s < dist; s++) pre(s);
    issue(0, a);
    for (size_t s = 1; s + 1 < steps; s += 2) {
      if constexpr (M >= 1 && M <= 3) if (s + dist < steps) pre(s + dist);
      issue(s, b);
      use(a);
      if constexpr (M >= 1 && M <= 3) if (s + 1 + dist < steps) pre(s + 1 + dist);
      issue(s + 1, a);
      use(b);
    }
    use(a);
  }
  unsigned r = acc[0] ^ acc[1] ^ acc[2] ^ acc[3] ^ sc ^ pend;
  if (r == 0x12345u) out[lane] = r;
}
__global__ void k_chase(const char* __restrict__ buf, size_t kb, int hops, uint32_t* out) {
  uint64_t x = blockIdx.x * 7919 + 1; unsigned v = 0;
  const uint64_t lines = kb * 8;
  for (int i = 0; i < hops; i++) { x = x * 6364136223846793005ull + 1442695040888963407ull + v; v = *(volatile const unsigned*)(buf + (x >> 20) % lines * 128); }
  if (v) out[0] = v;
}
template <int M> void go(hipStream_t s, int u, int grid, int th, const void* p, size_t kb, int dist, int cyc, void* o) {
  const char* c = (const char*)p; uint32_t* q = (uint32_t*)o;
  if (u == 1) hipLaunchKernelGGL((k_pf<M, 1>), grid, th, 0, s, c, kb, dist, cyc, q);
  if (u == 2) hipLaunchKernelGGL((k_pf<M, 2>), grid, th, 0, s, c, kb, dist, cyc, q);
  if (u == 4) hipLaunchKernelGGL((k_pf<M, 4>), grid, th, 0, s, c, kb, dist, cyc, q);
}
extern "C" int pf_run(void* st, int m, int u, int grid, int waves, const void* p, size_t kb, int dist, int cyc, void* o) {
  hipStream_t s = (hipStream_t)st; int t = waves * 64;
  switch (m) {
    case 0: go<0>(s, u, grid, t, p, kb, dist, cyc, o); break;
    case 1: go<1>(s, u, grid, t, p, kb, dist, cyc, o); break;
    case 2: go<2>(s, u, grid, t, p, kb, dist, cyc, o); break;
    case 3: go<3>(s, u, grid, t, p, kb, dist, cyc, o); break;
    case 4: go<4>(s, u, grid, t, p, kb, dist, cyc, o); break;
    case 5: go<5>(s, u, grid, t, p, kb, dist, cyc, o); break;
    case 6: go<6>(s, u, grid, t, p, kb, dist, cyc, o); break;
    case 7: go<7>(s, u, grid, t, p, kb, dist, cyc, o); break;
    case 8: hipLaunchKernelGGL(k_chase, grid, 1, 0, s, (const char*)p, kb, 20000, (uint32_t*)o); break;
  }
  return (int)hipGetLastError();
}
