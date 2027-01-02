// Diagnostic only: read all of W[M,K] with no matrix arithmetic, to price the lane-to-address mapping of a projection kernel.
// pat 0: 4 rows per load, neighbouring lanes on different rows (sg, ckStage)   pat 1: 4 rows, 16 neighbouring lanes contiguous in one row
// pat 2: 16 rows per load, neighbouring lanes on different rows (ckWave, ckSlice)   pat 3: 1 row per load, the whole wave contiguous (1 KB)
// PIPE: issue the next window before consuming the current one.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
using i4 = int __attribute__((vector_size(16)));
template <int PAT, int U, int PIPE>
__global__ __launch_bounds__(512) void k_diag(const i4* __restrict__ w, int* __restrict__ out, int m, int pitch) {
  const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
  constexpr int NR = PAT == 2 ? 16 : PAT == 3 ? 1 : 4, step = 64 / NR;
  const int r = PAT == 0 ? lane & 3 : PAT == 1 ? lane >> 4 : PAT == 2 ? lane & 15 : 0;
  const int q = PAT == 0 ? lane >> 2 : PAT == 1 ? lane & 15 : PAT == 2 ? lane >> 4 : lane;
  i4 acc = {};
  for (int row = (blockIdx.x * 8 + wave) * NR; row < m; row += gridDim.x * 8 * NR) {
    const i4* a = w + size_t(min(row + r, m - 1)) * pitch + q;
    i4 v[2][U]; int c = 0;
#pragma unroll
    for (int i = 0; i < U; ++i) v[0][i] = __builtin_nontemporal_load(a + min(i * step, pitch - step));
    if (PIPE) {
      int k = U * step;
      for (; k + 2 * U * step <= pitch; k += 2 * U * step) {
#pragma unroll
        for (int i = 0; i < U; ++i) v[1][i] = __builtin_nontemporal_load(a + k + i * step);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int i = 0; i < U; ++i) acc ^= v[0][i];
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int i = 0; i < U; ++i) v[0][i] = __builtin_nontemporal_load(a + k + (U + i) * step);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int i = 0; i < U; ++i) acc ^= v[1][i];
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (int i = 0; i < U; ++i) acc ^= v[0][i];
      for (; k + step <= pitch; k += step) acc ^= __builtin_nontemporal_load(a + k);
    } else {
#pragma unroll
      for (int i = 0; i < U; ++i) acc ^= v[0][i];
      for (int k = U * step; k + step <= pitch; k += U * step) {
#pragma unroll
        for (int i = 0; i < U; ++i) v[0][i] = __builtin_nontemporal_load(a + min(k + i * step, pitch - step));
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int i = 0; i < U; ++i) acc ^= v[0][i];
        __builtin_amdgcn_sched_barrier(0);
      }
    }
  }
  out[(blockIdx.x * 512 + threadIdx.x) & 0xfffff] = acc[0] ^ acc[1] ^ acc[2] ^ acc[3];
}
#define ALL(X) X(0,2,0) X(0,4,0) X(0,8,0) X(1,2,0) X(1,4,0) X(1,8,0) X(2,4,0) X(2,8,0) X(3,2,0) X(3,4,0) X(0,4,1) X(1,4,1) X(2,4,1) X(3,2,1)
extern "C" int ck_candidates(int K, int M, int B, int cus, int gfx, char* out, int cap) {
  int n = 0; *out = 0;
#define C(P, U, D) for (int g : {1, 2, 4}) n += snprintf(out + strlen(out), cap - strlen(out), "p" #P "u" #U "d" #D " %d\n", g * cus) > 0;
  ALL(C)
  return n;
}
extern "C" int ck_run(void* s, const char* cfg, const void* A, const void*, const void*, void*, int M, int K, int, void* scratch, size_t) {
  char nm[32]; int g;
  if (sscanf(cfg, "%31s %d", nm, &g) != 2) return -1;
#define R(P, U, D) if (!strcmp(nm, "p" #P "u" #U "d" #D)) { hipLaunchKernelGGL((k_diag<P, U, D>), g, 512, 0, (hipStream_t)s, (const i4*)A, (int*)scratch, M, K / 8); return (int)hipGetLastError(); }
  ALL(R)
  return -3;
}
