// A26: is memory near a die faster? k_lat: dependent loads from one 4 KB page position inside every 2 MB block, timed per page position.
// k_loc: streaming reads where each die reads only the page positions in its own list.
#include <hip/hip_runtime.h>
#include <stdint.h>
using v4 = unsigned __attribute__((vector_size(16)));
__global__ void k_lat(const char* __restrict__ buf, int first, int chunks, int pages, int hops, uint32_t* ticks) {
  uint64_t x = 12345 + first; unsigned v = 0;
  for (int p = 0; p < pages; p++) {
    long long t0 = wall_clock64();
    for (int i = 0; i < hops; i++) {
      x = x * 6364136223846793005ull + 1442695040888963407ull + v;
      const uint64_t c = first + (x >> 33) % chunks, l = (x >> 27) & 31;
      v = *(volatile const unsigned*)(buf + (c << 21) + ((uint64_t)p << 12) + l * 128);
    }
    ticks[p] = (uint32_t)(wall_clock64() - t0) + v;
  }
}
// Each group takes a rank among the groups on its die, then walks that die's pages. 4 waves = one page; W waves = W/4 pages per slot.
template <int U>
__global__ void k_loc(const char* __restrict__ buf, const int* list, int per, int R, int shift, int chunks, int* ctr, uint32_t* out) {
  __shared__ int rank;
  const int xcc = (__builtin_amdgcn_s_getreg((31 << 11) | 20) + shift) & 7;
  if (threadIdx.x == 0) rank = atomicAdd(&ctr[xcc], 1);
  __syncthreads();
  const int r = rank % R, lane = threadIdx.x & 63, wave = threadIdx.x >> 6, PW = blockDim.x >> 8;
  const long total = (long)per * chunks, steps = total / ((long)PW * U) / R;
  const int* L = list + xcc * 512;
  v4 acc = {0, 0, 0, 0}, a[U], b[U];
  auto issue = [&](long s, v4* v) __attribute__((always_inline)) {
#pragma unroll
    for (int u = 0; u < U; u++) {
      const long q = ((s * R + r) * U + u) * PW + (wave >> 2);
      const long pg = L[q % per];
      v[u] = __builtin_nontemporal_load((const v4*)(buf + ((q / per) << 21) + (pg << 12) + ((wave & 3) << 10)) + lane);
    }
    __builtin_amdgcn_sched_barrier(0);
  };
  issue(0, a);
  for (long s = 1; s + 1 < steps; s += 2) {
    issue(s, b);
#pragma unroll
    for (int u = 0; u < U; u++) acc ^= a[u];
    issue(s + 1, a);
#pragma unroll
    for (int u = 0; u < U; u++) acc ^= b[u];
  }
#pragma unroll
  for (int u = 0; u < U; u++) acc ^= a[u];
  unsigned z = acc[0] ^ acc[1] ^ acc[2] ^ acc[3];
  if (z == 0x12345u) out[lane] = z;
}
extern "C" int loc_lat(void* st, const void* b, int first, int chunks, int pages, int hops, void* t) {
  hipLaunchKernelGGL(k_lat, 1, 1, 0, (hipStream_t)st, (const char*)b, first, chunks, pages, hops, (uint32_t*)t);
  return (int)hipGetLastError();
}
extern "C" int loc_read(void* st, int u, int grid, int waves, const void* b, const void* list, int per, int R, int shift, int chunks, void* ctr, void* o) {
  auto s = (hipStream_t)st;
  if (u == 1) hipLaunchKernelGGL(k_loc<1>, grid, waves * 64, 0, s, (const char*)b, (const int*)list, per, R, shift, chunks, (int*)ctr, (uint32_t*)o);
  if (u == 2) hipLaunchKernelGGL(k_loc<2>, grid, waves * 64, 0, s, (const char*)b, (const int*)list, per, R, shift, chunks, (int*)ctr, (uint32_t*)o);
  if (u == 4) hipLaunchKernelGGL(k_loc<4>, grid, waves * 64, 0, s, (const char*)b, (const int*)list, per, R, shift, chunks, (int*)ctr, (uint32_t*)o);
  return (int)hipGetLastError();
}

// Every group reads the same number of contiguous KB and records its die and its duration: shows whether one die finishes late.
__global__ void k_fin(const char* __restrict__ buf, int kb, uint32_t* rec, uint32_t* out) {
  const long long t0 = wall_clock64();
  const int lane = threadIdx.x & 63, wave = threadIdx.x >> 6, W = blockDim.x >> 6, steps = kb / (W * 4);
  const char* p = buf + ((size_t)blockIdx.x * kb << 10);
  v4 acc = {0, 0, 0, 0}, v[2][4];
  auto issue = [&](int s, v4* q) __attribute__((always_inline)) {
#pragma unroll
    for (int u = 0; u < 4; u++) q[u] = __builtin_nontemporal_load((const v4*)(p + (((size_t)s * W + wave) * 4 + u) * 1024) + lane);
    __builtin_amdgcn_sched_barrier(0);
  };
  issue(0, v[0]);
  for (int s = 1; s + 1 < steps; s += 2) {
    issue(s, v[1]);
#pragma unroll
    for (int u = 0; u < 4; u++) acc ^= v[0][u];
    issue(s + 1, v[0]);
#pragma unroll
    for (int u = 0; u < 4; u++) acc ^= v[1][u];
  }
#pragma unroll
  for (int u = 0; u < 4; u++) acc ^= v[0][u];
  unsigned z = acc[0] ^ acc[1] ^ acc[2] ^ acc[3];
  if (z == 0x12345u) out[lane] = z;
  __syncthreads();
  if (threadIdx.x == 0) { rec[2 * blockIdx.x] = (uint32_t)(wall_clock64() - t0); rec[2 * blockIdx.x + 1] = __builtin_amdgcn_s_getreg((31 << 11) | 20) & 15; }
}
extern "C" int loc_fin(void* st, int grid, int waves, const void* b, int kb, void* rec, void* o) {
  hipLaunchKernelGGL(k_fin, grid, waves * 64, 0, (hipStream_t)st, (const char*)b, kb, (uint32_t*)rec, (uint32_t*)o);
  return (int)hipGetLastError();
}
