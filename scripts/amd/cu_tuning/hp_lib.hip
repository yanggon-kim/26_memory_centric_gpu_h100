// Background load on a disjoint CU set for the bandwidth-sensitivity test. Runs until *stop != 0 or `limit` 10-ns ticks.
#include <hip/hip_runtime.h>
#include <stdint.h>
// mode 0: stream through the whole buffer. 1: arithmetic only. 2: re-read a private 64 KB span (stays in L2).
// Each iteration touches 16 KB per workgroup, then spins `gap` ticks. done[wg] counts iterations (host-visible).
__global__ void k_help(const uint4* __restrict__ p, size_t n16, int mode, int gap, const volatile int* stop, unsigned long long* done, long long limit, uint32_t* out) {
  // Host memory (stop flag, counters) is touched by one lane per workgroup every 50 us. The first version polled it from every
  // lane each 16 iterations; that alone saturated the host link and slowed the victim 30x with no device memory traffic.
  __shared__ int quit;
  const long long t0 = wall_clock64();
  long long last = t0;
  uint4 s = make_uint4(0, 0, 0, 0);
  float a = threadIdx.x * 1e-3f, b = a + 1, c = a + 2, d = a + 3;
  const size_t step = 1024, tiles = n16 / step;            // 1024 uint4 = 16 KB
  for (size_t it = 0;; it++) {
    if (mode == 1) {
      for (int i = 0; i < 64; i++) { a = fmaf(a, .999f, .001f); b = fmaf(b, .999f, .001f); c = fmaf(c, .999f, .001f); d = fmaf(d, .999f, .001f); }
    } else {
      const size_t t = mode == 0 ? (blockIdx.x + it * gridDim.x) % tiles : (size_t)blockIdx.x * 4 + it % 4;
      const uint4* q = p + t * step + threadIdx.x;
      uint4 v0 = q[0], v1 = q[256], v2 = q[512], v3 = q[768];
      s.x ^= v0.x ^ v1.x ^ v2.x ^ v3.x; s.y ^= v0.y ^ v1.y ^ v2.y ^ v3.y; s.z ^= v0.z ^ v1.z ^ v2.z ^ v3.z; s.w ^= v0.w ^ v1.w ^ v2.w ^ v3.w;
    }
    __syncthreads();
    const long long now = wall_clock64();
    if (threadIdx.x == 0) {
      quit = 0;
      if (now - last > 5000) { last = now; done[blockIdx.x] = it + 1; quit = *stop || now - t0 > limit; }
    }
    if (gap) while (wall_clock64() - now < gap) {}
    __syncthreads();
    const int q = quit;
    __syncthreads();
    if (q) break;
  }
  out[(blockIdx.x * 256 + threadIdx.x) & 1023] = s.x ^ s.y ^ s.z ^ s.w ^ (a + b + c + d == 1.25f);
}
extern "C" int hp_start(void* st, const void* p, size_t n16, int mode, int gap, const int* stop, void* done, long long limit, void* out, int grid) {
  hipLaunchKernelGGL(k_help, grid, 256, 0, (hipStream_t)st, (const uint4*)p, n16, mode, gap, stop, (unsigned long long*)done, limit, (uint32_t*)out);
  return (int)hipGetLastError();
}
extern "C" int hp_host(size_t bytes, void** p) { return (int)hipHostMalloc(p, bytes, hipHostMallocCoherent | hipHostMallocMapped); }
