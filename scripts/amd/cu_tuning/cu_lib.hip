// CU-restricted streams, in-graph physical placement marker, and calibration kernels for the CU-tuning campaign
// (docs/amd/b200_parity_kernel_tuning.md). Built by build.sh into one fat library for gfx942 and gfx950.
#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <stdint.h>
#include <string.h>

// Wave 0 of every workgroup records HW_ID (CU/SH/SE) and XCC_ID, then the workgroup spins so that the resident groups
// spread over every CU the queue may use (same registers as scripts/amd/cubw/svc_bench_v3.hip placement mode).
__global__ void k_marker(uint32_t* rec, long spin) {
  if (threadIdx.x == 0) {
    rec[2 * blockIdx.x] = __builtin_amdgcn_s_getreg((31 << 11) | 4) | 0x80000000u;  // bit 31: written
    rec[2 * blockIdx.x + 1] = __builtin_amdgcn_s_getreg((31 << 11) | 20);
  }
  long t0 = clock64();
  while (clock64() - t0 < spin) {}
}

// Streaming read: block b covers its own contiguous chunk; each thread issues ILP independent 16-byte loads per iteration.
template <int ILP>
__global__ void k_read(const uint4* __restrict__ p, size_t n, uint32_t* out) {
  const size_t T = (size_t)gridDim.x * blockDim.x, id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t per = n / gridDim.x, lo = per * blockIdx.x;
  uint4 s[ILP];
  for (int j = 0; j < ILP; j++) s[j] = make_uint4(0, 0, 0, 0);
  for (size_t i = lo + threadIdx.x; i + (size_t)(ILP - 1) * blockDim.x < lo + per; i += (size_t)ILP * blockDim.x) {
#pragma unroll
    for (int j = 0; j < ILP; j++) {
      uint4 v = p[i + (size_t)j * blockDim.x];
      s[j].x ^= v.x; s[j].y ^= v.y; s[j].z ^= v.z; s[j].w ^= v.w;
    }
  }
  uint32_t r = 0;
  for (int j = 0; j < ILP; j++) r ^= s[j].x ^ s[j].y ^ s[j].z ^ s[j].w;
  out[id % T] = r;
}

__global__ void k_fma(float* out, int iters) {
  float a = threadIdx.x * 1e-3f, b = a + 1, c = a + 2, d = a + 3, e = a + 4, f = a + 5, g = a + 6, h = a + 7;
  const float m = 0.999f, k = 0.001f;
  for (int i = 0; i < iters; i++) {
    a = fmaf(a, m, k); b = fmaf(b, m, k); c = fmaf(c, m, k); d = fmaf(d, m, k);
    e = fmaf(e, m, k); f = fmaf(f, m, k); g = fmaf(g, m, k); h = fmaf(h, m, k);
  }
  float s = a + b + c + d + e + f + g + h;
  if (s == 1234.5678f) out[0] = s;
}

extern "C" {
int cu_stream_mask(const uint32_t* mask, int words, void** st) {
  return (int)hipExtStreamCreateWithCUMask((hipStream_t*)st, words, mask);
}
int cu_stream_getmask(void* st, uint32_t* mask, int words) { return (int)hipExtStreamGetCUMask((hipStream_t)st, words, mask); }
int cu_stream_destroy(void* st) { return (int)hipStreamDestroy((hipStream_t)st); }

// HIP execution context with `want` CUs. info: {device smCount, minSmPartitionSize, smCoscheduledAlignment, granted smCount,
// failing call number}. Returns the hipError_t of the first failing call.
int cu_ctx_stream(int want, void** ctx, void** st, unsigned* info) {
  hipDevResource dev{}, part{}, rem{}, got{};
  unsigned n = 1;
  hipDevResourceDesc_t desc;
  hipError_t r;
  memset(info, 0, 5 * sizeof(unsigned));
  info[4] = 1; if ((r = hipDeviceGetDevResource(0, &dev, hipDevResourceTypeSm)) != hipSuccess) return r;
  info[0] = dev.sm.smCount; info[1] = dev.sm.minSmPartitionSize; info[2] = dev.sm.smCoscheduledAlignment;
  info[4] = 2; if ((r = hipDevSmResourceSplitByCount(&part, &n, &dev, &rem, 0, want)) != hipSuccess) return r;
  info[4] = 3; if ((r = hipDevResourceGenerateDesc(&desc, &part, 1)) != hipSuccess) return r;
  info[4] = 4; if ((r = hipGreenCtxCreate((hipExecutionCtx_t*)ctx, desc, 0, 0)) != hipSuccess) return r;
  info[4] = 5; if ((r = hipExecutionCtxStreamCreate((hipStream_t*)st, *(hipExecutionCtx_t*)ctx, hipStreamNonBlocking, 0)) != hipSuccess) return r;
  info[4] = 6; if ((r = hipStreamGetDevResource(*(hipStream_t*)st, &got, hipDevResourceTypeSm)) != hipSuccess) return r;
  info[3] = got.sm.smCount; info[4] = 0;
  return 0;
}

int cu_marker(void* st, void* rec, int blocks, int threads, long spin) {
  hipLaunchKernelGGL(k_marker, blocks, threads, 0, (hipStream_t)st, (uint32_t*)rec, spin);
  return (int)hipGetLastError();
}
int cu_read(void* st, const void* p, size_t n16, void* out, int blocks, int threads, int ilp) {
  auto s = (hipStream_t)st; auto q = (const uint4*)p; auto o = (uint32_t*)out;
  switch (ilp) {
    case 1: hipLaunchKernelGGL(k_read<1>, blocks, threads, 0, s, q, n16, o); break;
    case 2: hipLaunchKernelGGL(k_read<2>, blocks, threads, 0, s, q, n16, o); break;
    case 4: hipLaunchKernelGGL(k_read<4>, blocks, threads, 0, s, q, n16, o); break;
    case 8: hipLaunchKernelGGL(k_read<8>, blocks, threads, 0, s, q, n16, o); break;
    default: return -1;
  }
  return (int)hipGetLastError();
}
int cu_fma(void* st, void* out, int blocks, int threads, int iters) {
  hipLaunchKernelGGL(k_fma, blocks, threads, 0, (hipStream_t)st, (float*)out, iters);
  return (int)hipGetLastError();
}
}
