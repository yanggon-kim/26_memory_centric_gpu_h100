// hipBLASLt solution selection for y[B,out] = x[B,in] @ W[out,in]^T + bias (BF16), for the CU-tuning campaign.
// Column-major view: A = W as in x out (lda = in), op(A) = T; B = x as in x B (ldb = in); C = y as out x B (ldc = out).
// Candidates come from the library's own heuristic, asked for several CU-count targets
// (HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET) and StreamK tile-scheduling modes, and deduplicated by solution index, target
// and mode, because the target also sizes persistent grids.
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <stdio.h>
#include <string>
#include <vector>

struct Cand {
  hipblasLtMatmulDesc_t d;
  hipblasLtMatrixLayout_t A, B, C;
  hipblasLtMatmulAlgo_t algo;
  size_t ws;
  std::string name, kernel;
};
static hipblasLtHandle_t H;
static std::vector<Cand> C_;
static char err_[512];
#define OK(x) do { hipblasStatus_t r_ = (x); if (r_ != HIPBLAS_STATUS_SUCCESS) { snprintf(err_, 512, "%s -> %d", #x, (int)r_); return -1; } } while (0)

extern "C" {
const char* lt_error() { return err_; }
int lt_total() { return (int)C_.size(); }
const char* lt_name(int i) { return C_[i].name.c_str(); }
const char* lt_kernel(int i) { return C_[i].kernel.c_str(); }
size_t lt_workspace(int i) { return C_[i].ws; }

// Appends up to `per` heuristic results for one CU target and scheduling mode. Returns how many were appended.
int lt_enumerate(int in, int out, int B, int bias, int target, int sched, int per, size_t max_ws) {
  if (!H) OK(hipblasLtCreate(&H));
  hipblasLtMatmulDesc_t d;
  hipblasLtMatrixLayout_t A, X, Y;
  hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
  OK(hipblasLtMatmulDescCreate(&d, HIPBLAS_COMPUTE_32F, HIP_R_32F));
  OK(hipblasLtMatmulDescSetAttribute(d, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  OK(hipblasLtMatmulDescSetAttribute(d, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  if (bias) {
    hipblasLtEpilogue_t e = HIPBLASLT_EPILOGUE_BIAS;
    hipDataType t = HIP_R_16BF;
    OK(hipblasLtMatmulDescSetAttribute(d, HIPBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));
    OK(hipblasLtMatmulDescSetAttribute(d, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &t, sizeof(t)));
  }
  int32_t tg = target, sk = sched;
  if (target) OK(hipblasLtMatmulDescSetAttribute(d, HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET, &tg, sizeof(tg)));
  if (sched) OK(hipblasLtMatmulDescSetAttribute(d, HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT, &sk, sizeof(sk)));
  OK(hipblasLtMatrixLayoutCreate(&A, HIP_R_16BF, in, out, in));
  OK(hipblasLtMatrixLayoutCreate(&X, HIP_R_16BF, in, B, in));
  OK(hipblasLtMatrixLayoutCreate(&Y, HIP_R_16BF, out, B, out));
  hipblasLtMatmulPreference_t p;
  OK(hipblasLtMatmulPreferenceCreate(&p));
  OK(hipblasLtMatmulPreferenceSetAttribute(p, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)));
  std::vector<hipblasLtMatmulHeuristicResult_t> r(per);
  int n = 0, added = 0;
  OK(hipblasLtMatmulAlgoGetHeuristic(H, d, A, X, Y, Y, p, per, r.data(), &n));
  for (int i = 0; i < n; i++) {
    if (r[i].state != HIPBLAS_STATUS_SUCCESS || r[i].workspaceSize > max_ws) continue;
    int idx = hipblaslt_ext::getIndexFromAlgo(r[i].algo);
    char nm[96];
    snprintf(nm, 96, "%d@%d/%d", idx, target, sched);
    Cand c{d, A, X, Y, r[i].algo, r[i].workspaceSize, nm, hipblaslt_ext::getKernelNameFromAlgo(H, r[i].algo)};
    C_.push_back(c);
    added++;
  }
  hipblasLtMatmulPreferenceDestroy(p);
  return added;
}

int lt_run(int i, void* st, const void* W, const void* x, const void* bias, void* y, void* ws, size_t wsb) {
  Cand& c = C_[i];
  float one = 1.f, zero = 0.f;
  if (c.ws > wsb) { snprintf(err_, 512, "workspace %zu > %zu", c.ws, wsb); return -2; }
  if (bias) OK(hipblasLtMatmulDescSetAttribute(c.d, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
  OK(hipblasLtMatmul(H, c.d, &one, W, c.A, x, c.B, &zero, y, c.C, y, c.C, &c.algo, ws, c.ws, (hipStream_t)st));
  return 0;
}
}
