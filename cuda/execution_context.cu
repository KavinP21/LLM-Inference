#include "instinct/execution_context.h"

#include "instinct/cuda_utils.h"
#include "instinct/error.h"

#include <functional>
#include <utility>

namespace instinct {

struct ExecutionContext::LinearPlan {
  cublasLtMatmulDesc_t operation{};
  cublasLtMatrixLayout_t a_layout{};
  cublasLtMatrixLayout_t b_layout{};
  cublasLtMatrixLayout_t d_layout{};
  cublasLtMatmulAlgo_t algorithm{};

  ~LinearPlan() {
    if (d_layout) cublasLtMatrixLayoutDestroy(d_layout);
    if (b_layout) cublasLtMatrixLayoutDestroy(b_layout);
    if (a_layout) cublasLtMatrixLayoutDestroy(a_layout);
    if (operation) cublasLtMatmulDescDestroy(operation);
  }
};

std::size_t ExecutionContext::LinearKeyHash::operator()(const LinearKey& key) const noexcept {
  auto hash = std::hash<std::int64_t>{}(key.m);
  hash ^= std::hash<std::int64_t>{}(key.n) + 0x9e3779b9U + (hash << 6U) + (hash >> 2U);
  hash ^= std::hash<std::int64_t>{}(key.k) + 0x9e3779b9U + (hash << 6U) + (hash >> 2U);
  hash ^= std::hash<bool>{}(key.bias) + 0x9e3779b9U + (hash << 6U) + (hash >> 2U);
  hash ^= std::hash<bool>{}(key.is_bf16) + 0x9e3779b9U + (hash << 6U) + (hash >> 2U);
  return hash;
}

ExecutionContext::ExecutionContext(std::size_t workspace_bytes) : workspace_(workspace_bytes) {
  INSTINCT_CUDA(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  try {
    INSTINCT_CUBLAS(cublasLtCreate(&blas_));
  } catch (...) {
    cudaStreamDestroy(stream_);
    throw;
  }
}

ExecutionContext::~ExecutionContext() {
  // Plans own descriptors created from the handle and must die before the handle.
  linear_plans_.clear();
  if (blas_ != nullptr) cublasLtDestroy(blas_);
  if (stream_ != nullptr) cudaStreamDestroy(stream_);
}

ExecutionContext::LinearPlan& ExecutionContext::linear_plan(const LinearKey& key) {
  if (const auto found = linear_plans_.find(key); found != linear_plans_.end()) return *found->second;

  auto plan = std::make_unique<LinearPlan>();
  cublasLtMatmulPreference_t preference{};
  const cudaDataType_t dtype = key.is_bf16 ? CUDA_R_16BF : CUDA_R_16F;
  try {
    // Compute row-major D[M,N] = alpha * A[M,K] * B[N,K]^T + beta * C[M,N] + bias[N]
    // using the native column-major TN transpose identity:
    //   D^T[N,M] = alpha * (B^T[K,N])^T * A^T[K,M] + beta * C^T[N,M] + bias[N]
    // This keeps full cuBLASLt Tensor Core and bias-epilogue coverage on CUDA 12/13.
    INSTINCT_CUBLAS(cublasLtMatmulDescCreate(&plan->operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t trans_a = CUBLAS_OP_T;
    const cublasOperation_t trans_b = CUBLAS_OP_N;
    INSTINCT_CUBLAS(cublasLtMatmulDescSetAttribute(
        plan->operation, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
    INSTINCT_CUBLAS(cublasLtMatmulDescSetAttribute(
        plan->operation, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
    if (key.bias) {
      const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
      INSTINCT_CUBLAS(cublasLtMatmulDescSetAttribute(
          plan->operation, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
      INSTINCT_CUBLAS(cublasLtMatmulDescSetAttribute(
          plan->operation, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &dtype, sizeof(dtype)));
    }
    INSTINCT_CUBLAS(cublasLtMatrixLayoutCreate(&plan->a_layout, dtype, key.k, key.n, key.k));
    INSTINCT_CUBLAS(cublasLtMatrixLayoutCreate(&plan->b_layout, dtype, key.k, key.m, key.k));
    INSTINCT_CUBLAS(cublasLtMatrixLayoutCreate(&plan->d_layout, dtype, key.n, key.m, key.n));
    INSTINCT_CUBLAS(cublasLtMatmulPreferenceCreate(&preference));
    const auto workspace_bytes = workspace_.capacity();
    INSTINCT_CUBLAS(cublasLtMatmulPreferenceSetAttribute(
        preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &workspace_bytes, sizeof(workspace_bytes)));
    cublasLtMatmulHeuristicResult_t heuristic{};
    int returned = 0;
    INSTINCT_CUBLAS(cublasLtMatmulAlgoGetHeuristic(
        blas_, plan->operation, plan->a_layout, plan->b_layout, plan->d_layout,
        plan->d_layout, preference, 1, &heuristic, &returned));
    check(returned == 1, "cuBLASLt found no algorithm for linear layer");
    plan->algorithm = heuristic.algo;
  } catch (...) {
    if (preference) cublasLtMatmulPreferenceDestroy(preference);
    throw;
  }
  cublasLtMatmulPreferenceDestroy(preference);
  auto [inserted, _] = linear_plans_.emplace(key, std::move(plan));
  return *inserted->second;
}

void ExecutionContext::linear_fp16(const void* a, const void* b, const void* bias, void* d,
                                   std::int64_t m, std::int64_t n, std::int64_t k) {
  check(a != nullptr && b != nullptr && d != nullptr, "linear layer received a null tensor");
  check(m > 0 && n > 0 && k > 0, "linear layer dimensions must be positive");
  auto& plan = linear_plan({m, n, k, bias != nullptr, false});
  if (bias != nullptr) {
    INSTINCT_CUBLAS(cublasLtMatmulDescSetAttribute(
        plan.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
  }
  constexpr float alpha = 1.0F;
  constexpr float beta = 0.0F;
  INSTINCT_CUBLAS(cublasLtMatmul(
      blas_, plan.operation, &alpha, b, plan.a_layout, a, plan.b_layout, &beta,
      d, plan.d_layout, d, plan.d_layout, &plan.algorithm,
      workspace_.data(), workspace_.capacity(), stream_));
}

void ExecutionContext::linear_bf16(const void* a, const void* b, const void* bias, void* d,
                                   std::int64_t m, std::int64_t n, std::int64_t k,
                                   float alpha, float beta, const void* c_in) {
  check(a != nullptr && b != nullptr && d != nullptr, "BF16 linear layer received a null tensor");
  check(m > 0 && n > 0 && k > 0, "BF16 linear layer dimensions must be positive");
  auto& plan = linear_plan({m, n, k, bias != nullptr, true});
  if (bias != nullptr) {
    INSTINCT_CUBLAS(cublasLtMatmulDescSetAttribute(
        plan.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
  }
  const void* c_ptr = (c_in != nullptr) ? c_in : d;
  INSTINCT_CUBLAS(cublasLtMatmul(
      blas_, plan.operation, &alpha, b, plan.a_layout, a, plan.b_layout, &beta,
      c_ptr, plan.d_layout, d, plan.d_layout, &plan.algorithm,
      workspace_.data(), workspace_.capacity(), stream_));
}

void ExecutionContext::synchronize() const { INSTINCT_CUDA(cudaStreamSynchronize(stream_)); }

}  // namespace instinct
