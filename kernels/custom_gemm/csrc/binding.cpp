#include <torch/extension.h>

// C[M,N] = A[M,K] @ B[K,N], BF16 in/out, FP32 accumulate.
// A and B may be row-major or transposed views (column-major); see gemm_sm120.cu.
torch::Tensor gemm_bf16(torch::Tensor a, torch::Tensor b);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gemm_bf16", &gemm_bf16, "Custom SM120 BF16 GEMM: C = A @ B");
}
