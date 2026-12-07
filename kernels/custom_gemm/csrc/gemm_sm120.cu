// Custom SM120 GEMM entry point.
//
// Megatron calls this for three GEMMs per linear layer (see custom_gemm/__init__.py):
//   fwd   : Y [T,out]  = X  [T,in]  @ W^T      A row-major,  B col-major ("TN")
//   dgrad : dX[T,in]   = dY [T,out] @ W        A row-major,  B row-major ("TT"/NN)
//   wgrad : dW[out,in] = dY^T       @ X        A col-major,  B row-major ("NT")
// Layout is detected from strides, so no transpose copies are made on the Python side.
//
// TODO: replace the fallback with your CUTLASS / hand-written kernel launch.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

enum class Layout { RowMajor, ColMajor };

static Layout layout_of(const torch::Tensor& t) {
  if (t.stride(1) == 1 && t.stride(0) >= t.size(1)) return Layout::RowMajor;
  if (t.stride(0) == 1 && t.stride(1) >= t.size(0)) return Layout::ColMajor;
  TORCH_CHECK(false, "custom_gemm: operand must be row- or column-major (got strides ",
              t.stride(0), ",", t.stride(1), ")");
}

// ---- your kernel goes here --------------------------------------------------
// Return true if handled; false falls back to cuBLAS (handy while only some
// layouts/shapes are implemented).
static bool launch_custom_gemm(const torch::Tensor& a, Layout la,
                               const torch::Tensor& b, Layout lb,
                               torch::Tensor& c, cudaStream_t stream) {
  (void)a; (void)la; (void)b; (void)lb; (void)c; (void)stream;
  // Example plan:
  //   if (la == Layout::RowMajor && lb == Layout::ColMajor) { run_tn_kernel(...); return true; }
  return false;
}
// -----------------------------------------------------------------------------

torch::Tensor gemm_bf16(torch::Tensor a, torch::Tensor b) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "custom_gemm: CUDA tensors required");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "custom_gemm: 2-D operands required");
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16,
              "custom_gemm: BF16 operands required");
  TORCH_CHECK(a.size(1) == b.size(0), "custom_gemm: K mismatch ", a.sizes(), " x ", b.sizes());

  const c10::cuda::CUDAGuard guard(a.device());
  auto c = torch::empty({a.size(0), b.size(1)}, a.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();   // stay on Megatron's stream

  if (!launch_custom_gemm(a, layout_of(a), b, layout_of(b), c, stream)) {
    at::matmul_out(c, a, b);   // fallback: cuBLAS
  }
  return c;
}
