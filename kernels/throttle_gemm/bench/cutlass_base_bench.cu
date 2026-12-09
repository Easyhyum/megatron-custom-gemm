// Survey of stock CUTLASS BF16 GEMM kernels that run on SM120 with cp.async
// (legacy device::Gemm = MmaMultistage). Used to pick the base kernel for throttling.
//   C[M,N] row-major = A[M,K] row-major x B[K,N] column-major (ld = K, i.e. [N,K] K-contiguous)
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/epilogue/thread/linear_combination.h"

using BF = cutlass::bfloat16_t;

template <int TM, int TN, int TK, int ST>
void bench(int M, int N, int K, BF* A, BF* B, BF* C, int iters) {
  using Gemm = cutlass::gemm::device::Gemm<
      BF, cutlass::layout::RowMajor, BF, cutlass::layout::ColumnMajor, BF, cutlass::layout::RowMajor, float,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      cutlass::gemm::GemmShape<TM, TN, TK>, cutlass::gemm::GemmShape<64, 64, TK>,
      cutlass::gemm::GemmShape<16, 8, 16>,
      cutlass::epilogue::thread::LinearCombination<BF, 8, float, float>,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, ST>;
  Gemm gemm;
  typename Gemm::Arguments args({M, N, K}, {A, K}, {B, K}, {C, N}, {C, N}, {1.0f, 0.0f});
  if (gemm.can_implement(args) != cutlass::Status::kSuccess || gemm.initialize(args) != cutlass::Status::kSuccess) {
    std::printf("%dx%dx%d stages=%d : cannot run\n", TM, TN, TK, ST);
    return;
  }
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0); cudaEventCreate(&e1);
  for (int i = 0; i < 5; ++i) gemm.run();
  std::vector<float> ms;
  for (int i = 0; i < iters; ++i) {
    cudaEventRecord(e0);
    cutlass::Status s = gemm.run();
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    if (s != cutlass::Status::kSuccess) { std::printf("run failed\n"); return; }
    float t; cudaEventElapsedTime(&t, e0, e1); ms.push_back(t);
  }
  if (cudaGetLastError() != cudaSuccess) { std::printf("%dx%dx%d stages=%d : CUDA error\n", TM, TN, TK, ST); return; }
  std::sort(ms.begin(), ms.end());
  double t = ms[ms.size() / 2];
  std::printf("%3dx%3dx%2d stages=%d : %.4f ms  %.1f TFLOPS\n", TM, TN, TK, ST, t,
              2.0 * M * N * K / (t * 1e-3) / 1e12);
  std::fflush(stdout);
}

int main(int argc, char** argv) {
  int M = 8192, N = 16384, K = 2048;
  if (argc > 1) std::sscanf(argv[1], "%d,%d,%d", &M, &N, &K);
  BF *A, *B, *C;
  cudaMalloc(&A, size_t(M) * K * 2); cudaMalloc(&B, size_t(N) * K * 2); cudaMalloc(&C, size_t(M) * N * 2);
  std::vector<uint16_t> h(size_t(std::max(M, N)) * K);
  for (size_t i = 0; i < h.size(); ++i) h[i] = uint16_t(0x3C00 + (i * 2654435761u >> 20) % 0x300) ^ uint16_t((i & 1) << 15);
  cudaMemcpy(A, h.data(), size_t(M) * K * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(B, h.data(), size_t(N) * K * 2, cudaMemcpyHostToDevice);
  std::printf("M,N,K = %d,%d,%d\n", M, N, K);
#if PART == 0
  bench<128, 256, 32, 3>(M, N, K, A, B, C, 30);
  bench<128, 256, 32, 4>(M, N, K, A, B, C, 30);
  bench<256, 128, 32, 3>(M, N, K, A, B, C, 30);
  bench<256, 128, 32, 4>(M, N, K, A, B, C, 30);
  bench<128, 128, 32, 4>(M, N, K, A, B, C, 30);
#else
  bench<128, 128, 32, 6>(M, N, K, A, B, C, 30);
  bench<128, 128, 64, 3>(M, N, K, A, B, C, 30);
  bench<128, 256, 64, 2>(M, N, K, A, B, C, 30);
  bench<256, 128, 64, 2>(M, N, K, A, B, C, 30);
  bench<256, 256, 32, 2>(M, N, K, A, B, C, 30);
#endif
  return 0;
}
