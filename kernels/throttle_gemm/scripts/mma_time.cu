#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <algorithm>
#define MMA(d) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]))
// nacc independent accumulators (1 = dependent chain = latency, 32 = like the GEMM step)
template <int NACC>
__global__ void k(unsigned long long* out, int iters, unsigned seed) {
  iters += seed;
  unsigned a[4], b[2]; float d[NACC][4];
  for (int i = 0; i < 4; ++i) a[i] = 0x3f803f80u ^ (seed * (threadIdx.x + i));
  for (int i = 0; i < 2; ++i) b[i] = 0x3f803f80u ^ (seed * (threadIdx.x + 7 + i));
  for (int j = 0; j < NACC; ++j) for (int i = 0; i < 4; ++i) d[j][i] = 0.f;
  __syncthreads();
  unsigned long long t0, t1;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0));
  for (int it = 0; it < iters; ++it)
    for (int j = 0; j < NACC; ++j) MMA(d[j]);
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1));
  float s = 0; for (int j = 0; j < NACC; ++j) for (int i = 0; i < 4; ++i) s += d[j][i];
  if (threadIdx.x % 32 == 0) out[blockIdx.x * 8 + threadIdx.x / 32] = (t1 - t0);
  out[gridDim.x * 8 + (blockIdx.x * 256 + threadIdx.x) % 64] = (unsigned long long)__float_as_uint(s);
}
template <int NACC> void run(int grid, int warps, unsigned long long* d) {
  const int iters = 200000 / NACC;
  k<NACC><<<grid, warps * 32>>>(d, iters, 0); cudaDeviceSynchronize();
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  cudaEventRecord(e0); k<NACC><<<grid, warps * 32>>>(d, iters, 0); cudaEventRecord(e1); cudaEventSynchronize(e1);
  float ms; cudaEventElapsedTime(&ms, e0, e1);
  std::vector<unsigned long long> h(grid * 8); cudaMemcpy(h.data(), d, grid * 64, cudaMemcpyDeviceToHost);
  std::vector<double> c; for (int g = 0; g < grid; ++g) for (int w = 0; w < warps; ++w) c.push_back(double(h[g * 8 + w]) / (iters * NACC));
  std::sort(c.begin(), c.end());
  const double n = double(iters) * NACC;
  std::printf("acc=%2d grid=%3d warps=%d: %.2f cycles per mma per warp (min %.2f max %.2f), %.2f ns wall per mma per warp, SM rate %.2f ns per mma -> %.2f TFLOPS/SM\n",
              NACC, grid, warps, c[c.size() / 2], c.front(), c.back(), ms * 1e6 / n, ms * 1e6 / n / warps, 4096.0 * warps / (ms * 1e6 / n) / 1e3);
}
static int num_sms() { int dev = 0; cudaGetDevice(&dev); cudaDeviceProp p; cudaGetDeviceProperties(&p, dev); return p.multiProcessorCount; }   // SM count of the GPU in use (188 on RTX PRO 6000 Blackwell, 170 on RTX 5090)
int main() {
  unsigned long long* d; const int sms = num_sms(); cudaMalloc(&d, sms * 64 + 1024);
  for (int grid : {1, sms}) for (int w : {1, 2, 4, 8}) { run<1>(grid, w, d); run<8>(grid, w, d); run<32>(grid, w, d); }
}
