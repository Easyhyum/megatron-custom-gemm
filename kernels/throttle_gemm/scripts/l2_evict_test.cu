// Does an L2 eviction-priority hint on stores protect data that is already in L2?
// warm R (read), write W bytes with a given store flavour, time re-reading R.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <algorithm>
__global__ void rd(const uint4* r, size_t n, unsigned* out) {
  unsigned s = 0; size_t i0 = size_t(blockIdx.x) * blockDim.x + threadIdx.x, st = size_t(gridDim.x) * blockDim.x;
  for (size_t i = i0; i < n; i += st) { uint4 v = r[i]; s += v.x ^ v.w; }
  if (s == 12345) out[0] = s;
}
template <int H> __global__ void wr(uint4* w, size_t n) {
  unsigned long long pol = 0;
  if (H == 1) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  if (H == 2) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  if (H == 3) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
  size_t i0 = size_t(blockIdx.x) * blockDim.x + threadIdx.x, st = size_t(gridDim.x) * blockDim.x;
  for (size_t i = i0; i < n; i += st) {
    unsigned x = unsigned(i);
    if (H == 0) w[i] = make_uint4(x, x, x, x);
    else asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1, %1, %1, %1}, %2;" :: "l"(w + i), "r"(x), "l"(pol) : "memory");
  }
}
static int num_sms() { int dev = 0; cudaGetDevice(&dev); cudaDeviceProp p; cudaGetDeviceProperties(&p, dev); return p.multiProcessorCount; }   // SM count of the GPU in use (188 on RTX PRO 6000 Blackwell, 170 on RTX 5090)
int main() {
  const int sms = num_sms();
  const size_t MB = 1 << 20; uint4 *R, *W; unsigned* o;
  cudaMalloc(&R, 64 * MB); cudaMalloc(&W, 2048 * MB); cudaMalloc(&o, 64); cudaMemset(R, 1, 64 * MB);
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  auto read_ms = [&](size_t rmb) { cudaEventRecord(e0); rd<<<sms, 256>>>(R, rmb * MB / 16, o); cudaEventRecord(e1); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1); return ms; };
  auto write = [&](int h, size_t wmb) {
    if (!wmb) return; size_t n = wmb * MB / 16;
    if (h == 0) wr<0><<<sms, 256>>>(W, n); if (h == 1) wr<1><<<sms, 256>>>(W, n); if (h == 2) wr<2><<<sms, 256>>>(W, n); if (h == 3) wr<3><<<sms, 256>>>(W, n);
    cudaDeviceSynchronize();
  };
  const char* nm[] = {"stock store", "evict_first", "evict_last", "evict_normal"};
  for (size_t rmb : {32, 64}) {
    std::printf("re-read time of %zu MB that was in L2 (ms, median of 7); between the reads W MB are written\n   W MB:", rmb);
    const size_t ws[] = {0, 16, 64, 128, 256, 1024};
    for (size_t w : ws) std::printf(" %7zu", w); std::printf("\n");
    for (int h = 0; h < 4; ++h) {
      std::printf("%-13s", nm[h]);
      for (size_t w : ws) {
        std::vector<float> t;
        for (int r = 0; r < 7; ++r) { write(0, 2048); read_ms(rmb); read_ms(rmb); write(h, w); t.push_back(read_ms(rmb)); }
        std::sort(t.begin(), t.end()); std::printf(" %7.3f", t[3]);
      }
      std::printf("\n");
    }
    write(0, 2048); std::printf("cold (after 2 GB of stock stores): %.3f ms\n", read_ms(rmb));
  }
  std::printf("status %d\n", int(cudaGetLastError()));
}
