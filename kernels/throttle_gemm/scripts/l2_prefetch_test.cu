// Does prefetch.global.L2::evict_last protect lines in L2 against later stores?
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <algorithm>
__global__ void rd(const uint4* r, size_t n, unsigned* out) {
  unsigned s = 0; size_t i0 = size_t(blockIdx.x) * blockDim.x + threadIdx.x, st = size_t(gridDim.x) * blockDim.x;
  for (size_t i = i0; i < n; i += st) { uint4 v = r[i]; s += v.x ^ v.w; }
  if (s == 12345) out[0] = s;
}
template <int H> __global__ void pf(const uint4* r, size_t n) {   // one prefetch per 16 B chunk (H=1 last, 2 normal), or per 64 B (H=3 last)
  size_t i0 = size_t(blockIdx.x) * blockDim.x + threadIdx.x, st = size_t(gridDim.x) * blockDim.x;
  for (size_t i = i0; i < n; i += st) {
    if (H == 1) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(r + i) : "memory");
    if (H == 2) asm volatile("prefetch.global.L2::evict_normal [%0];" :: "l"(r + i) : "memory");
    if (H == 3 && (i & 3) == 0) asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(r + i) : "memory");
  }
}
template <int H> __global__ void wr(uint4* w, size_t n) {
  unsigned long long pol = 0;
  if (H == 1) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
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
  cudaMalloc(&R, 128 * MB); cudaMalloc(&W, 2048 * MB); cudaMalloc(&o, 64); cudaMemset(R, 1, 128 * MB);
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  auto read_ms = [&](size_t rmb) { cudaEventRecord(e0); rd<<<sms, 256>>>(R, rmb * MB / 16, o); cudaEventRecord(e1); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms, e0, e1); return ms; };
  auto write = [&](int h, size_t wmb) { if (!wmb) return; size_t n = wmb * MB / 16; if (h == 0) wr<0><<<sms, 256>>>(W, n); else wr<1><<<sms, 256>>>(W, n); cudaDeviceSynchronize(); };
  auto prefetch = [&](int h, size_t rmb) { size_t n = rmb * MB / 16; if (h == 1) pf<1><<<sms, 256>>>(R, n); if (h == 2) pf<2><<<sms, 256>>>(R, n); if (h == 3) pf<3><<<sms, 256>>>(R, n); cudaDeviceSynchronize(); };
  // prep: 0 = read only, 1 = read then prefetch evict_last, 2 = read then prefetch evict_normal, 3 = read then prefetch evict_last per 64 B,
  //       4 = prefetch evict_last only (cold lines, no read)
  const char* nm[] = {"read", "read + pf evict_last", "read + pf evict_normal", "read + pf last / 64 B", "pf evict_last only (cold)"};
  for (size_t rmb : {32, 64, 128}) {
    std::printf("R = %zu MB: re-read time (ms, median of 7) after W MB of stores\n%-28s", rmb, "prep \\ stores");
    struct Wc { int h; size_t mb; const char* n; } ws[] = {{0, 0, "none"}, {0, 64, "stock 64"}, {0, 256, "stock 256"}, {0, 1024, "stock 1024"}, {1, 256, "first 256"}, {1, 1024, "first 1024"}};
    for (auto& w : ws) std::printf(" %10s", w.n); std::printf("\n");
    for (int prep = 0; prep < 5; ++prep) {
      std::printf("%-28s", nm[prep]);
      for (auto& w : ws) {
        std::vector<float> t;
        for (int r = 0; r < 7; ++r) {
          write(0, 2048);
          if (prep != 4) { read_ms(rmb); read_ms(rmb); }
          if (prep >= 1 && prep <= 3) prefetch(prep, rmb);
          if (prep == 4) prefetch(1, rmb);
          write(w.h, w.mb); t.push_back(read_ms(rmb));
        }
        std::sort(t.begin(), t.end()); std::printf(" %10.3f", t[3]);
      }
      std::printf("\n");
    }
    write(0, 2048); std::printf("cold: %.3f ms\n", read_ms(rmb));
  }
  std::printf("status %d\n", int(cudaGetLastError()));
}
