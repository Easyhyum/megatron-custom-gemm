// Breakdown micro-benchmark: S2R (ldmatrix.x4) and tensor-core (mma.sync m16n8k16 bf16) costs per MMA step
// of the 64x64 warp tile (8 ldmatrix + 32 mma per K=16 step, 2 steps per K=32 stage).
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <algorithm>
#define MMA(d, a, b) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]))
#define LD4(r0, r1, r2, r3, addr) asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" \
  : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr))
enum { kMma = 0, kLd = 1, kLdMma = 2, kInter = 3, kStage = 4, kStageInter = 5, kLd1Mma4 = 6 };
template <int MODE>
__global__ void k(unsigned long long* out, int iters, unsigned zero) {
  extern __shared__ unsigned char smem[];
  for (int i = threadIdx.x; i < 65536 / 4; i += blockDim.x) ((unsigned*)smem)[i] = 0x3f803f80u;
  __syncthreads();
  const unsigned base = unsigned(__cvta_generic_to_shared(smem)) + (threadIdx.x % 32) * 16;
  const unsigned warp = threadIdx.x / 32;
  unsigned a[4][4], b[8][2], chk = 0; float d[32][4];
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) a[i][j] = 0x3f803f80u + zero;
  for (int i = 0; i < 8; ++i) for (int j = 0; j < 2; ++j) b[i][j] = 0x3f803f80u + zero;
  for (int i = 0; i < 32; ++i) for (int j = 0; j < 4; ++j) d[i][j] = 0.f;
  iters += zero;
  unsigned long long t0, t1;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t0));
  for (int it = 0; it < iters; ++it) {
    auto addr = [&](int i) { return base + (((warp * 8 + it * 8 + i) & 127) * 512); };
    auto lda = [&](int i) { LD4(a[i][0], a[i][1], a[i][2], a[i][3], addr(i)); chk ^= a[i][0]; };
    auto ldb = [&](int i) { LD4(b[2 * i][0], b[2 * i][1], b[2 * i + 1][0], b[2 * i + 1][1], addr(4 + i)); chk ^= b[2 * i][0]; };
    auto ld_all = [&] { for (int i = 0; i < 4; ++i) lda(i); for (int i = 0; i < 4; ++i) ldb(i); };
    auto mma_all = [&] { for (int m = 0; m < 4; ++m) for (int n = 0; n < 8; ++n) MMA(d[m * 8 + n], a[m], b[n]); };
    auto inter = [&] {  // one ldmatrix after every 4 mma.sync (operands of the next step)
      unsigned na[4][4], nb[8][2];
      for (int m = 0; m < 4; ++m) for (int n = 0; n < 8; ++n) {
        MMA(d[m * 8 + n], a[m], b[n]);
        if (n == 3) { LD4(na[m][0], na[m][1], na[m][2], na[m][3], addr(m)); }
        if (n == 7) { LD4(nb[2 * m][0], nb[2 * m][1], nb[2 * m + 1][0], nb[2 * m + 1][1], addr(4 + m)); }
      }
      for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) a[i][j] = na[i][j];
      for (int i = 0; i < 8; ++i) for (int j = 0; j < 2; ++j) b[i][j] = nb[i][j];
    };
    if (MODE == kMma) mma_all();
    if (MODE == kLd) ld_all();
    if (MODE == kLdMma) { ld_all(); mma_all(); }
    if (MODE == kInter) inter();
    if (MODE == kStage) { ld_all(); mma_all(); ld_all(); mma_all(); __syncthreads(); }
    if (MODE == kStageInter) { inter(); inter(); __syncthreads(); }
    if (MODE == kLd1Mma4) { lda(it & 3); for (int n = 0; n < 4; ++n) MMA(d[n], a[it & 3], b[n]); }
  }
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(t1));
  float s = 0; for (int j = 0; j < 32; ++j) for (int i = 0; i < 4; ++i) s += d[j][i];
  if (threadIdx.x % 32 == 0) out[blockIdx.x * 8 + warp] = t1 - t0;
  out[gridDim.x * 8 + (blockIdx.x * 256 + threadIdx.x) % 64] = (unsigned long long)__float_as_uint(s) + chk;
}
template <int MODE> void run(const char* name, int grid, int warps, unsigned long long* d, double unit_ld, double unit_mma) {
  const int iters = 4000;
  cudaFuncSetAttribute(k<MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, 98368);
  for (int r = 0; r < 2; ++r) { k<MODE><<<grid, warps * 32, 98368>>>(d, iters, 0); cudaDeviceSynchronize(); }
  std::vector<unsigned long long> h(grid * 8); cudaMemcpy(h.data(), d, grid * 64, cudaMemcpyDeviceToHost);
  std::vector<double> c; for (int g = 0; g < grid; ++g) for (int w = 0; w < warps; ++w) c.push_back(double(h[g * 8 + w]) / iters);
  std::sort(c.begin(), c.end());
  std::printf("%-34s warps=%d: %8.1f cycles per iteration (min %.1f max %.1f)  [%g ldmatrix, %g mma per iteration]\n", name, warps,
              c[c.size() / 2], c.front(), c.back(), unit_ld, unit_mma);
}
static int num_sms() { int dev = 0; cudaGetDevice(&dev); cudaDeviceProp p; cudaGetDeviceProperties(&p, dev); return p.multiProcessorCount; }   // SM count of the GPU in use (188 on RTX PRO 6000 Blackwell, 170 on RTX 5090)
int main() {
  unsigned long long* d; const int sms = num_sms(); cudaMalloc(&d, sms * 64 + 1024);
  for (int w : {8, 4, 1}) {
    run<kMma>("MMA step (32 mma)", sms, w, d, 0, 32);
    run<kLd>("S2R step (8 ldmatrix.x4)", sms, w, d, 8, 0);
    run<kLdMma>("S2R then MMA, one step", sms, w, d, 8, 32);
    run<kInter>("S2R interleaved in MMA, one step", sms, w, d, 8, 32);
    run<kLd1Mma4>("1 ldmatrix + 4 mma", sms, w, d, 1, 4);
    run<kStage>("stage: 2x(S2R, MMA) + sync", sms, w, d, 16, 64);
    run<kStageInter>("stage: 2x interleaved + sync", sms, w, d, 16, 64);
  }
}
