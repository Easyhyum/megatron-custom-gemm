// Micro kernels of throttle_bench. Currently: g2s (cp.async only, no MMA).
// s2r and mma modes go in this file as well.
//
// g2s: every CTA walks its K range exactly like the GEMM main loop would, filling a
// `STAGES`-deep SMEM pipeline with cp.async (A tile + B tile per k-block), but nothing
// consumes the data. The thread -> chunk table decides how many chunks of one
// instruction share a physical slot (k1, see g2s_assign.hpp).

#include <cuda_runtime.h>

#include "device_util.cuh"
#include "kernels.hpp"
#include "smem_layout.hpp"

namespace tg {
namespace {

// NA / NB: cp.async instructions per thread for the A / B tile (compile time so the
// per-thread chunk ids stay in registers and the issue loop is fully unrolled).
template <int NA, int NB, int STAGES>
__global__ void g2s_kernel(G2SParams p) {
  extern __shared__ __align__(128) uint8_t smem[];
  constexpr int NT = NA + NB;

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;

  G2SIssueCtx c;
  c.a0 = p.a + uint64_t(blockIdx.x) * p.tile_m * p.ld_a_bytes;
  c.b0 = p.b + uint64_t(blockIdx.y) * p.tile_n * p.ld_b_bytes;
  c.ld_a_bytes = p.ld_a_bytes;
  c.ld_b_bytes = p.ld_b_bytes;
  c.smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  c.a_bytes = p.tile_m * p.tile_k * 2u;
  c.stage_bytes = c.a_bytes + p.tile_n * p.tile_k * 2u;
  c.kblock_bytes = p.tile_k * 2u;
  c.l2cpm = log2_pow2(p.tile_k * 2u / kChunkBytes);
  c.bits_even = p.bits_even;
  c.bits_odd = p.bits_odd;
  // diverge method: group g issues alone. Grouping by slot keeps each partial issue at
  // 4 chunks per slot, so `groups` issues cost groups * 4 wavefronts.
  c.groups = p.diverge_groups;
  c.my_group = (lane % kSlotsPerRow) % (p.diverge_groups ? p.diverge_groups : 1u);

  uint32_t chunk[NT];
#pragma unroll
  for (int j = 0; j < NT; ++j) chunk[j] = p.table[tid * NT + j];

  for (uint32_t kb = 0; kb < p.kblocks; ++kb) {
    g2s_issue<NA, NB>(c, chunk, kb, kb % STAGES, true);
    cp_async_commit();
    cp_async_wait<STAGES - 2>();   // same back-pressure as the GEMM main loop
    __syncthreads();
  }
  cp_async_wait<0>();
  __syncthreads();

  if (p.dump != nullptr) {
    const uint32_t cta = blockIdx.y * p.grid_m + blockIdx.x;
    uint8_t* out = p.dump + uint64_t(cta) * STAGES * c.stage_bytes;
    const uint32_t words = STAGES * c.stage_bytes / 4u;
    const uint32_t* s = reinterpret_cast<const uint32_t*>(smem);
    uint32_t* o = reinterpret_cast<uint32_t*>(out);
    for (uint32_t i = tid; i < words; i += blockDim.x) o[i] = s[i];
  }
}

using KernelFn = void (*)(G2SParams);

KernelFn g2s_select(int n_a, int n_b, int stages) {
#define TG_G2S_CASE(NA_, NB_, ST_) \
  if (n_a == NA_ && n_b == NB_ && stages == ST_) return &g2s_kernel<NA_, NB_, ST_>;
  // 128x256x32: 8 warps, A 2 + B 4 instructions per thread
  TG_G2S_CASE(2, 4, 2) TG_G2S_CASE(2, 4, 3) TG_G2S_CASE(2, 4, 4)
  // 128x128x32: 4 warps, A 4 + B 4
  TG_G2S_CASE(4, 4, 2) TG_G2S_CASE(4, 4, 3) TG_G2S_CASE(4, 4, 4)
#undef TG_G2S_CASE
  return nullptr;
}

}  // namespace

bool g2s_prepare(const TileShape& ts, int stages, int n_a, int n_b, LaunchInfo* info) {
  KernelFn fn = g2s_select(n_a, n_b, stages);
  if (fn == nullptr) return false;
  const size_t smem = size_t(stages) * ts.stage_bytes();
  if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  int occ = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, ts.threads(), smem);
  if (info) {
    info->smem_bytes = smem;
    info->threads = ts.threads();
    info->blocks_per_sm = occ;
  }
  return occ > 0;
}

void g2s_launch(const TileShape& ts, int stages, const G2SParams& p, int grid_m, int grid_n,
                void* stream) {
  const int n_a = ts.a_chunks() / ts.threads(), n_b = ts.b_chunks() / ts.threads();
  KernelFn fn = g2s_select(n_a, n_b, stages);
  const size_t smem = size_t(stages) * ts.stage_bytes();
  fn<<<dim3(grid_m, grid_n), ts.threads(), smem, static_cast<cudaStream_t>(stream)>>>(p);
}

// ---- frequency monitor: one CTA that owns an SM (its SMEM request leaves no room for a GEMM
// CTA) and samples (%globaltimer [ns], %clock64 [cycles]) every `step` cycles ------------------
namespace {
__global__ void freqmon_kernel(unsigned long long* buf, int n, unsigned step) {
  if (threadIdx.x != 0) return;
  unsigned long long c0, g, c;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0));
  for (int i = 0; i < n; ++i) {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g));
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c));
    buf[2 * i] = g; buf[2 * i + 1] = c;
    unsigned long long const next = c0 + (unsigned long long)(i + 1) * step;
    unsigned long long now;
    do { asm volatile("mov.u64 %0, %%clock64;" : "=l"(now)); } while (now < next);
  }
}
}  // namespace

bool freqmon_prepare(size_t smem) {
  if (cudaFuncSetAttribute(freqmon_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}
void freqmon_launch(unsigned long long* buf, int n, unsigned step, size_t smem, void* stream) {
  freqmon_kernel<<<1, 32, smem, static_cast<cudaStream_t>(stream)>>>(buf, n, step);
}

}  // namespace tg
