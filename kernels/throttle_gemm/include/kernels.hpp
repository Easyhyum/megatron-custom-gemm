// Host-visible launch interface of the micro kernels (src/kernel_micro.cu).
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "smem_layout.hpp"

namespace tg {

struct G2SParams {
  const uint8_t* a;        // [M, K] BF16, row-major (K contiguous)
  const uint8_t* b;        // [N, K] BF16, K contiguous
  uint64_t ld_a_bytes;     // bytes between matrix rows of A
  uint64_t ld_b_bytes;
  const uint16_t* table;   // G2S assignment, [threads][n_a + n_b] (see g2s_assign.hpp)
  uint8_t* dump;           // optional: [num_cta][stages * stage_bytes] copy of SMEM at the end
  uint32_t tile_m, tile_n, tile_k;
  uint32_t kblocks;        // K / tile_k
  uint32_t bits_even, bits_odd;   // swizzle bits per pipeline buffer parity
  uint32_t diverge_groups; // 1 = one cp.async issue per instruction; k = k divergent issues
  uint32_t grid_m;         // CTAs along M (for the dump index)
};

struct LaunchInfo {
  size_t smem_bytes;
  int threads;
  int blocks_per_sm;       // occupancy
};

// Returns false if the (tile, stages) combination has no compiled instance.
// `stream` is a cudaStream_t passed as void* so that host code needs no CUDA headers here.
bool g2s_prepare(const TileShape& ts, int stages, int n_a, int n_b, LaunchInfo* info);
void g2s_launch(const TileShape& ts, int stages, const G2SParams& p, int grid_m, int grid_n,
                void* stream);

// ---- full GEMM on the stock CUTLASS cp.async kernel (src/kernel_cutlass.cu) ----
//   C[M,N] row-major = A[M,K] row-major x B[N,K]^T (K contiguous), BF16 in/out, FP32 accumulate
struct CGemmArgs {
  const void* a;
  const void* b;
  void* c;
  int m, n, k;
  const uint16_t* thread_perm;   // device table [threads], nullptr = stock assignment
  int stagger = 0;               // time staggering of the main-loop copies (0 = stock)
  unsigned sm_ticks = 0, sm_group = 16, sm_first = 0;   // SM stagger (see gemm_kernel_throttled.h)
  int perm_ops = 3;              // operands thread_perm applies to (bit 0: A, bit 1: B)
  int c_hint = 0;                // L2 eviction priority of the C stores: 0 stock, 1 evict_first, 2 evict_last, 3 evict_normal
  bool no_load = false;          // diagnostic: main loop issues no cp.async (results invalid)
  unsigned long long* t0 = nullptr;      // device [1]: %globaltimer at the start of CTA 0 (freq trace)
  unsigned long long* stats = nullptr;   // device [32]: mode 5 poll hits / misses, or trace counters
};

// frequency monitor (kernel_micro.cu): buf holds n pairs (globaltimer ns, clock64)
bool freqmon_prepare(size_t smem);
void freqmon_launch(unsigned long long* buf, int n, unsigned step, size_t smem, void* stream);

bool cgemm_prepare(const TileShape& ts, int stages, LaunchInfo* info, int stagger = 0);
void cgemm_launch(const TileShape& ts, int stages, const CGemmArgs& a, void* stream);
/// N0: read `bytes` at p (one word per 32 B) so that the range passes through the L2 cache
void touch_launch(const void* p, size_t bytes);
// Bank slot of the G2S chunks of each thread in the CUTLASS SMEM layout (host side).
std::vector<int> cgemm_thread_slots(const TileShape& ts, int stages);
// Global coordinates of every G2S access of each thread: triples {isB, strided, contiguous}.
std::vector<std::vector<int>> cgemm_thread_global(const TileShape& ts, int stages);

}  // namespace tg
