// Device-side helpers shared by kernel_micro.cu and kernel_gemm.cu.
#pragma once
#include <cuda_runtime.h>

#include "smem_layout.hpp"

namespace tg {

__device__ __forceinline__ void cp_async_16(uint32_t smem_addr, const uint8_t* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  if (N == 0) {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
  } else {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
  }
}

__device__ __forceinline__ uint32_t log2_pow2(uint32_t x) { return 31u - __clz(x); }

// Everything a thread needs to issue the G2S copies of one k-block.
struct G2SIssueCtx {
  const uint8_t* a0;       // tile origin of A / B in global memory
  const uint8_t* b0;
  uint64_t ld_a_bytes, ld_b_bytes;
  uint32_t smem_base;      // shared-space address of the stage array
  uint32_t a_bytes, stage_bytes, kblock_bytes;
  uint32_t l2cpm;          // log2(chunks per matrix row)
  uint32_t bits_even, bits_odd;
  uint32_t groups, my_group;   // diverge method (groups <= 1: single issue)
};

// Issue the NA + NB cp.async instructions of this thread for k-block `kb` into buffer `stage`.
// chunk[j] is the physical chunk id from the assignment table.
template <int NA, int NB>
__device__ __forceinline__ void g2s_issue(const G2SIssueCtx& c, const uint32_t* chunk, uint32_t kb,
                                          uint32_t stage, bool diverge) {
  const uint32_t bits = swizzle_bits_for_stage(stage, c.bits_even, c.bits_odd);
  const uint32_t dst_a = c.smem_base + stage * c.stage_bytes;
  const uint32_t dst_b = dst_a + c.a_bytes;
  const uint8_t* src_a = c.a0 + uint64_t(kb) * c.kblock_bytes;
  const uint8_t* src_b = c.b0 + uint64_t(kb) * c.kblock_bytes;
#pragma unroll
  for (int j = 0; j < NA + NB; ++j) {
    const bool is_a = j < NA;
    const uint32_t lin = phys_to_linear_chunk(chunk[j], bits);
    const uint8_t* src = (is_a ? src_a : src_b) +
                         linear_chunk_to_global_offset(lin, c.l2cpm, is_a ? c.ld_a_bytes : c.ld_b_bytes);
    const uint32_t dst = (is_a ? dst_a : dst_b) + phys_chunk_to_smem_offset(chunk[j]);
    if (!diverge || c.groups <= 1u) {
      cp_async_16(dst, src);
    } else {
      // `groups` is a runtime value, so the compiler cannot merge the partial issues.
      for (uint32_t g = 0; g < c.groups; ++g) {
        if (c.my_group == g) cp_async_16(dst, src);
      }
    }
  }
}

}  // namespace tg
