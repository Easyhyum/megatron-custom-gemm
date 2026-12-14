/***************************************************************************************************
 * Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

/*! \file
    \brief Template for a pipelined GEMM kernel. Does not compute batching or support split-K.
*/

// Fork of cutlass/gemm/kernel/gemm.h (CUTLASS, BSD-3-Clause, see header above).
// Changes for throttle_gemm (search for "throttle_gemm:"):
//   * Params::thread_perm: optional [kThreadCount] table; the G2S copies of the main loop
//     are issued as if this thread were thread_perm[threadIdx.x]
//   * second pair of global iterators + Mma constructed with the permuted id
#pragma once

#include "cutlass/cutlass.h"

#include "cutlass/gemm/gemm.h"
#include "cutlass/matrix_coord.h"
#include "cutlass/semaphore.h"
#include "cutlass/arch/arch.h"

/////////////////////////////////////////////////////////////////////////////////////////////////

namespace cutlass {
namespace gemm {
namespace kernel {

/////////////////////////////////////////////////////////////////////////////////////////////////

template <
  typename Mma_,                  ///! Threadblock-scoped matrix multiply-accumulate 
  typename Epilogue_,             ///! Epilogue
  typename ThreadblockSwizzle_,   ///! Threadblock swizzling function
  bool SplitKSerial               ///! If true, code supporting split-K via serial reduction is enabled.
>
struct GemmN1 {

  using Mma = Mma_;
  using Epilogue = Epilogue_;
  using OutputOp = typename Epilogue::OutputOp;
  using ThreadblockSwizzle = ThreadblockSwizzle_;
  static bool const kSplitKSerial = SplitKSerial;

  /// Warp count (concept: GemmShape)
  using WarpCount = typename Mma::WarpCount;
  static int const kThreadCount = 32 * WarpCount::kCount;

  /// Parameters structure
  struct Params {
    cutlass::gemm::GemmCoord problem_size;
    cutlass::gemm::GemmCoord grid_tiled_shape;
    int swizzle_log_tile;
    typename Mma::IteratorA::Params params_A;
    typename Mma::IteratorA::TensorRef ref_A;
    typename Mma::IteratorB::Params params_B;
    typename Mma::IteratorB::TensorRef ref_B;
    typename Epilogue::OutputTileIterator::Params params_C;
    typename Epilogue::OutputTileIterator::TensorRef ref_C;
    typename Epilogue::OutputTileIterator::Params params_D;
    typename Epilogue::OutputTileIterator::TensorRef ref_D;
    typename OutputOp::Params output_op;
    int *semaphore;
    int gemm_k_size;
    // For gather+scatter operations
    int const *gather_A_indices;
    int const *gather_B_indices;
    int const *scatter_D_indices;
    /// throttle_gemm: main-loop G2S thread permutation (nullptr = stock assignment)
    unsigned short const *thread_perm = nullptr;
    /// throttle_gemm: operands the permutation applies to (bit 0: A, bit 1: B)
    int tg_perm_ops = 3;
    /// throttle_gemm: optional [2] counters of the stagger mode 5 polls (hit, miss)
    unsigned long long *tg_stats = nullptr;
    /// throttle_gemm: optional [1], %globaltimer at the start of CTA 0
    unsigned long long *tg_t0 = nullptr;
    /// throttle_gemm diagnostic: no main-loop loads (timing only, results invalid)
    bool tg_no_load = false;
    /// throttle_gemm: L2 eviction priority of the C stores (0 stock store, 1 evict_first, 2 evict_last, 3 evict_normal)
    int tg_c_hint = 0;
    /// throttle_gemm, SM stagger: CTAs 0 .. tg_sm_first-1 (the first wave) start their main loop
    /// (cta / tg_sm_group) * tg_sm_ticks clock64 ticks after the prologue
    unsigned tg_sm_ticks = 0, tg_sm_group = 16, tg_sm_first = 0;

    //
    // Methods
    //

    CUTLASS_HOST_DEVICE
    Params(): swizzle_log_tile(0), semaphore(0), gemm_k_size(0) { }

    CUTLASS_HOST_DEVICE
    Params(
      cutlass::gemm::GemmCoord const & problem_size,
      cutlass::gemm::GemmCoord const & grid_tiled_shape,
      typename Mma::IteratorA::TensorRef ref_A,
      typename Mma::IteratorB::TensorRef ref_B,
      typename Epilogue::OutputTileIterator::TensorRef ref_C,
      typename Epilogue::OutputTileIterator::TensorRef ref_D,
      typename OutputOp::Params output_op = typename OutputOp::Params(),
      int *workspace = nullptr,
      int const *gather_A_indices = nullptr,
      int const *gather_B_indices = nullptr,
      int const *scatter_D_indices = nullptr
    ):
      problem_size(problem_size),
      grid_tiled_shape(grid_tiled_shape),
      swizzle_log_tile(ThreadblockSwizzle().get_log_tile(grid_tiled_shape)),
      params_A(ref_A.layout()),
      ref_A(ref_A),
      params_B(ref_B.layout()),
      ref_B(ref_B),
      params_C(ref_C.layout()),
      ref_C(ref_C),
      params_D(ref_D.layout()),
      ref_D(ref_D),
      output_op(output_op),
      gather_A_indices(gather_A_indices),
      gather_B_indices(gather_B_indices),
      scatter_D_indices(scatter_D_indices) {

      int total_gemm_k_iterations = (problem_size.k() + Mma::Shape::kK - 1) / Mma::Shape::kK;
      int gemm_k_iterations = (total_gemm_k_iterations + grid_tiled_shape.k() - 1) / grid_tiled_shape.k();
      
      gemm_k_size = gemm_k_iterations * Mma::Shape::kK;

    semaphore = workspace;
    }
  };

  /// Shared memory storage structure
  union SharedStorage {
    typename Mma::SharedStorage main_loop;
    typename Epilogue::SharedStorage epilogue;
  };

  //
  // Methods
  //

  CUTLASS_HOST_DEVICE
  GemmN1() { } 

  /// Determines whether kernel satisfies alignment
  CUTLASS_HOST_DEVICE
  static Status can_implement(
    cutlass::gemm::GemmCoord const & problem_size,
    typename Mma::IteratorA::TensorRef ref_A,
    typename Mma::IteratorB::TensorRef ref_B,
    typename Epilogue::OutputTileIterator::TensorRef ref_C,
    typename Epilogue::OutputTileIterator::TensorRef ref_D) {

    static int const kAlignmentA = (platform::is_same<typename Mma::IteratorA::Layout,
                                                      layout::ColumnMajorInterleaved<32>>::value)
                                   ? 32
                                   : (platform::is_same<typename Mma::IteratorA::Layout,
                                                        layout::ColumnMajorInterleaved<64>>::value)
                                     ? 64
                                     : Mma::IteratorA::AccessType::kElements;
    static int const kAlignmentB =  (platform::is_same<typename Mma::IteratorB::Layout,
                                                       layout::RowMajorInterleaved<32>>::value)
                                   ? 32
                                   : (platform::is_same<typename Mma::IteratorB::Layout,
                                                        layout::RowMajorInterleaved<64>>::value)
                                     ? 64
                                     : Mma::IteratorB::AccessType::kElements;
    static int const kAlignmentC = (platform::is_same<typename Epilogue::OutputTileIterator::Layout,
                                                      layout::ColumnMajorInterleaved<32>>::value)
                                   ? 32
                                   : (platform::is_same<typename Epilogue::OutputTileIterator::Layout,
                                                        layout::ColumnMajorInterleaved<64>>::value)
                                     ? 64
                                     : Epilogue::OutputTileIterator::kElementsPerAccess;

    if (!TensorRef_aligned(ref_A, kAlignmentA)) {
      return Status::kErrorMisalignedOperand;
    }

    if (!TensorRef_aligned(ref_B, kAlignmentB)) {
      return Status::kErrorMisalignedOperand;
    }

    if (!TensorRef_aligned(ref_C, kAlignmentC)) {
      return Status::kErrorMisalignedOperand;
    }

    if (!TensorRef_aligned(ref_D, kAlignmentC)) {
      return Status::kErrorMisalignedOperand;
    }

    return Status::kSuccess;
  }

  /// Executes one GEMM
  CUTLASS_DEVICE
  void operator()(Params const &params, SharedStorage &shared_storage) {

    // Compute threadblock location
    ThreadblockSwizzle threadblock_swizzle;

    cutlass::gemm::GemmCoord threadblock_tile_offset =
        threadblock_swizzle.get_tile_offset(params.swizzle_log_tile);

    // Early exit if CTA is out of range
    if (params.grid_tiled_shape.m() <= threadblock_tile_offset.m() ||
      params.grid_tiled_shape.n() <= threadblock_tile_offset.n()) {

      return;
    }

    // Compute initial location in logical coordinates
    cutlass::MatrixCoord tb_offset_A{
      threadblock_tile_offset.m() * Mma::Shape::kM,
      threadblock_tile_offset.k() * params.gemm_k_size,
    };

    cutlass::MatrixCoord tb_offset_B{
      threadblock_tile_offset.k() * params.gemm_k_size,
      threadblock_tile_offset.n() * Mma::Shape::kN
    };

    // Problem size is a function of threadblock index in the K dimension
    int problem_size_k = min(
      params.problem_size.k(), 
      (threadblock_tile_offset.k() + 1) * params.gemm_k_size);

    // Compute threadblock-scoped matrix multiply-add
    int gemm_k_iterations = (problem_size_k - tb_offset_A.column() + Mma::Shape::kK - 1) / Mma::Shape::kK;

    // Compute position within threadblock
    int thread_idx = threadIdx.x;

    // Construct iterators to A and B operands
    typename Mma::IteratorA iterator_A(
      params.params_A,
      params.ref_A.data(),
      {params.problem_size.m(), problem_size_k},
      thread_idx,
      tb_offset_A,
      params.gather_A_indices);

    typename Mma::IteratorB iterator_B(
      params.params_B,
      params.ref_B.data(),
      {problem_size_k, params.problem_size.n()},
      thread_idx,
      tb_offset_B,
      params.gather_B_indices);

    // throttle_gemm: iterators that copy the chunks of thread thread_perm[thread_idx]
    int thread_idx_perm =
        params.thread_perm != nullptr ? int(params.thread_perm[thread_idx]) : thread_idx;
    int thread_idx_throttled = (params.tg_perm_ops & 1) ? thread_idx_perm : thread_idx;
    int thread_idx_throttled_B = (params.tg_perm_ops & 2) ? thread_idx_perm : thread_idx;

    typename Mma::IteratorA iterator_A_throttled(
      params.params_A,
      params.ref_A.data(),
      {params.problem_size.m(), problem_size_k},
      thread_idx_throttled,
      tb_offset_A,
      params.gather_A_indices);

    typename Mma::IteratorB iterator_B_throttled(
      params.params_B,
      params.ref_B.data(),
      {problem_size_k, params.problem_size.n()},
      thread_idx_throttled_B,
      tb_offset_B,
      params.gather_B_indices);

    if (params.tg_t0 != nullptr && threadIdx.x == 0 && blockIdx.x + blockIdx.y * gridDim.x == 0) {
      unsigned long long g;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g));
      *params.tg_t0 = g;
    }

    // Broadcast the warp_id computed by lane 0 to ensure dependent code
    // is compiled as warp-uniform.
    int warp_idx = canonical_warp_idx_sync();
    int lane_idx = threadIdx.x % 32;

    //
    // Main loop
    //

    // Construct thread-scoped matrix multiply
    Mma mma(shared_storage.main_loop, thread_idx, thread_idx_throttled, thread_idx_throttled_B, warp_idx, lane_idx);
    // 16 bytes right after the CUTLASS shared storage hold the mbarriers of stagger mode 5
    mma.set_no_load(params.tg_no_load);
    {
      unsigned const cta = blockIdx.x + blockIdx.y * gridDim.x;
      // N1, phase code 6: tg_sm_ticks carries the wave grid period instead (--sm-stagger-us = period in us)
      // phase code 9 (A/B blocks): as 6, and the waves of every second block of tg_sm_group waves (wave = cta /
      // tg_sm_first) add up to 2047 cycles (about one k-block) after the grid instant: blocks 0, 2, .. are aligned,
      // blocks 1, 3, .. have the same wave structure with the k-block phases scattered
      if (Mma::kTgPhase == 6 || Mma::kTgPhase == 9) {
        unsigned const wave = cta / (params.tg_sm_first ? params.tg_sm_first : 1u);
        bool const scat = Mma::kTgPhase == 9 && ((wave / (params.tg_sm_group ? params.tg_sm_group : 1u)) & 1u);
        // Wave 0 picks its grid instant from the CTA entry time, which is the same on all SMs within two timer
        // ticks: the first instant at least 24 us later. (Picked after the prologue, a launch that happens to
        // start just before an instant splits the SMs over two instants, and they stay split for the whole kernel.)
        unsigned long long min_release = 0;
        if (cta < params.tg_sm_first) {
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(min_release));
          min_release += 24000ull;
        }
        mma.set_wave_grid((unsigned long long)params.tg_sm_ticks * 1000ull / 2170ull,
                          scat ? ((cta * 0x9E3779B1u) >> 20) & 2047u : 0u, min_release);
      }
      else if (params.tg_sm_ticks != 0 && cta < params.tg_sm_first)
        mma.set_sm_delay((unsigned long long)(cta / params.tg_sm_group) * params.tg_sm_ticks);
    }
    mma.set_stagger(warp_idx, thread_idx,
                    reinterpret_cast<char *>(&shared_storage) + (sizeof(SharedStorage) + 15) / 16 * 16,
                    params.tg_stats);

    typename Mma::FragmentC accumulators;

    accumulators.clear();

    // throttle_gemm, SM phase: time stamps of this CTA and the start delay that spreads the phases
    unsigned long long tg_ph_start = 0;
    if (Mma::kTgPhase) {
      asm volatile("mov.u64 %0, %%clock64;" : "=l"(tg_ph_start));
      // phase code 4: CTA start / end in %globaltimer (ns, comparable across SMs; clock64 is per SM)
      if (Mma::kTgPhase == 4) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tg_ph_start));
      if (Mma::kTgPhase >= 2 && Mma::kTgPhase != 4 && Mma::kTgPhase != 6 && Mma::kTgPhase != 9) {
        unsigned const cta = blockIdx.x + blockIdx.y * gridDim.x;
        unsigned long long delay = ((cta * 0x9E3779B1u) >> 20) & 2047u;   // ticks, about one k-block
        // phase code 5: only the first wave (188 SMs) is delayed, by up to 65535 ticks (about 32 k-blocks);
        // the start time recorded is the one after the delay
        if (Mma::kTgPhase == 5) delay = cta < 188u ? ((cta * 0x9E3779B1u) >> 15) & 65535u : 0u;
        // N1, phase codes 7 / 8: only the first wave is delayed, by up to 2047 ticks (about one k-block: the
        // k-block phases are scattered, the start ramp is not stretched) / 65535 ticks (as code 5)
        if (Mma::kTgPhase == 7) delay = cta < params.tg_sm_first ? ((cta * 0x9E3779B1u) >> 20) & 2047u : 0u;
        if (Mma::kTgPhase == 8) delay = cta < params.tg_sm_first ? ((cta * 0x9E3779B1u) >> 15) & 65535u : 0u;
        unsigned long long now;
        do { asm volatile("mov.u64 %0, %%clock64;" : "=l"(now)); } while (now - tg_ph_start < delay);
        if (Mma::kTgPhase == 5) tg_ph_start = now;
        // N1: codes 7 / 8 record like code 4 (%globaltimer, comparable across SMs), start = after the delay
        if (Mma::kTgPhase == 7 || Mma::kTgPhase == 8) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tg_ph_start));
      }
    }

    if (!kSplitKSerial || gemm_k_iterations > 0) {
      // Compute threadblock-scoped matrix multiply-add
      mma(gemm_k_iterations, accumulators, iterator_A, iterator_B,
          iterator_A_throttled, iterator_B_throttled, accumulators);
    }

    if ((Mma::kTgPhase == 1 || Mma::kTgPhase == 2 || Mma::kTgPhase >= 4) && thread_idx == 0 && params.tg_stats != nullptr) {
      unsigned long long now;
      asm volatile("mov.u64 %0, %%clock64;" : "=l"(now));
      if (Mma::kTgPhase == 4 || Mma::kTgPhase >= 6) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
      // N1, phase code 6: the recorded start is the grid instant at which the main loop was released
      if (Mma::kTgPhase == 6 || Mma::kTgPhase == 9) tg_ph_start = mma.tg_wave_start();
      unsigned long long *rec = params.tg_stats + size_t(blockIdx.x + blockIdx.y * gridDim.x) * 4;
      rec[0] = tg_ph_start; rec[1] = mma.tg_ph_time(0); rec[2] = mma.tg_ph_time(1); rec[3] = now;
    }

    //
    // Epilogue
    //

    OutputOp output_op(params.output_op);

    //
    // Masked tile iterators constructed from members
    //

    threadblock_tile_offset =
        threadblock_swizzle.get_tile_offset(params.swizzle_log_tile);

    //assume identity swizzle
    MatrixCoord threadblock_offset(
      threadblock_tile_offset.m() * Mma::Shape::kM,
      threadblock_tile_offset.n() * Mma::Shape::kN
    );

    int block_idx = threadblock_tile_offset.m() + threadblock_tile_offset.n() * params.grid_tiled_shape.m();

    // Construct the semaphore.
    Semaphore semaphore(params.semaphore + block_idx, thread_idx);

    // If performing a reduction via split-K, fetch the initial synchronization
    if (kSplitKSerial && params.grid_tiled_shape.k() > 1) {
      
      // Fetch the synchronization lock initially but do not block.
      semaphore.fetch();

      // Indicate which position in a serial reduction the output operator is currently updating
      output_op.set_k_partition(threadblock_tile_offset.k(), params.grid_tiled_shape.k());
    }

    // Tile iterator loading from source tensor.
    typename Epilogue::OutputTileIterator iterator_C(
      params.params_C,
      params.ref_C.data(),
      params.problem_size.mn(),
      thread_idx,
      threadblock_offset,
      params.scatter_D_indices
    );

    // Tile iterator writing to destination tensor.
    typename Epilogue::OutputTileIterator iterator_D(
      params.params_D,
      params.ref_D.data(),
      params.problem_size.mn(),
      thread_idx,
      threadblock_offset,
      params.scatter_D_indices
    );
    iterator_D.tg_set_hint(params.tg_c_hint);   // throttle_gemm: L2 eviction priority of the C stores

    Epilogue epilogue(
      shared_storage.epilogue, 
      thread_idx, 
      warp_idx, 
      lane_idx);

    // Wait on the semaphore - this latency may have been covered by iterator construction
    if (kSplitKSerial && params.grid_tiled_shape.k() > 1) {
        
      // For subsequent threadblocks, the source matrix is held in the 'D' tensor.
      if (threadblock_tile_offset.k()) {
        iterator_C = iterator_D;
      }

      semaphore.wait(threadblock_tile_offset.k());

    }

    // Execute the epilogue operator to update the destination tensor.
    epilogue(output_op, iterator_D, accumulators, iterator_C); 
    
    //
    // Release the semaphore
    //

    if (kSplitKSerial && params.grid_tiled_shape.k() > 1) {
      
      int lock = 0;
      if (params.grid_tiled_shape.k() == threadblock_tile_offset.k() + 1) {

        // The final threadblock resets the semaphore for subsequent grids.
        lock = 0;
      }
      else {
        // Otherwise, the semaphore is incremented
        lock = threadblock_tile_offset.k() + 1;
      }

      semaphore.release(lock);
    }
  }
};

/////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace kernel
} // namespace gemm
} // namespace cutlass

