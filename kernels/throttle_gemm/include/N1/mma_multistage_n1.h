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
    \brief Template for a double-buffered threadblock-scoped GEMM kernel.
*/

// Fork of cutlass/gemm/threadblock/mma_multistage.h (CUTLASS, BSD-3-Clause, see header above).
// Changes for throttle_gemm (search for "throttle_gemm:"):
//   * second pair of SMEM write iterators built from a permuted thread id
//   * operator() takes a second pair of global iterators (same permuted thread id);
//     the prologue runs with the stock assignment, the main loop with the permuted one.
// Everything else (pipeline, ldmatrix/mma scheduling, wind-down) is unchanged.
#pragma once


#include "cutlass/aligned_buffer.h"
#include "cutlass/arch/memory.h"
#include "cutlass/array.h"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/matrix_shape.h"
#include "cutlass/numeric_types.h"

#include "cutlass/gemm/threadblock/mma_base.h"

/////////////////////////////////////////////////////////////////////////////////////////////////

#include <utility>
#include <type_traits>
#ifndef TG_BW_VARIANT
#define TG_BW_VARIANT 0
#endif
#ifndef TG_DELAY_WAIT
#define TG_DELAY_WAIT 1
#endif
namespace cutlass {
namespace gemm {
namespace threadblock {

/////////////////////////////////////////////////////////////////////////////////////////////////

/// Structure to compute the matrix product targeting CUDA cores and SIMT math
/// instructions.
template <
    /// Size of the Gemm problem - concept: gemm::GemmShape<>
    typename Shape_,
    /// Iterates over tiles of A operand in global memory
    //  (concept: ReadableTileIterator | ForwardTileIterator |
    //  MaskedTileIterator)
    typename IteratorA_,
    /// Iterates over tiles of A operand in shared memory
    /// (concept: WriteableTileIterator | RandomAccessTileIterator)
    typename SmemIteratorA_,
    /// Cache operation for operand A
    cutlass::arch::CacheOperation::Kind CacheOpA,
    /// Iterates over tiles of B operand in global memory
    //  (concept: ReadableTileIterator | ForwardTileIterator |
    //  MaskedTileIterator)
    typename IteratorB_,
    /// Iterates over tiles of B operand in shared memory
    /// (concept: WriteableTileIterator | RandomAccessTileIterator)
    typename SmemIteratorB_,
    /// Cache operation for operand B
    cutlass::arch::CacheOperation::Kind CacheOpB,
    /// Data type of accumulator matrix
    typename ElementC_,
    /// Data type of accumulator matrix
    typename LayoutC_,
    /// Policy describing tuning details (concept: MmaPolicy)
    typename Policy_,
    /// Number of stages,
    int Stages,
    /// Use zfill or predicate for out-of-bound cp.async
    SharedMemoryClearOption SharedMemoryClear = SharedMemoryClearOption::kNone,
    /// Used for partial specialization
    typename Enable = bool,
    /// throttle_gemm: compile-time stagger mode (see set_stagger); 0 = stock code path
    int StaggerMode = 0>
class MmaMultistageN1 : 
  public MmaBase<Shape_, Policy_, Stages> {
public:
  ///< Base class
  using Base = MmaBase<Shape_, Policy_, Stages>;
  ///< Size of the Gemm problem - concept: gemm::GemmShape<>
  using Shape = Shape_;
  ///< Iterates over tiles of A operand in global memory
  using IteratorA = IteratorA_;
  ///< Iterates over tiles of B operand in global memory
  using IteratorB = IteratorB_;
  ///< Data type of accumulator matrix
  using ElementC = ElementC_;
  ///< Layout of accumulator matrix
  using LayoutC = LayoutC_;
  ///< Policy describing tuning details
  using Policy = Policy_;

  using SmemIteratorA = SmemIteratorA_;
  using SmemIteratorB = SmemIteratorB_;

  static cutlass::arch::CacheOperation::Kind const kCacheOpA = CacheOpA;
  static cutlass::arch::CacheOperation::Kind const kCacheOpB = CacheOpB;

  //
  // Dependent types
  //

  /// Fragment of accumulator tile
  using FragmentC = typename Policy::Operator::FragmentC;

  /// Warp-level Mma
  using Operator = typename Policy::Operator;

  /// Minimum architecture is Sm80 to support cp.async
  using ArchTag = arch::Sm80;

  /// Complex transform on A operand
  static ComplexTransform const kTransformA = Operator::kTransformA;

  /// Complex transform on B operand
  static ComplexTransform const kTransformB = Operator::kTransformB;

  /// Internal structure exposed for introspection.
  struct Detail {

    /// Number of cp.async instructions to load one stage of operand A
    static int const AsyncCopyIterationsPerStageA =
        IteratorA::ThreadMap::Iterations::kCount;

    /// Number of cp.async instructions to load one stage of operand B
    static int const AsyncCopyIterationsPerStageB =
        IteratorB::ThreadMap::Iterations::kCount;

    /// Number of stages
    static int const kStages = Stages;

    /// Number of cp.async instructions to load on group of operand A
    static int const kAccessesPerGroupA =
        (AsyncCopyIterationsPerStageA + Base::kWarpGemmIterations - 1) / Base::kWarpGemmIterations;

    /// Number of cp.async instructions to load on group of operand B
    static int const kAccessesPerGroupB =
        (AsyncCopyIterationsPerStageB + Base::kWarpGemmIterations - 1) / Base::kWarpGemmIterations;

    // Optional staged-accumulation (e.g., tf32x3 kernels) for improved numerical
    // accuracy, where each mainloop iteration first accumulates into a temporary
    // set of freshly-cleared accumulators, which are subsequently added to the
    // final accumulator set.
    static bool const kStagedAccumulation = arch::detail::UseStagedAccumulation<Operator>::value;
  };

 private:


  // Structure encapsulating pipeline state live from one iteration to the next
  struct PipeState {

    using WarpLoadedFragmentA = typename Operator::FragmentA;
    using WarpLoadedFragmentB = typename Operator::FragmentB;
    using WarpTransformedFragmentA = typename Operator::TransformedFragmentA;
    using WarpTransformedFragmentB = typename Operator::TransformedFragmentB;

    /// Temporary accumulator to facilitate staged-accumulation
    FragmentC tmp_accum_;

    /// Pair of A fragments used to overlap shared memory loads and math instructions
    WarpLoadedFragmentA warp_loaded_frag_A_[2];
    WarpTransformedFragmentA warp_transformed_frag_A_[2];

    /// Pair of B fragments used to overlap shared memory loads and math instructions
    WarpLoadedFragmentB warp_loaded_frag_B_[2];
    WarpTransformedFragmentB warp_transformed_frag_B_[2];
  };


 private:

  //
  // Data members
  //

  /// Warp-level MMA operator
  Operator warp_mma_;

  /// Iterator to write threadblock-scoped tile of A operand to shared memory
  SmemIteratorA smem_iterator_A_;

  /// Iterator to write threadblock-scoped tile of B operand to shared memory
  SmemIteratorB smem_iterator_B_;

  /// throttle_gemm: StaggerMode = 100000 * bw_trace + mode
  ///                            + 10000 * s2r_spread
  static constexpr int kTgMode = StaggerMode % 10000;
  // S2R spread: the ldmatrix accesses of the next MMA step are issued between the mma.sync of
  // the current step, over kTgS2R / 8 of the step (0 = stock, all before the step)
  static constexpr int kTgS2R = (StaggerMode / 10000) % 10;
  static constexpr bool kTgBw = (StaggerMode / 100000) % 10 == 1;
  // SM phase: 1 = record time stamps (kernel start, end of k-blocks 16 and 48, main loop end),
  // 2 = record + per-CTA start delay of 0 .. 1 k-block, 3 = delay only
  static constexpr int kTgPh = (StaggerMode / 1000000) % 10;
  // Operand order and L2 priority (StaggerMode / 10000000): bit 0 = the parts of a stage are issued
  // B first, then A (B is the operand whose lines are touched for the first time, so it gets the
  // longest time to land); bit 1 = every A access is preceded by prefetch.global.L2::evict_last
  static constexpr int kTgOrd = (StaggerMode / 10000000) % 10;
  static constexpr bool kTgBFirst = (kTgOrd & 1) != 0;
  static constexpr bool kTgAPf = (kTgOrd & 2) != 0;
  // L2 eviction priority carried by the main-loop cp.async itself (StaggerMode / 100000000) =
  // a + 3 * b, a / b = 0 stock, 1 evict_first, 2 evict_last for operand A / B. Prologue copies stay stock.
  static constexpr int kTgHintA = ((StaggerMode / 100000000) % 10) % 3;
  static constexpr int kTgHintB = ((StaggerMode / 100000000) % 10) / 3;
  // ptxas (sm_120a) encodes a hinted LDGSTS wrongly when the shared address is "register + uniform
  // register" (illegal instruction at run time). XOR with threadIdx.z (always 0, but not uniform to the
  // assembler) forces the whole address into one register.
  template <int kBytes, int kHint> CUTLASS_DEVICE static void tg_cp_hint(void *dst, void const *src, bool pred) {
    static_assert(kBytes == 16, "hinted cp.async is written for 16 B accesses");
    unsigned d = cutlass::arch::cutlass_get_smem_pointer(dst) ^ threadIdx.z;
    unsigned long long pol;
    if (kHint == 1) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    else asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    int n = pred ? 16 : 0;   // zero fill instead of a per-thread branch around the copy
    asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::128B [%0], [%1], 16, %2, %3;" :: "r"(d), "l"(src), "r"(n), "l"(pol) : "memory");
  }
  // bit 2 = even modes commit at the stage boundary BEFORE part 0 of the new stage is issued. A commit
  // group is then exactly one stage (parts 0 .. N-1), and the wait at the boundary asks only for the
  // stage that is read next. Without it part 0 shares a group with parts 1 .. N-1 of the stage before
  // and has to land within 1 k-block instead of 2.
  static constexpr bool kTgCommitOrd = (kTgOrd & 4) != 0;
  unsigned long long tg_pht_[2] = {0, 0};   // arrival-time (bandwidth) trace build
  // the poll position is a template argument of the loop body (a position chosen at run time
  // made the kernel 2x slower); the steady-state loop cycles through kTgBwPos bodies
  static constexpr int kTgBwPos = 16;

  /// throttle_gemm: writers that use the permuted thread id (main loop only)
  SmemIteratorA smem_iterator_A_throttled_;
  SmemIteratorB smem_iterator_B_throttled_;

  /// throttle_gemm: time staggering of the main-loop G2S copies (see set_stagger)
  int tg_late_mask_ = 0;     // bit g: copy group g is issued after the last MMA step of the k-block
  // mode 5: two mbarriers (alternating by k-block) signal "early warps' copies have landed"
  unsigned tg_bar_ = 0;                  // SMEM address of the two 8-byte mbarriers
  int tg_iter_ = 0;                      // main-loop k-block index
  bool tg_no_load_ = false;              // diagnostic: main loop issues no cp.async (results invalid)
  bool tg_pending_ = false;              // late copies of the previous k-block not issued yet
  unsigned tg_hit_ = 0, tg_miss_ = 0;    // polls that found the early copies done / not done
  unsigned long long *tg_stats_ = nullptr;

  CUTLASS_DEVICE unsigned tg_bar(int it) const { return tg_bar_ + 8u * unsigned(it & 1); }
  CUTLASS_DEVICE void tg_arrive(int it) {
    // arrives on the mbarrier when all cp.async issued so far by this thread have completed
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(tg_bar(it)) : "memory");
  }
  CUTLASS_DEVICE bool tg_test(int it) {
    unsigned ok;
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                 : "=r"(ok) : "r"(tg_bar(it)), "r"(unsigned(it >> 1) & 1u) : "memory");
    return ok != 0;
  }
  CUTLASS_DEVICE void tg_wait(int it) {
    unsigned ok = 0;
    while (!ok) {
      asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                   : "=r"(ok) : "r"(tg_bar(it)), "r"(unsigned(it >> 1) & 1u) : "memory");
    }
  }

  // Split modes: kTgMode = 1000 + 100 * trace + 10 * e_even + e_odd. Every thread issues
  // its first e copies of a k-block (of AsyncCopyIterationsPerStageA + B, 6 for 128x256x32)
  // right after the first MMA step and the rest after the last one; e differs between even
  // and odd warps so that the early share of the CTA is (e_even + e_odd) / 12.
  static constexpr bool kTgSplit = kTgMode >= 1000 && kTgMode < 2000;
  static constexpr bool kTgTrace = kTgSplit && ((kTgMode / 100) % 10) == 1;
  // Even modes: kTgMode = 2000 + 100 * trace + N. The copies of a k-block are cut into N
  // equal parts that are issued at N equally spaced points of the k-block's MMA stream (between
  // individual mma.sync instructions), starting at the stock issue point.
  // kTgMode = 3000 + 100 * S + N: same, but the N points are squeezed into the first S / 8
  // of the k-block after the stock issue point (S = 8 is the 20NN layout), so the last copy
  // goes out earlier and has more time to land.
  static constexpr int kTgEven = (kTgMode >= 2000 && kTgMode < 7000) ? kTgMode % 100 : 0;
  // 5XNN: the N parts of one stage are spread evenly over (8 + X) / 8 k-blocks from the stock
  // issue point (deadline: 2 k-blocks), so two or three stages are being filled at a time
  static constexpr int kTgStretch = (kTgMode >= 5000 && kTgMode < 7000) ? (kTgMode / 100) % 10 : 0;
  // kTgStr: stretch mechanism (two iterator sets, per-stage mbarrier); 5XNN with X = 0 keeps the
  // commit-group path of 20NN. kTgDeep (6XNN): a stage is opened into the SMEM slot that was read
  // last (k-block i + 4 at the issue point of k-block i), so it has 3 k-blocks until it is due.
  static constexpr bool kTgDeep = kTgMode >= 6000 && kTgMode < 7000;
  static constexpr bool kTgStr = kTgStretch > 0 || kTgDeep;
  // 4DNN: even N-way over the whole k-block, the stage boundary (and so every issue point)
  // moved D/8 k-block later than the stock issue point; the completion deadline stays
  static constexpr int kTgDelay = (kTgMode >= 4000 && kTgMode < 5000) ? (kTgMode / 100) % 10 : 0;
  static constexpr bool kTgWrap = kTgDelay * int(Base::kWarpGemmIterations) >= 8;   // boundary falls into the next k-block
  static constexpr int kTgSpan = (kTgMode >= 3000 && kTgMode < 4000) ? (kTgMode / 100) % 10 : 8;
  static constexpr bool kTgCommitFirst = kTgCommitOrd && kTgEven > 0 && kTgDelay == 0 && !kTgStr;
  static constexpr int kTgTotal = Detail::AsyncCopyIterationsPerStageA + Detail::AsyncCopyIterationsPerStageB;
  // N <= 6: every thread cuts its copies into N parts, all warps issue at the same points.
  // N = 12, 24, 48: 6 parts per thread and N / 6 warp phases (warp_idx % phases) that are shifted
  // against each other, so the CTA issues at N equally spaced points.
  static constexpr int kTgParts = kTgEven > kTgTotal ? kTgTotal : (kTgEven > 0 ? kTgEven : 1);
  static constexpr int kTgPhases = kTgEven > kTgTotal ? kTgEven / kTgTotal : 1;
  int tg_phase_ = 0;                     // warp phase of this thread
  static constexpr bool kTgTraceE = kTgEven > 0 && kTgMode < 3000 && ((kTgMode / 100) % 10) == 1;
  static constexpr int tg_min(int a, int b) { return a < b ? a : b; }
  // early accesses (all, A, B) of even (index 0) and odd (index 1) warps: compile-time constants,
  // so that each parity gets its own fully unrolled copy sequence
  static constexpr int kTgE0 = tg_min((kTgMode / 10) % 10, kTgTotal), kTgE1 = tg_min(kTgMode % 10, kTgTotal);
  static constexpr int kTgEA0 = (kTgE0 * Detail::AsyncCopyIterationsPerStageA + kTgTotal / 2) / kTgTotal;
  static constexpr int kTgEA1 = (kTgE1 * Detail::AsyncCopyIterationsPerStageA + kTgTotal / 2) / kTgTotal;
  static constexpr int kTgEB0 = kTgE0 - kTgEA0, kTgEB1 = kTgE1 - kTgEA1;
  bool tg_odd_ = false;                  // this thread's warp parity

  CUTLASS_DEVICE void tg_copy_early(IteratorA &iterator_A, IteratorB &iterator_B) {
    // same split for both parities: no branch at all (keeps the loop as tight as stock)
    if (kTgE0 != kTgE1 && tg_odd_) tg_copy_range(iterator_A, iterator_B, 0, kTgEA1, 0, kTgEB1);
    else tg_copy_range(iterator_A, iterator_B, 0, kTgEA0, 0, kTgEB0);
  }
  CUTLASS_DEVICE void tg_copy_late(IteratorA &iterator_A, IteratorB &iterator_B) {
    if (kTgE0 != kTgE1 && tg_odd_) tg_copy_range(iterator_A, iterator_B, kTgEA1, Detail::AsyncCopyIterationsPerStageA, kTgEB1, Detail::AsyncCopyIterationsPerStageB);
    else tg_copy_range(iterator_A, iterator_B, kTgEA0, Detail::AsyncCopyIterationsPerStageA, kTgEB0, Detail::AsyncCopyIterationsPerStageB);
  }
  // trace build: timestamps (%clock64) and completion polls, see tg_trace_* below
  //   [0] k-blocks, [1] sum period, [2] sum offset of the early issue, [3] of the late issue
  //   [4+j] early group found complete at poll j, [8+j] polls; [12+j], [16+j] same for late
  unsigned long long tg_s_[20];
  unsigned long long tg_t0_ = 0;
  int tg_real_ = 0;                      // main-loop iterations that really load

  CUTLASS_DEVICE static unsigned long long tg_clock() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t));
    return t;
  }
  // barrier of copy group g (0 early, 1 late) issued in k-block `it`; reused every 4 k-blocks
  CUTLASS_DEVICE unsigned tg_tbar(int g, int it) const { return tg_bar_ + 8u * unsigned(g * 4 + (it & 3)); }
  CUTLASS_DEVICE void tg_trace_arrive(int g, int it) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(tg_tbar(g, it)) : "memory");
  }
  CUTLASS_DEVICE void tg_trace_poll(int g, int it, int j) {
    if (it < 0 || it >= tg_real_) return;
    unsigned ok;
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                 : "=r"(ok) : "r"(tg_tbar(g, it)), "r"(unsigned(it >> 2) & 1u) : "memory");
    tg_s_[4 + g * 8 + j] += ok;
    tg_s_[8 + g * 8 + j] += 1;
  }

  /// throttle_gemm: issue A accesses [a0, a1) and B accesses [b0, b1) of the current stage
  CUTLASS_DEVICE
  void tg_copy_range(IteratorA &iterator_A, IteratorB &iterator_B, int a0, int a1, int b0, int b1) {
    tg_copy_range_on(iterator_A, iterator_B, this->smem_iterator_A_, this->smem_iterator_B_, a0, a1, b0, b1);
  }
  CUTLASS_DEVICE
  void tg_copy_seq_on(IteratorA &iterator_A, IteratorB &iterator_B, SmemIteratorA &sm_A, SmemIteratorB &sm_B,
                      int q0, int q1) {
    int const pa = Detail::AsyncCopyIterationsPerStageA, pb = Detail::AsyncCopyIterationsPerStageB;
    if (kTgBFirst)
      tg_copy_range_on(iterator_A, iterator_B, sm_A, sm_B, q0 > pb ? q0 - pb : 0, q1 > pb ? q1 - pb : 0,
                       q0 < pb ? q0 : pb, q1 < pb ? q1 : pb);
    else
    tg_copy_range_on(iterator_A, iterator_B, sm_A, sm_B, q0 < pa ? q0 : pa, q1 < pa ? q1 : pa,
                     q0 > pa ? q0 - pa : 0, q1 > pa ? q1 - pa : 0);
  }
  CUTLASS_DEVICE
  void tg_copy_range_on(IteratorA &iterator_A, IteratorB &iterator_B, SmemIteratorA &sm_A, SmemIteratorB &sm_B,
                        int a0, int a1, int b0, int b1) {
    iterator_A.set_iteration_index(a0 * IteratorA::kAccessesPerVector);
    sm_A.set_iteration_index(a0);
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < Detail::AsyncCopyIterationsPerStageA; ++j) {
      if (j >= a0 && j < a1) {
        typename IteratorA::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorA::AccessType *>(sm_A.get());
        int const kSrcBytes = sizeof_bits<typename IteratorA::Element>::value *
                              IteratorA::ThreadMap::kElementsPerAccess / IteratorA::kAccessesPerVector / 8;
        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorA::kAccessesPerVector; ++v) {
          if (kTgAPf && iterator_A.valid())
            asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(iterator_A.get()) : "memory");
          if (kTgHintA) tg_cp_hint<kSrcBytes, kTgHintA>(dst_ptr + v, iterator_A.get(), iterator_A.valid());
          else
          cutlass::arch::cp_async<kSrcBytes, kCacheOpA>(dst_ptr + v, iterator_A.get(), iterator_A.valid());
          ++iterator_A;
        }
        ++sm_A;
      }
    }
    iterator_B.set_iteration_index(b0 * IteratorB::kAccessesPerVector);
    sm_B.set_iteration_index(b0);
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < Detail::AsyncCopyIterationsPerStageB; ++j) {
      if (j >= b0 && j < b1) {
        typename IteratorB::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorB::AccessType *>(sm_B.get());
        int const kSrcBytes = sizeof_bits<typename IteratorB::Element>::value *
                              IteratorB::ThreadMap::kElementsPerAccess / IteratorB::kAccessesPerVector / 8;
        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorB::kAccessesPerVector; ++v) {
          if (kTgHintB) tg_cp_hint<kSrcBytes, kTgHintB>(dst_ptr + v, iterator_B.get(), iterator_B.valid());
          else
          cutlass::arch::cp_async<kSrcBytes, kCacheOpB>(dst_ptr + v, iterator_B.get(), iterator_B.valid());
          ++iterator_B;
        }
        ++sm_B;
      }
    }
  }

  /// throttle_gemm: issue accesses [q0, q1) of the stage, counted A first and then B. The
  /// indices are compile-time constants at every call site, so the addresses fold like in the
  /// stock copy; the parts of a stage must be issued in order (the iterators carry the row).
  CUTLASS_DEVICE
  void tg_copy_seq(IteratorA &iterator_A, IteratorB &iterator_B, int q0, int q1) {
    tg_copy_seq_on(iterator_A, iterator_B, this->smem_iterator_A_, this->smem_iterator_B_, q0, q1);
  }

  /// throttle_gemm, bandwidth trace: one mbarrier (count 32) per warp, copy part and stage
  /// (mod 4). Every thread arrives after issuing a part, so the barrier completes when that
  /// part of the warp has landed. Lane 0 of each warp samples all barriers of the last three
  /// stages at one mma.sync position per k-block; the position rotates over the k-block.
  /// stats layout: hits[(warp*3+age)*6+part][pos] at 0, polls[warp*3+age][pos] at 9216,
  /// ticks since the stock issue point [pos] at 10752, their count at 10816, period at 10880/1.
  int tg_warp_ = 0, tg_pos_ = 0;
  bool tg_lane0_ = false;
  CUTLASS_DEVICE unsigned tg_bwbar(int part, int st) const {
    return tg_bar_ + 64u + 8u * unsigned((tg_warp_ * 6 + part) * 4 + (st & 3));
  }
  CUTLASS_DEVICE void tg_bw_arrive(int part, int st) {
    if (kTgBw && TG_BW_VARIANT != 3) asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(tg_bwbar(part, st)) : "memory");
  }
  /// record buffer: 128 u64 per (CTA, warp): slot k-block index (< 64) = ticks since the stock
  /// issue point << 32 | polled ages << 24 | position << 18 | landed bits (age * 6 + part);
  /// slot 64 = last k-block period in ticks. Plain stores, no atomics.
  CUTLASS_DEVICE unsigned long long *tg_bw_rec() const {
    return tg_stats_ + (size_t(blockIdx.x + blockIdx.y * gridDim.x) * 8 + tg_warp_) * 128;
  }
  CUTLASS_DEVICE void tg_bw_mark() {
    if (kTgBw && tg_stats_ != nullptr) {
      unsigned long long const now = tg_clock();
      tg_bw_rec()[tg_lane0_ && tg_iter_ > 0 ? 64 : 126] = now - tg_t0_;
      tg_t0_ = now;
    }
  }
  /// One barrier test per k-block: (age, part) rotates like the position does.
  /// record = ticks since the stock issue point << 32 | 1 << 31 | position << 18 | age << 8 | part << 4 | landed
  int tg_q_ = 0;
  CUTLASS_DEVICE void tg_bw_poll(int s) {
    // executed by all lanes (no divergence inside the warp); only lane 0 writes the record slot
    if (tg_stats_ == nullptr || tg_iter_ >= 64) return;
    int const q = tg_q_ % (3 * kTgParts);
    int const a = q / kTgParts, p2 = q % kTgParts;
    int const st = tg_iter_ - a;
    if (st < 0 || st >= tg_real_) return;
    unsigned long long const now = tg_clock();
    unsigned ok;
    asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                 : "=r"(ok) : "r"(tg_bwbar(p2, st)), "r"(unsigned(st >> 2) & 1u) : "memory");
    tg_bw_rec()[tg_lane0_ ? tg_iter_ : 127] = ((now - tg_t0_) << 32) | (1ull << 31) | (unsigned long long)(s) << 18 |
                            (unsigned long long)(a << 8 | p2 << 4) | ok;
  }

  /// throttle_gemm, stretch modes: one set of write iterators; even and odd stages use
  /// different sets, so a stage can still be filled after the next one was opened.
  struct TgSet {
    IteratorA &gA; IteratorB &gB; SmemIteratorA &sA; SmemIteratorB &sB; int &idx;
  };
  CUTLASS_DEVICE void tg_set_advance2(TgSet &t) {
    t.gA.add_tile_offset({0, 2});
    t.gB.add_tile_offset({2, 0});
    t.idx += 2;
    if (t.idx >= Base::kStages) {
      t.idx -= Base::kStages;
      t.sA.add_tile_offset({0, 2 - Base::kStages});
      t.sB.add_tile_offset({2 - Base::kStages, 0});
    } else {
      t.sA.add_tile_offset({0, 2});
      t.sB.add_tile_offset({2, 0});
    }
  }
  CUTLASS_DEVICE void tg_sarrive(int it) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(tg_tbar(0, it)) : "memory");
  }
  CUTLASS_DEVICE void tg_swait(int it) {
    unsigned ok = 0;
    while (!ok) {
      asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                   : "=r"(ok) : "r"(tg_tbar(0, it)), "r"(unsigned(it >> 2) & 1u) : "memory");
    }
  }
  /// C: set of the stage opened in this k-block (before the stock issue point it still holds
  /// the stage opened two k-blocks ago); O: set of the stage opened one k-block ago.
  /// kStart: 2 first k-block, 1 second k-block, 0 steady state.
  template <int kStart, int kPhase, int kPos, typename FragC, typename FragA, typename FragB, typename LA, typename LB>
  CUTLASS_DEVICE
  void tg_warp_mma_stretch(FragC &D, FragA const &A, FragB const &B, int warp_mma_k, TgSet &C, TgSet &O,
                           LA &nA, LB &nB) {
    using Arch = typename Operator::ArchMmaOperator;
    using It = typename Operator::MmaIterations;
    typename Arch::FragmentA const *ptr_A = reinterpret_cast<typename Arch::FragmentA const *>(&A);
    typename Arch::FragmentB const *ptr_B = reinterpret_cast<typename Arch::FragmentB const *>(&B);
    typename Arch::FragmentC *ptr_D = reinterpret_cast<typename Arch::FragmentC *>(&D);
    int const per_step = It::kRow * It::kColumn;
    int const total = per_step * Base::kWarpGemmIterations;
    int const first = per_step * (Base::kWarpGemmIterations - 1);
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < per_step; ++i) {
      int const h = warp_mma_k * per_step + i;
      tg_s2r_hook(i, per_step, nA, nB);
      if (kTgBw && kPos >= 0 && h == kPos * (total / kTgBwPos)) tg_bw_poll(h);
      CUTLASS_PRAGMA_UNROLL
      for (int part = 0; part < kTgParts; ++part) {
        int const off = (part * kTgPhases + kPhase) * total * (8 + kTgStretch) / (kTgParts * kTgPhases * 8);
        int const q0 = part * kTgTotal / kTgParts, q1 = (part + 1) * kTgTotal / kTgParts;
        bool const last = part == kTgParts - 1;
        if (h >= first && off != 0 && off == h - first) {
          tg_copy_seq_on(C.gA, C.gB, C.sA, C.sB, q0, q1);
          tg_bw_arrive(part, tg_iter_);
          if (last) tg_sarrive(tg_iter_);
        }
        if (kStart <= 1 && off == h - first + total) {
          tg_copy_seq_on(O.gA, O.gB, O.sA, O.sB, q0, q1);
          tg_bw_arrive(part, tg_iter_ - 1);
          if (last) tg_sarrive(tg_iter_ - 1);
        }
        if (kStart == 0 && h < first && off == h - first + 2 * total) {
          tg_copy_seq_on(C.gA, C.gB, C.sA, C.sB, q0, q1);
          tg_bw_arrive(part, tg_iter_ - 2);
          if (last) tg_sarrive(tg_iter_ - 2);
        }
      }
      int m, n;
      if (Operator::kVerticalVisit) {
        n = i / It::kRow;
        int const mm = i % It::kRow;
        m = (n % 2) ? (It::kRow - 1 - mm) : mm;
      } else {
        m = i / It::kColumn;
        int const nn = i % It::kColumn;
        n = (m % 2) ? (It::kColumn - 1 - nn) : nn;
      }
      warp_mma_.mma(ptr_D[m + n * It::kRow], ptr_A[m], ptr_B[n], ptr_D[m + n * It::kRow]);
    }
  }

  /// throttle_gemm: one ldmatrix access of a warp tile iterator (the body of its load loop)
  template <typename WIt, typename Frag>
  CUTLASS_DEVICE static void tg_ldsm_one(WIt const &w, Frag &frag, int s) {
    using B = typename std::remove_cv<decltype(w.iterator_)>::type;
    using Pol = typename B::Policy;
    static_assert(Pol::LdsmIterations::kContiguous == 1, "unexpected ldmatrix arrangement");
    auto const &b = w.iterator_;
    Array<unsigned, Pol::LdsmShape::kCount> *fetch_ptr =
        reinterpret_cast<Array<unsigned, Pol::LdsmShape::kCount> *>(&frag);
    typename B::AccessType const *src =
        b.pointer_ + Pol::LdsmShape::kContiguous * 0 +
        Pol::kLdsmOpInner / B::Layout::kFactor * Pol::LdsmShape::kStrided * s * b.stride_;
    char const *ptr = reinterpret_cast<char const *>(src) + b.byte_offset_;
    cutlass::arch::ldsm<layout::RowMajor, Pol::LdsmShape::kCount>(fetch_ptr[s], ptr);
  }
  /// S2R spread: accesses of the next step's fragments placed before mma.sync i of this step
  template <typename LA, typename LB>
  CUTLASS_DEVICE void tg_s2r_hook(int i, int per_step, LA &nA, LB &nB) {
    if (kTgS2R == 0) return;
    using PA = typename std::remove_cv<decltype(this->warp_tile_iterator_A_.iterator_)>::type::Policy;
    using PB = typename std::remove_cv<decltype(this->warp_tile_iterator_B_.iterator_)>::type::Policy;
    int const na = PA::LdsmIterations::kStrided, nb = PB::LdsmIterations::kStrided;
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < na + nb; ++j) {
      if (i == j * per_step * kTgS2R / (8 * (na + nb))) {
        // A and B alternate
        if (j % 2 == 0 && j / 2 < na) tg_ldsm_one(this->warp_tile_iterator_A_, nA, j / 2);
        else if (j % 2 == 1 && j / 2 < nb) tg_ldsm_one(this->warp_tile_iterator_B_, nB, j / 2);
        else if (j / 2 < na) tg_ldsm_one(this->warp_tile_iterator_A_, nA, j / 2);
        else tg_ldsm_one(this->warp_tile_iterator_B_, nB, j / 2);
      }
    }
  }

  /// throttle_gemm: the warp-level MMA of CUTLASS (MmaTensorOp::operator()) with the copy
  /// parts 1 .. N-1 of the even modes issued between mma.sync instructions. `warp_mma_k` is
  /// the MMA step; positions count mma.sync instructions over the whole k-block.
  /// kFirst: first main-loop iteration, where no stage is open before the stock issue point.
  template <int kStart, int kPhase, int kPos, typename FragC, typename FragA, typename FragB, typename LA, typename LB>
  CUTLASS_DEVICE
  void tg_warp_mma_even(FragC &D, FragA const &A, FragB const &B, int warp_mma_k,
                        IteratorA &iterator_A, IteratorB &iterator_B, int gemm_k_iterations,
                        LA &nA, LB &nB) {
    using Arch = typename Operator::ArchMmaOperator;
    using It = typename Operator::MmaIterations;
    typename Arch::FragmentA const *ptr_A = reinterpret_cast<typename Arch::FragmentA const *>(&A);
    typename Arch::FragmentB const *ptr_B = reinterpret_cast<typename Arch::FragmentB const *>(&B);
    typename Arch::FragmentC *ptr_D = reinterpret_cast<typename Arch::FragmentC *>(&D);
    int const per_step = It::kRow * It::kColumn;
    int const total = per_step * Base::kWarpGemmIterations;
    int const first = per_step * (Base::kWarpGemmIterations - 1);   // stock issue point
    int const base = (first + kTgDelay * total / 8) % total;        // stage boundary
    // kStart: 0 steady state, 1 first k-block with an open stage, 2 nothing issued yet
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < per_step; ++i) {
      int const h = warp_mma_k * per_step + i;
      tg_s2r_hook(i, per_step, nA, nB);
      if (kTgBw && kPos >= 0 && h == kPos * (total / kTgBwPos)) tg_bw_poll(h);
      if (kTgDelay > 0 && h == base && kStart < 2) {
        if (kStart == 0) {
          cutlass::arch::cp_async_fence();          // closes the stage's commit group
          advance_smem_write_stage(iterator_A, iterator_B);
          iterator_A.clear_mask(gemm_k_iterations < 0);
          iterator_B.clear_mask(gemm_k_iterations < 0);
        }
        if (kPhase == 0) tg_copy_seq(iterator_A, iterator_B, 0, kTgTotal / kTgParts);
      }
      CUTLASS_PRAGMA_UNROLL
      for (int part = (kPhase == 0 ? 1 : 0); part < kTgParts; ++part) {
        if (h == (base + (part * kTgPhases + kPhase) * total * kTgSpan / (kTgParts * kTgPhases * 8)) % total) {
          // parts placed before the stock issue point belong to the stage opened one k-block ago
          if (kStart == 0 || (kStart == 1 && h >= base)) {
            tg_copy_seq(iterator_A, iterator_B, part * kTgTotal / kTgParts, (part + 1) * kTgTotal / kTgParts);
            tg_bw_arrive(part, h >= base ? tg_iter_ : tg_iter_ - 1);
            if (kTgTraceE && part == kTgParts - 1) tg_trace_arrive(0, h >= base ? tg_iter_ : tg_iter_ - 1);
          }
        }
      }
      int m, n;
      if (Operator::kVerticalVisit) {
        n = i / It::kRow;
        int const mm = i % It::kRow;
        m = (n % 2) ? (It::kRow - 1 - mm) : mm;
      } else {
        m = i / It::kColumn;
        int const nn = i % It::kColumn;
        n = (m % 2) ? (It::kColumn - 1 - nn) : nn;
      }
      warp_mma_.mma(ptr_D[m + n * It::kRow], ptr_A[m], ptr_B[n], ptr_D[m + n * It::kRow]);
    }
  }

  static constexpr bool tg_block_ = kTgMode == 4;   // early warps wait for completion first
  CUTLASS_DEVICE int tg_late() const {
    if (kTgMode == 0) return 0;
    if (kTgEven > 0) return 1;
    if (kTgSplit && kTgE0 == kTgE1) return kTgE0 < kTgTotal ? 1 : 0;   // compile-time constant
    return tg_late_mask_;
  }

  /// Shared memory write stage index
  int smem_write_stage_idx_;

  /// Shared memory read stage index
  int smem_read_stage_idx_;


public:

  /// Construct from tensor references
  CUTLASS_DEVICE
  MmaMultistageN1(
      ///< Shared storage needed for internal use by threadblock-scoped GEMM
      typename Base::SharedStorage &shared_storage,
      ///< ID within the threadblock
      int thread_idx,
      ///< throttle_gemm: thread id used for the main-loop G2S assignment
      int thread_idx_throttled,
      ///< throttle_gemm: the same for operand B (A and B can be permuted separately)
      int thread_idx_throttled_B,
      ///< ID of warp
      int warp_idx,
      ///< ID of each thread within a warp
      int lane_idx
    ):
      Base(shared_storage, thread_idx, warp_idx, lane_idx),
      smem_iterator_A_(shared_storage.operand_A_ref(), thread_idx),
      smem_iterator_B_(shared_storage.operand_B_ref(), thread_idx),
      smem_iterator_A_throttled_(shared_storage.operand_A_ref(), thread_idx_throttled),
      smem_iterator_B_throttled_(shared_storage.operand_B_ref(), thread_idx_throttled_B),
      smem_write_stage_idx_(0),
      smem_read_stage_idx_(0)
  {
    // Compute warp location within threadblock tile by mapping the warp_id to
    // three coordinates:
    //   _m: the warp's position within the threadblock along the M dimension
    //   _n: the warp's position within the threadblock along the N dimension
    //   _k: the warp's position within the threadblock along the K dimension

    int warp_idx_mn = warp_idx % (Base::WarpCount::kM * Base::WarpCount::kN);
    int warp_idx_k = warp_idx / (Base::WarpCount::kM * Base::WarpCount::kN);

    int warp_idx_m = warp_idx_mn % Base::WarpCount::kM;
    int warp_idx_n = warp_idx_mn / Base::WarpCount::kM;

    // Add per-warp offsets in units of warp-level tiles
    this->warp_tile_iterator_A_.add_tile_offset(
        {warp_idx_m, Base::kWarpGemmIterations * warp_idx_k});
    this->warp_tile_iterator_B_.add_tile_offset(
        {Base::kWarpGemmIterations * warp_idx_k, warp_idx_n});
  }

  /// throttle_gemm diagnostic: predicate off every main-loop cp.async. The instruction stream
  /// and its placement stay, the memory traffic of the main loop disappears.
  CUTLASS_DEVICE void set_no_load(bool v) { tg_no_load_ = v; }

  /// throttle_gemm, SM stagger: clock64 ticks this CTA idles between the prologue and the
  /// main loop (the prologue of every CTA starts at once, the MMA loops start group by group)
  unsigned long long tg_sm_delay_ = 0;
  CUTLASS_DEVICE void set_sm_delay(unsigned long long ticks) { tg_sm_delay_ = ticks; }
  // N1, phase code 6 (every wave aligned): after the prologue every CTA waits for the next multiple of
  // tg_wave_grid_ ns of %globaltimer before it enters the main loop. With a grid period above the CTA time
  // all SMs start every CTA at the same instant, so the k-block phases stay aligned in every wave.
  // phase code 9: tg_wave_scatter_ clock64 ticks more after the grid instant (set per CTA by the kernel)
  // tg_wave_min_: no release before this %globaltimer value (wave 0, see gemm_kernel_n1.h)
  unsigned long long tg_wave_grid_ = 0, tg_wave_start_ = 0, tg_wave_scatter_ = 0, tg_wave_min_ = 0;
  CUTLASS_DEVICE void set_wave_grid(unsigned long long ns, unsigned long long scatter_ticks, unsigned long long min_release) {
    tg_wave_grid_ = ns; tg_wave_scatter_ = scatter_ticks; tg_wave_min_ = min_release;
  }
  CUTLASS_DEVICE unsigned long long tg_wave_start() const { return tg_wave_start_; }

  /// throttle_gemm: choose when this thread issues the cp.async of a k-block.
  ///   0 stock: every warp issues everything right after the first MMA step
  ///   1 upper half of the warps issues after the last MMA step (half a k-block later)
  ///   2 odd warps issue after the last MMA step
  ///   3 every warp: first copy group early, second copy group late
  ///   4 blocking: lower half issues early and waits for completion, then (after the CTA
  ///     barrier) the upper half issues
  ///   5 completion-chained, non-blocking: the lower half issues early and signals completion
  ///     through an mbarrier; the upper half polls it after the last MMA step and issues if the
  ///     early copies have landed, otherwise it waits for them at the next k-block
  static constexpr int kTgPhase = kTgPh;
  CUTLASS_DEVICE
  unsigned long long tg_ph_time(int i) const { return tg_pht_[i]; }
  CUTLASS_DEVICE
  void set_stagger(int warp_idx, int thread_idx, void *extra_smem, unsigned long long *stats) {
    int const mode = kTgMode;
    if (mode == 5) {
      int const half_threads = (Base::WarpCount::kM * Base::WarpCount::kN * Base::WarpCount::kK) / 2 * 32;
      tg_bar_ = static_cast<unsigned>(__cvta_generic_to_shared(extra_smem));
      tg_stats_ = stats;
      if (thread_idx == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(tg_bar_), "r"(half_threads) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(tg_bar_ + 8u), "r"(half_threads) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      }
      __syncthreads();
    }
    int const half = (Base::WarpCount::kM * Base::WarpCount::kN * Base::WarpCount::kK) / 2;
    int const all = (1 << Base::kWarpGemmIterations) - 1;
    if (kTgEven > 0) {
      tg_phase_ = warp_idx % kTgPhases;
      if (kTgBw) {
        tg_bar_ = static_cast<unsigned>(__cvta_generic_to_shared(extra_smem));
        tg_stats_ = stats;
        tg_warp_ = warp_idx;
        tg_lane0_ = (thread_idx & 31) == 0;
        tg_pos_ = (int(blockIdx.x + blockIdx.y * gridDim.x) * 13 + warp_idx * 8 + 5) & 63;
        tg_q_ = int(blockIdx.x + blockIdx.y * gridDim.x) * 5 + warp_idx;
        if (thread_idx == 0) {
          for (unsigned i = 0; i < 192; ++i)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(tg_bar_ + 64u + 8u * i), "r"(32) : "memory");
          asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncthreads();
      }
      if (kTgStr) {
        tg_bar_ = static_cast<unsigned>(__cvta_generic_to_shared(extra_smem));
        if (thread_idx == 0) {
          int const threads = Base::WarpCount::kM * Base::WarpCount::kN * Base::WarpCount::kK * 32;
          for (unsigned i = 0; i < 4; ++i)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(tg_bar_ + 8u * i), "r"(threads) : "memory");
          asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncthreads();
      }
      if (kTgTraceE) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < 20; ++i) tg_s_[i] = 0;
        tg_bar_ = static_cast<unsigned>(__cvta_generic_to_shared(extra_smem));
        tg_stats_ = stats;
        if (thread_idx == 0) {
          int const threads = Base::WarpCount::kM * Base::WarpCount::kN * Base::WarpCount::kK * 32;
          for (unsigned i = 0; i < 8; ++i)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(tg_bar_ + 8u * i), "r"(threads) : "memory");
          asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncthreads();
      }
      return;
    }
    if (kTgSplit) {
      tg_odd_ = (warp_idx & 1) != 0;
      tg_late_mask_ = (tg_odd_ ? kTgE1 : kTgE0) < kTgTotal ? 1 : 0;
      if (kTgTrace) {
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < 20; ++i) tg_s_[i] = 0;
        tg_bar_ = static_cast<unsigned>(__cvta_generic_to_shared(extra_smem));
        tg_stats_ = stats;
        if (thread_idx == 0) {
          int const threads = Base::WarpCount::kM * Base::WarpCount::kN * Base::WarpCount::kK * 32;
          for (unsigned i = 0; i < 8; ++i)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(tg_bar_ + 8u * i), "r"(threads) : "memory");
          asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncthreads();
      }
      return;
    }
    if (mode == 1 || mode == 4 || mode == 5) tg_late_mask_ = warp_idx >= half ? all : 0;
    else if (mode == 2) tg_late_mask_ = (warp_idx & 1) ? all : 0;
    else if (mode == 3) tg_late_mask_ = all & ~1;
  }

  /// throttle_gemm: issue the copy groups selected by `mask`
  CUTLASS_DEVICE
  void tg_copy_groups(IteratorA &iterator_A, IteratorB &iterator_B, int mask) {
    CUTLASS_PRAGMA_UNROLL
    for (int g = 0; g < Base::kWarpGemmIterations; ++g) {
      if (mask & (1 << g)) {
        copy_tiles_and_advance(iterator_A, iterator_B,
                               g * Detail::kAccessesPerGroupA, g * Detail::kAccessesPerGroupB);
      }
    }
  }

  /// Advance shared memory read-iterators to the next stage
  CUTLASS_DEVICE
  void advance_smem_read_stage()
  {
    ++smem_read_stage_idx_;

    if (smem_read_stage_idx_ == Base::kStages) {
      // Wrap back around to the 'start' of the circular buffer in shared memory
      this->warp_tile_iterator_A_.add_tile_offset({0, -Base::kStages * Policy::kPartitionsK * Base::kWarpGemmIterations});
      this->warp_tile_iterator_B_.add_tile_offset({-Base::kStages * Policy::kPartitionsK * Base::kWarpGemmIterations, 0});
      smem_read_stage_idx_ = 0;
    }
  }

  /// Advance global memory read-iterators and shared memory write-iterators to the stage
  CUTLASS_DEVICE
  void advance_smem_write_stage(
    IteratorA &iterator_A,
    IteratorB &iterator_B)
  {
    // Advance global iterators
    iterator_A.add_tile_offset({0, 1});
    iterator_B.add_tile_offset({1, 0});

    // Advance shared iterators
    smem_iterator_A_.add_tile_offset({0, 1});
    smem_iterator_B_.add_tile_offset({1, 0});

    // Increment shared memory write stage index
    ++smem_write_stage_idx_;

    if (smem_write_stage_idx_ == Base::kStages) {
      // Wrap back around to the 'start' of the circular buffer in shared memory
      smem_iterator_A_.add_tile_offset({0, -Base::kStages});
      smem_iterator_B_.add_tile_offset({-Base::kStages, 0});
      smem_write_stage_idx_ = 0;
    }
  }

  CUTLASS_DEVICE
  void copy_tiles_and_advance(IteratorA &iterator_A, IteratorB &iterator_B,
                              int group_start_A = 0, int group_start_B = 0) {
    iterator_A.set_iteration_index(group_start_A *
                                   IteratorA::kAccessesPerVector);
    this->smem_iterator_A_.set_iteration_index(group_start_A);

    // Async Copy for operand A
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < Detail::kAccessesPerGroupA; ++j) {
      if (group_start_A + j < Detail::AsyncCopyIterationsPerStageA) {
        typename IteratorA::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorA::AccessType *>(
                this->smem_iterator_A_.get());

        int const kSrcBytes = sizeof_bits<typename IteratorA::Element>::value *
                              IteratorA::ThreadMap::kElementsPerAccess /
                              IteratorA::kAccessesPerVector / 8;

        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorA::kAccessesPerVector; ++v) {
          auto gmem_ptr = iterator_A.get();

          if (SharedMemoryClear == SharedMemoryClearOption::kZfill) {
            cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpA>(
                dst_ptr + v, gmem_ptr, iterator_A.valid());
          } else {
            cutlass::arch::cp_async<kSrcBytes, kCacheOpA>(
                dst_ptr + v, gmem_ptr, iterator_A.valid());
          }

          ++iterator_A;
        }

        ++this->smem_iterator_A_;
      }
    }

    iterator_B.set_iteration_index(group_start_B *
                                   IteratorB::kAccessesPerVector);
    this->smem_iterator_B_.set_iteration_index(group_start_B);

    // Async Copy for operand B
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < Detail::kAccessesPerGroupB; ++j) {
      if (group_start_B + j < Detail::AsyncCopyIterationsPerStageB) {
        typename IteratorB::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorB::AccessType *>(
                this->smem_iterator_B_.get());

        int const kSrcBytes = sizeof_bits<typename IteratorB::Element>::value *
                              IteratorB::ThreadMap::kElementsPerAccess /
                              IteratorB::kAccessesPerVector / 8;

        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorB::kAccessesPerVector; ++v) {
          auto gmem_ptr = iterator_B.get();

          if (SharedMemoryClear == SharedMemoryClearOption::kZfill) {
            cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpB>(
                dst_ptr + v, gmem_ptr, iterator_B.valid());
          } else {
            cutlass::arch::cp_async<kSrcBytes, kCacheOpB>(
                dst_ptr + v, gmem_ptr, iterator_B.valid());
          }

          ++iterator_B;
        }
        ++this->smem_iterator_B_;
      }
    }
  }

  /// GEMM prologue.  Bootstrap the global->shared memory pipeline by fetching
  /// the global fragments needed by the first kStages-1 threadblock mainloop iterations
  CUTLASS_DEVICE
  void prologue(
    IteratorA &iterator_A,      ///< [in|out] iterator over A operand in global memory
    IteratorB &iterator_B,      ///< [in|out] iterator over B operand in global memory
    int &gemm_k_iterations)     ///< [in|out] number of threadblock mainloop iterations remaining
  {
    // Issue several complete stages
    CUTLASS_PRAGMA_UNROLL
    for (int stage = 0; stage < Base::kStages - 1; ++stage, --gemm_k_iterations) {

      // Disable global fetching if done with global fetch iterations
      iterator_A.clear_mask(gemm_k_iterations == 0);
      iterator_B.clear_mask(gemm_k_iterations == 0);

      iterator_A.set_iteration_index(0);
      this->smem_iterator_A_.set_iteration_index(0);

      // Async Copy for operand A
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < Detail::AsyncCopyIterationsPerStageA; ++j) {
        typename IteratorA::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorA::AccessType *>(
                this->smem_iterator_A_.get());

        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorA::kAccessesPerVector; ++v) {
          int const kSrcBytes =
              sizeof_bits<typename IteratorA::Element>::value *
              IteratorA::ThreadMap::kElementsPerAccess /
              IteratorA::kAccessesPerVector / 8;

          int src_bytes = (iterator_A.valid() ? kSrcBytes : 0);

          cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpA>(
              dst_ptr + v, iterator_A.get(), iterator_A.valid());

          ++iterator_A;
        }

        ++this->smem_iterator_A_;
      }

      iterator_B.set_iteration_index(0);
      this->smem_iterator_B_.set_iteration_index(0);

      // Async Copy for operand B
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < Detail::AsyncCopyIterationsPerStageB; ++j) {
        typename IteratorB::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorB::AccessType *>(
                this->smem_iterator_B_.get());

        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < IteratorB::kAccessesPerVector; ++v) {
          int const kSrcBytes =
              sizeof_bits<typename IteratorB::Element>::value *
              IteratorB::ThreadMap::kElementsPerAccess /
              IteratorB::kAccessesPerVector / 8;

          cutlass::arch::cp_async_zfill<kSrcBytes, kCacheOpB>(
              dst_ptr + v, iterator_B.get(), iterator_B.valid());

          ++iterator_B;
        }

        ++this->smem_iterator_B_;
      }

      // Move to the next write stage
      advance_smem_write_stage(iterator_A, iterator_B);

      // Defines the boundary of a stage of cp.async.
      cutlass::arch::cp_async_fence();
    }

    // Optionally clear the remaining stages of SMEM. This is a functional requirement for
    // some kernels so that all accumulator elements outside the GEMM footprint are zero.
    if (SharedMemoryClear == SharedMemoryClearOption::kClearLastStage) {

      /// Iterator to write threadblock-scoped tile of A operand to shared memory
      SmemIteratorA last_smem_iterator_A(this->smem_iterator_A_);
      typename IteratorA::AccessType zero_A;

      zero_A.clear();
      last_smem_iterator_A.set_iteration_index(0);

      // Async Copy for operand A
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < Detail::AsyncCopyIterationsPerStageA; ++j) {

        typename IteratorA::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorA::AccessType *>(
                last_smem_iterator_A.get());

        *dst_ptr = zero_A;

        ++last_smem_iterator_A;
      }

      /// Iterator to write threadblock-scoped tile of B operand to shared memory
      SmemIteratorB last_smem_iterator_B(this->smem_iterator_B_);
      typename IteratorB::AccessType zero_B;

      zero_B.clear();
      last_smem_iterator_B.set_iteration_index(0);

      // Async Copy for operand B
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < Detail::AsyncCopyIterationsPerStageB; ++j) {

        typename IteratorB::AccessType *dst_ptr =
            reinterpret_cast<typename IteratorB::AccessType *>(
                last_smem_iterator_B.get());

        *dst_ptr = zero_B;

        ++last_smem_iterator_B;
      }
    }
  }


  /// Wait until we have at least one completed global fetch stage
  CUTLASS_DEVICE
  void gmem_wait()
  {
    // Wait until we have at least one committed global fetch stage. (#uncommitted = Base::kStages - 1 - #committed)
    cutlass::arch::cp_async_wait<Base::kStages - 2>();
    __syncthreads();
  }


  /// Perform a threadblock mainloop iteration of matrix multiply-accumulate
  template <int kStart = 0, int kPhase = 0, int kPos = -1>
  CUTLASS_DEVICE
  void mac_loop_iter(
    PipeState &pipe_state,          ///< [in|out] loop-carried pipeline state
    FragmentC &accum,               ///< [in|out] destination accumulator tile
    IteratorA &iterator_A,          ///< [in|out] iterator over A operand in global memory
    IteratorB &iterator_B,          ///< [in|out] iterator over B operand in global memory
    int &gemm_k_iterations,         ///< [in|out] number of threadblock mainloop iterations remaining
    TgSet *tg_C = nullptr, TgSet *tg_O = nullptr)   ///< throttle_gemm: stretch modes only
  {
    // Unroll the warp-level MMA tiles of a threadblock's mainloop iteration
    CUTLASS_PRAGMA_UNROLL
    for (int warp_mma_k = 0; warp_mma_k < Base::kWarpGemmIterations; ++warp_mma_k) {

      // Load the next warp-tile's A fragment from shared memory
      this->warp_tile_iterator_A_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
      if (kTgS2R == 0) {
        this->warp_tile_iterator_A_.load(pipe_state.warp_loaded_frag_A_[(warp_mma_k + 1) % 2]);
        ++this->warp_tile_iterator_A_;
      }

      // Load the next warp-tile's B fragment from shared memory
      this->warp_tile_iterator_B_.set_kgroup_index((warp_mma_k + 1) % Base::kWarpGemmIterations);
      if (kTgS2R == 0) {
        this->warp_tile_iterator_B_.load(pipe_state.warp_loaded_frag_B_[(warp_mma_k + 1) % 2]);
        ++this->warp_tile_iterator_B_;
      }

      // Except for the first warp-tile, all warp-tiles convert their incoming shared memory fragments as necessary
      if (warp_mma_k > 0) {
        warp_mma_.transform(
          pipe_state.warp_transformed_frag_A_[warp_mma_k % 2],
          pipe_state.warp_transformed_frag_B_[warp_mma_k % 2],
          pipe_state.warp_loaded_frag_A_[warp_mma_k % 2],
          pipe_state.warp_loaded_frag_B_[warp_mma_k % 2]);
      }

      // Execute the current warp-tile of MMA operations
      if (Detail::kStagedAccumulation) {
        warp_mma_(
          pipe_state.tmp_accum_,
          pipe_state.warp_transformed_frag_A_[warp_mma_k % 2],
          pipe_state.warp_transformed_frag_B_[warp_mma_k % 2],
          pipe_state.tmp_accum_
        );

        if (warp_mma_k == 0) {
          plus<FragmentC> plus_accum;
          accum = plus_accum(accum, pipe_state.tmp_accum_);
          pipe_state.tmp_accum_.clear();
        }
      } else if (kTgStr) {
        tg_warp_mma_stretch<kStart, kPhase, kPos>(accum, pipe_state.warp_transformed_frag_A_[warp_mma_k % 2],
                         pipe_state.warp_transformed_frag_B_[warp_mma_k % 2], warp_mma_k, *tg_C, *tg_O,
                         pipe_state.warp_loaded_frag_A_[(warp_mma_k + 1) % 2],
                         pipe_state.warp_loaded_frag_B_[(warp_mma_k + 1) % 2]);
      } else if (kTgEven > 0 || kTgS2R > 0) {
        tg_warp_mma_even<kStart, kPhase, kPos>(accum, pipe_state.warp_transformed_frag_A_[warp_mma_k % 2],
                         pipe_state.warp_transformed_frag_B_[warp_mma_k % 2], warp_mma_k,
                         iterator_A, iterator_B, gemm_k_iterations,
                         pipe_state.warp_loaded_frag_A_[(warp_mma_k + 1) % 2],
                         pipe_state.warp_loaded_frag_B_[(warp_mma_k + 1) % 2]);
      } else {
        warp_mma_(
          accum,
          pipe_state.warp_transformed_frag_A_[warp_mma_k % 2],
          pipe_state.warp_transformed_frag_B_[warp_mma_k % 2],
          accum
        );
      }

      // S2R spread: the accesses went out between the mma.sync above
      if (kTgS2R > 0) { ++this->warp_tile_iterator_A_; ++this->warp_tile_iterator_B_; }

      // Except for the last warp-tile, all warp-tiles issue their share of
      // global->shared fragment copies
      if (warp_mma_k < Base::kWarpGemmIterations - 1) {

        int group_start_iteration_A, group_start_iteration_B;
        group_start_iteration_A = warp_mma_k * Detail::kAccessesPerGroupA;
        group_start_iteration_B = warp_mma_k * Detail::kAccessesPerGroupB;

        // throttle_gemm: late groups are issued after the last MMA step instead
        if (!kTgSplit && kTgEven == 0 && !(tg_late() & (1 << warp_mma_k))) {
          copy_tiles_and_advance(
              iterator_A,
              iterator_B,
              group_start_iteration_A,
              group_start_iteration_B);
        }
      }

      // The second-to-last warp-tile also:
      //   - performs the last warp-tile's share of global->shared fragment copies
      //   - moves to the next global fetch stage
      if (warp_mma_k + 2 == Base::kWarpGemmIterations) {

        // Performs the last warp-tile's share of global->shared fragment copies
        int group_start_iteration_A = (warp_mma_k + 1) * Detail::kAccessesPerGroupA;
        int group_start_iteration_B = (warp_mma_k + 1) * Detail::kAccessesPerGroupB;

        if (!kTgSplit && kTgEven == 0 && !(tg_late() & (1 << (warp_mma_k + 1)))) {
          copy_tiles_and_advance(
            iterator_A,
            iterator_B,
            group_start_iteration_A,
            group_start_iteration_B);
        }

        // throttle_gemm: stretch modes open the next stage on the set that is free now and
        // wait on the mbarrier of the stage that is due
        if (kTgStr) {
          if (kStart == 2) { cutlass::arch::cp_async_fence(); cutlass::arch::cp_async_wait<0>(); }
          if (kStart == 0) tg_set_advance2(*tg_C);
          tg_C->gA.clear_mask(gemm_k_iterations <= (kTgDeep ? 1 : 0));
          tg_C->gB.clear_mask(gemm_k_iterations <= (kTgDeep ? 1 : 0));
          tg_bw_mark();
          if (kPhase == 0 && !kTgDeep) {
            tg_copy_seq_on(tg_C->gA, tg_C->gB, tg_C->sA, tg_C->sB, 0, kTgTotal / kTgParts);
            tg_bw_arrive(0, tg_iter_);
          }
          if (kStart == 0 && !kTgDeep) tg_swait(tg_iter_ - 2);
          if (kTgDeep && tg_iter_ >= 3) tg_swait(tg_iter_ - 3);
          __syncthreads();
          // deep: the slot was read by every warp at the start of this k-block; write to it
          // only after the barrier
          if (kPhase == 0 && kTgDeep)
            tg_copy_seq_on(tg_C->gA, tg_C->gB, tg_C->sA, tg_C->sB, 0, kTgTotal / kTgParts);
          advance_smem_read_stage();
          --gemm_k_iterations;
        }

        // throttle_gemm: even modes close the previous stage and issue part 0 of the next one
        if (kTgEven > 0 && kTgDelay == 0 && !kTgStr) {
          if (kStart == 0) {
            advance_smem_write_stage(iterator_A, iterator_B);
            iterator_A.clear_mask(gemm_k_iterations == 0);
            iterator_B.clear_mask(gemm_k_iterations == 0);
          }
          if (kTgTraceE) {
            unsigned long long const now = tg_clock();
            if (tg_iter_ > 0) { tg_s_[0] += 1; tg_s_[1] += now - tg_t0_; }
            tg_t0_ = now;
            tg_trace_poll(0, tg_iter_ - 1, 0);
            tg_trace_poll(0, tg_iter_ - 2, 2);
          }
          tg_bw_mark();
          if (kTgCommitFirst) cutlass::arch::cp_async_fence();   // closes the stage opened one k-block ago
          if (kPhase == 0) {
            tg_copy_seq(iterator_A, iterator_B, 0, kTgTotal / kTgParts);
            tg_bw_arrive(0, tg_iter_);
          }
        }

        // throttle_gemm: split modes issue the early share here
        if (kTgSplit) {
          if (kTgTrace) {
            unsigned long long const now = tg_clock();
            if (tg_iter_ > 0) { tg_s_[0] += 1; tg_s_[1] += now - tg_t0_; }
            tg_t0_ = now;
            tg_trace_poll(1, tg_iter_ - 1, 0);
            tg_trace_poll(0, tg_iter_ - 1, 1);
            tg_trace_poll(1, tg_iter_ - 2, 2);
            tg_trace_poll(0, tg_iter_ - 2, 3);
          }
          tg_copy_early(iterator_A, iterator_B);
          if (kTgTrace) tg_trace_arrive(0, tg_iter_);
        }

        if (kTgMode == 5) {
          if (tg_late() == 0) {
            tg_arrive(tg_iter_);
          } else if (tg_pending_) {
            // the poll of the previous k-block failed: wait for the early copies now
            tg_wait(tg_iter_ - 1);
            tg_copy_groups(iterator_A, iterator_B, tg_late());
            advance_smem_write_stage(iterator_A, iterator_B);
            iterator_A.clear_mask(gemm_k_iterations == 0);
            iterator_B.clear_mask(gemm_k_iterations == 0);
            tg_pending_ = false;
          }
        }

        // Inserts a memory fence between stages of cp.async instructions.
        if (!kTgStr && !kTgCommitFirst) cutlass::arch::cp_async_fence();

        if (kTgStr) {
        } else if (tg_late() == 0) {
          // throttle_gemm: blocking mode waits for the copies just issued
          if (tg_block_) cutlass::arch::cp_async_wait<0>();
          // Wait until we have at least one completed global fetch stage
          gmem_wait();
          // Move to the next global fetch stage
          advance_smem_write_stage(iterator_A, iterator_B);
          advance_smem_read_stage();
          // Disable global fetching when done with global fetch iterations
          --gemm_k_iterations;
          iterator_A.clear_mask(gemm_k_iterations == 0);
          iterator_B.clear_mask(gemm_k_iterations == 0);
        } else {
          // throttle_gemm: the late copies of the previous k-block were committed by the
          // fence above, one group later than stock, so one group fewer may stay pending.
          // delay modes also commit at the stage boundary: the newest group holds only
          // copies of the open stage, the one before it completes the stage due here
          if (kTgDelay > 0) cutlass::arch::cp_async_wait<TG_DELAY_WAIT>();
          // (one part: the whole stage goes out before the fence, so this is the stock wait)
          else if (kTgParts == 1) cutlass::arch::cp_async_wait<Base::kStages - 2>();
          else cutlass::arch::cp_async_wait<Base::kStages - 3>();
          __syncthreads();
          advance_smem_read_stage();
          --gemm_k_iterations;
          if (tg_block_) {
            tg_copy_groups(iterator_A, iterator_B, tg_late());
            advance_smem_write_stage(iterator_A, iterator_B);
            iterator_A.clear_mask(gemm_k_iterations == 0);
            iterator_B.clear_mask(gemm_k_iterations == 0);
          }
        }
      }

      // throttle_gemm: late copies go out after the last MMA step of the k-block
      if (kTgTrace && warp_mma_k + 1 == Base::kWarpGemmIterations) {
        tg_s_[3] += tg_clock() - tg_t0_;
        tg_trace_poll(0, tg_iter_, 0);
        tg_trace_poll(1, tg_iter_ - 1, 1);
        tg_trace_poll(0, tg_iter_ - 1, 2);
        tg_trace_poll(1, tg_iter_ - 2, 3);
      }
      if (kTgTraceE && warp_mma_k + 1 == Base::kWarpGemmIterations) {
        tg_s_[3] += tg_clock() - tg_t0_;
        tg_trace_poll(0, tg_iter_ - 1, 1);
        tg_trace_poll(0, tg_iter_ - 2, 3);
      }
      if (warp_mma_k + 1 == Base::kWarpGemmIterations && tg_late() != 0 && !tg_block_ && kTgEven == 0) {
        if (kTgMode != 5 || tg_test(tg_iter_)) {
          if (kTgSplit) {
            tg_copy_late(iterator_A, iterator_B);
          } else
          tg_copy_groups(iterator_A, iterator_B, tg_late());
          advance_smem_write_stage(iterator_A, iterator_B);
          iterator_A.clear_mask(gemm_k_iterations == 0);
          iterator_B.clear_mask(gemm_k_iterations == 0);
          ++tg_hit_;
        } else {
          tg_pending_ = true;
          ++tg_miss_;
        }
      }
      if (kTgTrace && warp_mma_k + 1 == Base::kWarpGemmIterations) tg_trace_arrive(1, tg_iter_);
      if ((kTgPh == 1 || kTgPh == 2 || kTgPh >= 4) && warp_mma_k + 1 == Base::kWarpGemmIterations) {
        if (tg_iter_ == 16) tg_pht_[0] = tg_clock();
        if (tg_iter_ == 48) tg_pht_[1] = tg_clock();
      }
      if ((kTgMode == 5 || kTgTrace || kTgTraceE || kTgStr || kTgBw || kTgPh) && warp_mma_k + 1 == Base::kWarpGemmIterations) {
        ++tg_iter_;
        tg_pos_ = (tg_pos_ + 11) & 63;
        ++tg_q_;
      }

      // The last warp-tile also converts the shared memory fragments used by
      // the first warp-tile of the next iteration, if necessary (so we can
      // immediately start issuing MMA instructions at the top of the loop )
      if (warp_mma_k + 1 == Base::kWarpGemmIterations) {

        warp_mma_.transform(
          pipe_state.warp_transformed_frag_A_[(warp_mma_k + 1) % 2],
          pipe_state.warp_transformed_frag_B_[(warp_mma_k + 1) % 2],
          pipe_state.warp_loaded_frag_A_[(warp_mma_k + 1) % 2],
          pipe_state.warp_loaded_frag_B_[(warp_mma_k + 1) % 2]);
      }

    }
  }


  /// throttle_gemm, bandwidth trace: kTgBwPos steady-state k-blocks, each with its own poll position
  template <int kPhase, int... P>
  CUTLASS_DEVICE
  void tg_bw_cycle(std::integer_sequence<int, P...>, PipeState &pipe_state, FragmentC &accum,
                   IteratorA &iterator_A, IteratorB &iterator_B, int &gemm_k_iterations, TgSet *a, TgSet *b) {
    ((gemm_k_iterations > (-Base::kStages + 1)
          ? mac_loop_iter<0, kPhase, P>(pipe_state, accum, iterator_A, iterator_B, gemm_k_iterations,
                                        (P % 2) ? b : a, (P % 2) ? a : b)
          : void()), ...);
  }

  /// throttle_gemm: main loop of the even modes for warp phase kPhase (dispatch by recursion)
  template <int kPhase>
  CUTLASS_DEVICE
  void tg_even_loop(PipeState &pipe_state, FragmentC &accum, IteratorA &iterator_A,
                    IteratorB &iterator_B, int &gemm_k_iterations) {
    if constexpr (kPhase + 1 < kTgPhases) {
      if (tg_phase_ != kPhase) {
        tg_even_loop<kPhase + 1>(pipe_state, accum, iterator_A, iterator_B, gemm_k_iterations);
        return;
      }
    }
    if constexpr (kTgStr) {
      static_assert(Base::kStages % 2 == 0, "stretch modes need an even number of stages");
      IteratorA gA1(iterator_A); IteratorB gB1(iterator_B);
      SmemIteratorA sA1(this->smem_iterator_A_); SmemIteratorB sB1(this->smem_iterator_B_);
      int idx0 = smem_write_stage_idx_, idx1 = smem_write_stage_idx_ + 1;
      gA1.add_tile_offset({0, 1}); gB1.add_tile_offset({1, 0});
      if (idx1 == Base::kStages) {
        idx1 = 0;
        sA1.add_tile_offset({0, 1 - Base::kStages}); sB1.add_tile_offset({1 - Base::kStages, 0});
      } else {
        sA1.add_tile_offset({0, 1}); sB1.add_tile_offset({1, 0});
      }
      TgSet s0{iterator_A, iterator_B, this->smem_iterator_A_, this->smem_iterator_B_, idx0};
      TgSet s1{gA1, gB1, sA1, sB1, idx1};
      if constexpr (kTgDeep) {
        static_assert(!kTgBw, "no bandwidth trace for the deep modes");
        // one more prologue stage (k-block kStages-1 into the last free slot); from here on
        // the stage opened in k-block i goes to the slot of k-block i
        tg_copy_seq_on(s0.gA, s0.gB, s0.sA, s0.sB, 0, kTgTotal);
        tg_set_advance2(s0);
        if (gemm_k_iterations > (-Base::kStages + 1))
          mac_loop_iter<2, kPhase>(pipe_state, accum, iterator_A, iterator_B, gemm_k_iterations, &s1, &s0);
        if (gemm_k_iterations > (-Base::kStages + 1))
          mac_loop_iter<1, kPhase>(pipe_state, accum, iterator_A, iterator_B, gemm_k_iterations, &s0, &s1);
        CUTLASS_GEMM_LOOP
        for (; gemm_k_iterations > (-Base::kStages + 1);) {
          mac_loop_iter<0, kPhase>(pipe_state, accum, iterator_A, iterator_B, gemm_k_iterations, &s1, &s0);
          if (gemm_k_iterations > (-Base::kStages + 1))
            mac_loop_iter<0, kPhase>(pipe_state, accum, iterator_A, iterator_B, gemm_k_iterations, &s0, &s1);
        }
        return;
      }
      if (gemm_k_iterations > (-Base::kStages + 1))
        mac_loop_iter<2, kPhase>(pipe_state, accum, iterator_A, iterator_B, gemm_k_iterations, &s0, &s1);
      if (gemm_k_iterations > (-Base::kStages + 1))
        mac_loop_iter<1, kPhase>(pipe_state, accum, iterator_A, iterator_B, gemm_k_iterations, &s1, &s0);
      if constexpr (kTgBw) {
        CUTLASS_GEMM_LOOP
        for (; gemm_k_iterations > (-Base::kStages + 1);)
          tg_bw_cycle<kPhase>(std::make_integer_sequence<int, kTgBwPos>{}, pipe_state, accum, iterator_A,
                              iterator_B, gemm_k_iterations, &s0, &s1);
        return;
      }
      CUTLASS_GEMM_LOOP
      for (; gemm_k_iterations > (-Base::kStages + 1);) {
        mac_loop_iter<0, kPhase>(pipe_state, accum, iterator_A, iterator_B, gemm_k_iterations, &s0, &s1);
        if (gemm_k_iterations > (-Base::kStages + 1))
          mac_loop_iter<0, kPhase>(pipe_state, accum, iterator_A, iterator_B, gemm_k_iterations, &s1, &s0);
      }
      return;
    }
    if (kTgWrap && gemm_k_iterations > (-Base::kStages + 1)) {
      mac_loop_iter<2, kPhase>(pipe_state, accum, iterator_A, iterator_B, gemm_k_iterations);
    }
    if (gemm_k_iterations > (-Base::kStages + 1)) {
      mac_loop_iter<1, kPhase>(pipe_state, accum, iterator_A, iterator_B, gemm_k_iterations);
    }
    if constexpr (kTgBw) {
      CUTLASS_GEMM_LOOP
      for (; gemm_k_iterations > (-Base::kStages + 1);)
        tg_bw_cycle<kPhase>(std::make_integer_sequence<int, kTgBwPos>{}, pipe_state, accum, iterator_A,
                            iterator_B, gemm_k_iterations, nullptr, nullptr);
      return;
    }
    CUTLASS_GEMM_LOOP
    for (; gemm_k_iterations > (-Base::kStages + 1);) {
      mac_loop_iter<0, kPhase>(pipe_state, accum, iterator_A, iterator_B, gemm_k_iterations);
    }
  }

  /// Perform the specified number of threadblock mainloop iterations of matrix
  /// multiply-accumulate.  Assumes prologue has been initiated.
  CUTLASS_DEVICE
  void gemm_iters(
      int gemm_k_iterations,        ///< number of threadblock mainloop iterations
      FragmentC &accum,             ///< [in|out] accumulator tile
      IteratorA &iterator_A,        ///< [in|out] iterator over A operand in global memory
      IteratorB &iterator_B)        ///< [in|out] iterator over B operand in global memory
  {
    PipeState pipe_state;
    tg_real_ = gemm_k_iterations;

    // Disable global fetching if done with global fetch iterations
    iterator_A.clear_mask(gemm_k_iterations == 0 || tg_no_load_);
    iterator_B.clear_mask(gemm_k_iterations == 0 || tg_no_load_);

    // Load first warp-tile's A fragment from shared memory
    this->warp_tile_iterator_A_.set_kgroup_index(0);
    this->warp_tile_iterator_A_.load(pipe_state.warp_loaded_frag_A_[0]);
    ++this->warp_tile_iterator_A_;

    // Load first warp-tile's B fragment from shared memory
    this->warp_tile_iterator_B_.set_kgroup_index(0);
    this->warp_tile_iterator_B_.load(pipe_state.warp_loaded_frag_B_[0]);
    ++this->warp_tile_iterator_B_;

    // Transform, if necessary, the first warp-tile's shared memory fragments
    warp_mma_.transform(
      pipe_state.warp_transformed_frag_A_[0],
      pipe_state.warp_transformed_frag_B_[0],
      pipe_state.warp_loaded_frag_A_[0],
      pipe_state.warp_loaded_frag_B_[0]);

    if (Detail::kStagedAccumulation) {
      pipe_state.tmp_accum_.clear();
    }

    // Mainloop
    // throttle_gemm: even modes run from a loop specialized for the warp phase, with the
    // first iteration as a separate instantiation, so the steady-state loop has no checks
    if (kTgEven > 0) {
      tg_even_loop<0>(pipe_state, accum, iterator_A, iterator_B, gemm_k_iterations);
    }

    CUTLASS_GEMM_LOOP
    for (; gemm_k_iterations > (-Base::kStages + 1);) {
      mac_loop_iter(
        pipe_state,
        accum,
        iterator_A,
        iterator_B,
        gemm_k_iterations);
    }

    if (Detail::kStagedAccumulation) {
      plus<FragmentC> plus_accum;
      accum = plus_accum(accum, pipe_state.tmp_accum_);
    }

    // Commit and drain all pending and predicated cp.async pnz from the GEMM mainloop
    cutlass::arch::cp_async_fence();
    cutlass::arch::cp_async_wait<0>();
    __syncthreads();

    if ((kTgTrace || kTgTraceE) && tg_stats_ != nullptr && (threadIdx.x & 31) == 0) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 20; ++i) atomicAdd(tg_stats_ + i, tg_s_[i]);
    }
    // throttle_gemm: poll statistics of mode 5 (one lane per late warp)
    if (kTgMode == 5 && tg_stats_ != nullptr && tg_late() != 0 && (threadIdx.x & 31) == 0) {
      atomicAdd(tg_stats_, static_cast<unsigned long long>(tg_hit_));
      atomicAdd(tg_stats_ + 1, static_cast<unsigned long long>(tg_miss_));
    }
  }


  /// Prepares the class for another prologue.
  CUTLASS_DEVICE
  void wind_down()
  {
    // Catch-up the smem-read iterator to the smem-write iterator (so this class can be reused for another tile's prologue)

    // First, increment remaining warp tiles to get to the next full stage.  (Ideally we would
    // just decrement one tile, but not all iterators implement --() decrement.)
    #pragma unroll
    for (int warp_mma_k = 1; warp_mma_k < Base::kWarpGemmIterations; ++warp_mma_k)
    {
      this->warp_tile_iterator_A_.set_kgroup_index(warp_mma_k);
      this->warp_tile_iterator_B_.set_kgroup_index(warp_mma_k);

      ++this->warp_tile_iterator_A_;
      ++this->warp_tile_iterator_B_;
    }
    smem_read_stage_idx_++;

    // Then wrap back two full stages (one for the tile advancing we just did, and one to catch the write iterators)
    static const int kStageIters = Policy::kPartitionsK * Base::kWarpGemmIterations;
    if (smem_read_stage_idx_ > 1)
    {
      this->warp_tile_iterator_A_.add_tile_offset({0, (-2 * kStageIters)});
      this->warp_tile_iterator_B_.add_tile_offset({(-2 * kStageIters), 0});
    }
    else
    {
      this->warp_tile_iterator_A_.add_tile_offset({0, ((Base::kStages - 2) * kStageIters)});
      this->warp_tile_iterator_B_.add_tile_offset({((Base::kStages - 2) * kStageIters), 0});
    }
    smem_read_stage_idx_ = smem_write_stage_idx_;
  }


  /// Perform a threadblock-scoped matrix multiply-accumulate
  CUTLASS_DEVICE
  void operator()(
      ///< problem size of GEMM
      int gemm_k_iterations,
      ///< destination accumulator tile
      FragmentC &accum,
      ///< iterator over A operand in global memory (stock assignment, prologue)
      IteratorA iterator_A,
      ///< iterator over B operand in global memory (stock assignment, prologue)
      IteratorB iterator_B,
      ///< throttle_gemm: iterators built with the permuted thread id (main loop)
      IteratorA iterator_A_throttled,
      IteratorB iterator_B_throttled,
      ///< initial value of accumulator
      FragmentC const &src_accum) {

    // Prologue at full speed (stock thread -> chunk assignment)
    prologue(iterator_A, iterator_B, gemm_k_iterations);

    // throttle_gemm: move the permuted writers to where the prologue stopped
    // (global: kStages-1 tiles in; shared: write stage kStages-1) and use them from here on.
    CUTLASS_PRAGMA_UNROLL
    for (int stage = 0; stage < Base::kStages - 1; ++stage) {
      iterator_A_throttled.add_tile_offset({0, 1});
      iterator_B_throttled.add_tile_offset({1, 0});
      smem_iterator_A_throttled_.add_tile_offset({0, 1});
      smem_iterator_B_throttled_.add_tile_offset({1, 0});
    }
    this->smem_iterator_A_ = smem_iterator_A_throttled_;
    this->smem_iterator_B_ = smem_iterator_B_throttled_;

    // Wait until we have at least one completed global fetch stage
    gmem_wait();

    // Initialize destination accumulators with source accumulators
    accum = src_accum;

    // throttle_gemm, SM stagger
    if (tg_sm_delay_ != 0) {
      unsigned long long const t0 = tg_clock();
      while (tg_clock() - t0 < tg_sm_delay_) {}
    }

    // N1, wave grid (phase code 6)
    if (kTgPh == 6 || kTgPh == 9) {
      unsigned long long g;
      __syncthreads();   // all threads read the timer together, so they pick the same grid instant
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g));
      if (tg_wave_grid_ != 0) {
        if (g < tg_wave_min_) g = tg_wave_min_ - 1;
        unsigned long long const target = (g / tg_wave_grid_ + 1) * tg_wave_grid_;
        do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g)); } while (g < target);
      }
      if (tg_wave_scatter_ != 0) {
        unsigned long long const t0 = tg_clock();
        while (tg_clock() - t0 < tg_wave_scatter_) {}
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g));
      }
      tg_wave_start_ = g;
    }

    // Perform the MAC-iterations
    gemm_iters(gemm_k_iterations, accum, iterator_A_throttled, iterator_B_throttled);
  }

  // Expose pipeline state via alias without changing its original access level
  using PublicPipeState = PipeState;
};

/////////////////////////////////////////////////////////////////////////////////////////////////

}  // namespace threadblock
}  // namespace gemm
}  // namespace cutlass

/////////////////////////////////////////////////////////////////////////////////////////////////

