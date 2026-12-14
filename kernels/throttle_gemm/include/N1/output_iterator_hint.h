// throttle_gemm: output (C) tile iterator whose stores carry an L2 eviction-priority hint.
// The epilogue writes each C tile once and the kernel never reads it back, so with
// evict_first the output does not push the operands out of L2.
// Wraps the stock PredicatedTileIterator (16 B accesses, no scatter / permute); the including
// file must make its private members visible (see kernel_cutlass.cu). hint 0 = stock store.
#pragma once
#include "cutlass/cutlass.h"

namespace tg {

template <typename Base>
struct HintOutputIterator : Base {
  using Base::Base;
  using Fragment = typename Base::Fragment;
  using AccessType = typename Base::AccessType;
  using ThreadMap = typename Base::ThreadMap;

  int tg_hint_ = 0;                    // 0 stock, 1 evict_first, 2 evict_last, 3 evict_normal (hint path, default priority)
  unsigned long long tg_policy_ = 0;

  CUTLASS_DEVICE void tg_set_hint(int hint) {
    tg_hint_ = hint;
    if (hint == 1) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(tg_policy_));
    else if (hint == 2) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(tg_policy_));
    else if (hint == 3) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(tg_policy_));
  }

  CUTLASS_DEVICE void store(Fragment const &frag) const {
    if (tg_hint_ == 0) { Base::store(frag); return; }
    static_assert(sizeof(AccessType) == 16, "hinted store expects 16 B accesses");
    uint8_t *byte_pointer = this->store_byte_pointer_;
    AccessType const *frag_ptr = reinterpret_cast<AccessType const *>(&frag);
    CUTLASS_PRAGMA_UNROLL
    for (int cluster = 0; cluster < ThreadMap::Iterations::kCluster; ++cluster) {
      CUTLASS_PRAGMA_UNROLL
      for (int group = 0; group < ThreadMap::Iterations::kGroup; ++group) {
        CUTLASS_PRAGMA_UNROLL
        for (int row = 0; row < ThreadMap::Iterations::kRow; ++row) {
          int frag_row_idx = (row + ThreadMap::Iterations::kRow * (group + ThreadMap::Iterations::kGroup * cluster));
          int row_offset = row * ThreadMap::Delta::kRow + group * ThreadMap::Delta::kGroup +
                           cluster * ThreadMap::Delta::kCluster;
          bool row_guard = ((row_offset + this->thread_start_row_) < this->extent_row_);
          AccessType *memory_pointer = reinterpret_cast<AccessType *>(byte_pointer);
          CUTLASS_PRAGMA_UNROLL
          for (int column = 0; column < ThreadMap::Iterations::kColumn; ++column) {
            bool guard = row_guard && this->mask_.predicates[column];
            uint4 const v = *reinterpret_cast<uint4 const *>(&frag_ptr[frag_row_idx * ThreadMap::Iterations::kColumn + column]);
            if (guard) {
              asm volatile("st.global.L2::cache_hint.v4.b32 [%0], {%1, %2, %3, %4}, %5;"
                           :: "l"(memory_pointer), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(tg_policy_) : "memory");
            }
            memory_pointer += (ThreadMap::Delta::kColumn / Base::kElementsPerAccess);
          }
          if (row + 1 < ThreadMap::Iterations::kRow) byte_pointer += this->params_.increment_row;
        }
        if (group + 1 < ThreadMap::Iterations::kGroup) byte_pointer += this->params_.increment_group;
      }
      if (cluster + 1 < ThreadMap::Iterations::kCluster) byte_pointer += this->params_.increment_cluster;
    }
  }
};

// Epilogue with its output iterator replaced
template <typename E> struct HintEpilogue;
template <typename S, typename W, int P, typename O, typename AF, typename WT, typename SL, typename Op, typename Pad, int FPR, int IPR>
struct HintEpilogue<cutlass::epilogue::threadblock::Epilogue<S, W, P, O, AF, WT, SL, Op, Pad, FPR, IPR>> {
  using type = cutlass::epilogue::threadblock::Epilogue<S, W, P, HintOutputIterator<O>, AF, WT, SL, Op, Pad, FPR, IPR>;
};

}  // namespace tg
