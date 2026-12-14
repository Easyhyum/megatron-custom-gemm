// GEMM mode of throttle_bench, built on the stock CUTLASS SM80 cp.async kernel
// (cutlass::gemm::device::Gemm = kernel::Gemm + threadblock::MmaMultistage), which is the
// fastest CUTLASS BF16 kernel that runs on SM120 with cp.async (the SM120 TMA collectives
// only support F8F6F4). At 128x256x32 / 4 stages it matches cuBLAS on this GPU.
//
//   C[M,N] row-major = A[M,K] row-major x B[K,N] column-major (ld = K, i.e. [N,K] K-contiguous)
//
// The only change against stock CUTLASS is in the two forked headers under
// include/N1/ (N1 = copy of include/N0/ plus the wave alignment codes; N0 = copy of include/throttled/ as of C0, plus the L2 eviction hints, B-first part order and
// stage commit experiments; built as n0_bench, see include/N0/README.md): in the main loop, thread t issues the cp.async copies that thread
// thread_perm[t] would issue. SMEM layout, ldmatrix, mma.sync scheduling and epilogue are
// stock. The permutation regroups threads into warps so that the 32 chunks of one cp.async
// instruction share fewer bank slots (see g2s_assign.hpp).

#include <cuda_runtime.h>

#include "cutlass/cutlass.h"
// throttle_gemm: the S2R spread issues single ldmatrix accesses of the warp tile iterators
#define private public
#include "cutlass/gemm/warp/mma_tensor_op_tile_iterator.h"
// ... and the hinted C store (output_iterator_hint.h) walks the output iterator like its own store does
#include "cutlass/epilogue/threadblock/predicated_tile_iterator.h"
#undef private
#include "cutlass/device_kernel.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/kernel/default_gemm.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"

#include "N1/gemm_kernel_n1.h"
#include "N1/mma_multistage_n1.h"
#include "N1/output_iterator_hint.h"

#include "kernels.hpp"

namespace tg {
namespace {

using BF = cutlass::bfloat16_t;

template <int TM, int TN, int TK, int ST, int SG = 0>
struct Cfg {
  using EpilogueOp = cutlass::epilogue::thread::LinearCombination<BF, 8, float, float>;
  using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
  using Stock = cutlass::gemm::kernel::DefaultGemm<
      BF, cutlass::layout::RowMajor, 8, BF, cutlass::layout::ColumnMajor, 8, BF, cutlass::layout::RowMajor,
      float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, cutlass::gemm::GemmShape<TM, TN, TK>,
      cutlass::gemm::GemmShape<64, 64, TK>, cutlass::gemm::GemmShape<16, 8, 16>, EpilogueOp, Swizzle, ST,
      false, cutlass::arch::OpMultiplyAdd>;
  using StockMma = typename Stock::Mma;
  using Mma = cutlass::gemm::threadblock::MmaMultistageN1<
      typename StockMma::Shape, typename StockMma::IteratorA, typename StockMma::SmemIteratorA,
      StockMma::kCacheOpA, typename StockMma::IteratorB, typename StockMma::SmemIteratorB,
      StockMma::kCacheOpB, typename StockMma::ElementC, typename StockMma::LayoutC,
      typename StockMma::Policy, ST, cutlass::gemm::SharedMemoryClearOption::kNone, bool, SG>;
  using Kernel = cutlass::gemm::kernel::GemmN1<Mma, typename tg::HintEpilogue<typename Stock::Epilogue>::type, Swizzle, false>;

  // CUTLASS shared storage + 64 bytes for the mbarriers of stagger mode 5 and the trace builds
  // (bandwidth trace builds: + 192 more mbarriers)
  static constexpr size_t kSmem = (sizeof(typename Kernel::SharedStorage) + 15) / 16 * 16 + ((SG / 100000) % 10 == 1 ? 1600 : 64);

  static bool prepare(LaunchInfo* info) {
    const size_t smem = kSmem;
    if (cudaFuncSetAttribute(cutlass::Kernel<Kernel>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             int(smem)) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, cutlass::Kernel<Kernel>, Kernel::kThreadCount, smem);
    if (info) {
      info->smem_bytes = smem;
      info->threads = Kernel::kThreadCount;
      info->blocks_per_sm = occ;
    }
    return occ > 0;
  }

  static void launch(const CGemmArgs& a, cudaStream_t stream) {
    Swizzle sw;
    cutlass::gemm::GemmCoord problem(a.m, a.n, a.k);
    cutlass::gemm::GemmCoord grid = sw.get_tiled_shape(problem, {TM, TN, TK}, 1);
    typename Mma::IteratorA::TensorRef ref_a(static_cast<BF*>(const_cast<void*>(a.a)), cutlass::layout::RowMajor(a.k));
    typename Mma::IteratorB::TensorRef ref_b(static_cast<BF*>(const_cast<void*>(a.b)), cutlass::layout::ColumnMajor(a.k));
    cutlass::TensorRef<BF, cutlass::layout::RowMajor> ref_c(static_cast<BF*>(a.c), cutlass::layout::RowMajor(a.n));
    typename Kernel::Params params{problem, grid, ref_a, ref_b, ref_c, ref_c,
                                   typename EpilogueOp::Params{1.0f, 0.0f}};
    params.thread_perm = a.thread_perm;
    params.tg_perm_ops = a.perm_ops;
    params.tg_sm_ticks = a.sm_ticks; params.tg_sm_group = a.sm_group; params.tg_sm_first = a.sm_first;
    params.tg_stats = a.stats;
    params.tg_t0 = a.t0;
    params.tg_no_load = a.no_load;
    params.tg_c_hint = a.c_hint;
    cutlass::Kernel<Kernel><<<sw.get_grid_shape(grid), dim3(Kernel::kThreadCount, 1, 1),
                              kSmem, stream>>>(params);
  }

  // Bank slot (16 B position inside a 128 B SMEM row) of the chunks each thread writes,
  // taken from CUTLASS's own SMEM write iterators. Empty if it is not a per-thread constant
  // shared by A and B (then one permutation cannot control both operands).
  static std::vector<int> thread_slots() {
    using ItA = typename StockMma::SmemIteratorA;
    using ItB = typename StockMma::SmemIteratorB;
    static BF buf[TM * TK * ST + TN * TK * ST];
    typename ItA::TensorRef ra(buf, ItA::Layout::packed({TM, TK * ST}));
    typename ItB::TensorRef rb(buf, ItB::Layout::packed({TK * ST, TN}));
    std::vector<int> slots(Kernel::kThreadCount, -1);
    auto scan = [&](auto it, int iters, int t) {
      it.set_iteration_index(0);
      for (int j = 0; j < iters; ++j) {
        const long off = long(reinterpret_cast<char*>(it.get()) - reinterpret_cast<char*>(buf));
        const int s = int((off / 16) % 8);
        if (off % 16 != 0) return false;
        if (slots[t] < 0) slots[t] = s;
        if (slots[t] != s) return false;
        ++it;
      }
      return true;
    };
    for (int t = 0; t < Kernel::kThreadCount; ++t) {
      if (!scan(ItA(ra, t), ItA::ThreadMap::Iterations::kCount, t) ||
          !scan(ItB(rb, t), ItB::ThreadMap::Iterations::kCount, t))
        return {};
    }
    return slots;
  }

  // Global-memory coordinates of every access of every thread: {isB, strided (M or N index),
  // contiguous (K index, elements)} per access, flattened as 3 ints.
  static std::vector<std::vector<int>> thread_global() {
    std::vector<std::vector<int>> out(Kernel::kThreadCount);
    auto scan = [&](auto map_tag, int is_b, int t) {
      using Map = decltype(map_tag);
      auto c0 = Map::initial_offset(t);
      for (int s = 0; s < Map::Iterations::kStrided; ++s)
        for (int c = 0; c < Map::Iterations::kContiguous; ++c) {
          out[t].push_back(is_b);
          out[t].push_back(int(c0.strided()) + s * Map::Delta::kStrided);
          out[t].push_back(int(c0.contiguous()) + c * Map::Delta::kContiguous);
        }
    };
    for (int t = 0; t < Kernel::kThreadCount; ++t) {
      scan(typename StockMma::IteratorA::ThreadMap(), 0, t);
      scan(typename StockMma::IteratorB::ThreadMap(), 1, t);
    }
    return out;
  }
};

// (tile, stages) -> instance. N1 keeps only what the wave alignment experiment uses (include/N1/README.md):
//   0 / 82003 without records, and the 1,000,000 digit 4 (as is), 6 (every wave aligned), 7 / 8 (wave 0 scattered), 9 (aligned and scattered blocks of waves)
#define TG_CGEMM_DISPATCH(EXPR_) \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 0) { using C = Cfg<128, 256, 32, 4, 0>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 82003) { using C = Cfg<128, 256, 32, 4, 82003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4000000) { using C = Cfg<128, 256, 32, 4, 4000000>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4082003) { using C = Cfg<128, 256, 32, 4, 4082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 6000000) { using C = Cfg<128, 256, 32, 4, 6000000>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 6082003) { using C = Cfg<128, 256, 32, 4, 6082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 7000000) { using C = Cfg<128, 256, 32, 4, 7000000>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 7082003) { using C = Cfg<128, 256, 32, 4, 7082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 8000000) { using C = Cfg<128, 256, 32, 4, 8000000>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 8082003) { using C = Cfg<128, 256, 32, 4, 8082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 9000000) { using C = Cfg<128, 256, 32, 4, 9000000>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 9082003) { using C = Cfg<128, 256, 32, 4, 9082003>; EXPR_; }

}  // namespace

bool cgemm_prepare(const TileShape& ts, int stages, LaunchInfo* info, int stagger) {
  TG_CGEMM_DISPATCH(return C::prepare(info))
  return false;
}

namespace {
__global__ void tg_touch_kernel(const unsigned* p, size_t words, unsigned* sink) {
  unsigned s = 0;
  size_t const n = size_t(gridDim.x) * blockDim.x, id = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  for (size_t i = id * 8; i < words; i += n * 8) s += p[i];   // one word per 32 B sector
  if (s == 0x5EEDu) *sink = s;                                // keeps the loads alive
}
}  // namespace

void touch_launch(const void* p, size_t bytes) {
  static unsigned* sink = nullptr;
  if (!sink) cudaMalloc(&sink, 4);
  tg_touch_kernel<<<188 * 8, 256>>>(static_cast<const unsigned*>(p), bytes / 4, sink);
}

void cgemm_launch(const TileShape& ts, int stages, const CGemmArgs& a, void* stream) {
  const int stagger = a.stagger;
  TG_CGEMM_DISPATCH(C::launch(a, static_cast<cudaStream_t>(stream)); return)
}

std::vector<std::vector<int>> cgemm_thread_global(const TileShape& ts, int stages) {
  const int stagger = 0;
  TG_CGEMM_DISPATCH(return C::thread_global())
  return {};
}

std::vector<int> cgemm_thread_slots(const TileShape& ts, int stages) {
  const int stagger = 0;
  TG_CGEMM_DISPATCH(return C::thread_slots())
  return {};
}

}  // namespace tg
