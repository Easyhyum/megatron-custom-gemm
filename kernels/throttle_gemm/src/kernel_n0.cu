// GEMM mode of throttle_bench, built on the stock CUTLASS SM80 cp.async kernel
// (cutlass::gemm::device::Gemm = kernel::Gemm + threadblock::MmaMultistage), which is the
// fastest CUTLASS BF16 kernel that runs on SM120 with cp.async (the SM120 TMA collectives
// only support F8F6F4). At 128x256x32 / 4 stages it matches cuBLAS on this GPU.
//
//   C[M,N] row-major = A[M,K] row-major x B[K,N] column-major (ld = K, i.e. [N,K] K-contiguous)
//
// The only change against stock CUTLASS is in the two forked headers under
// include/N0/ (N0 = copy of include/throttled/ as of C0, plus the L2 eviction hints, B-first part order and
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

#include "N0/gemm_kernel_n0.h"
#include "N0/mma_multistage_n0.h"
#include "N0/output_iterator_hint.h"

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
  using Mma = cutlass::gemm::threadblock::MmaMultistageN0<
      typename StockMma::Shape, typename StockMma::IteratorA, typename StockMma::SmemIteratorA,
      StockMma::kCacheOpA, typename StockMma::IteratorB, typename StockMma::SmemIteratorB,
      StockMma::kCacheOpB, typename StockMma::ElementC, typename StockMma::LayoutC,
      typename StockMma::Policy, ST, cutlass::gemm::SharedMemoryClearOption::kNone, bool, SG>;
  using Kernel = cutlass::gemm::kernel::GemmN0<Mma, typename tg::HintEpilogue<typename Stock::Epilogue>::type, Swizzle, false>;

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

// (tile, stages) -> instance
// TG_ONLY: debug builds with a handful of instances (fast to compile)
#if defined(TG_ONLY) && TG_ONLY == 3   // timeline figure: k-block period (phase trace) and G2S landing (bandwidth trace)
#define TG_CGEMM_DISPATCH(EXPR_) \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 0) { using C = Cfg<128, 256, 32, 4, 0>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 82003) { using C = Cfg<128, 256, 32, 4, 82003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1000000) { using C = Cfg<128, 256, 32, 4, 1000000>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1082003) { using C = Cfg<128, 256, 32, 4, 1082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4082003) { using C = Cfg<128, 256, 32, 4, 4082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5000000) { using C = Cfg<128, 256, 32, 4, 5000000>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5082003) { using C = Cfg<128, 256, 32, 4, 5082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 55082003) { using C = Cfg<128, 256, 32, 4, 55082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 102001) { using C = Cfg<128, 256, 32, 4, 102001>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 102003) { using C = Cfg<128, 256, 32, 4, 102003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 182003) { using C = Cfg<128, 256, 32, 4, 182003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 10082003) { using C = Cfg<128, 256, 32, 4, 10082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 20082003) { using C = Cfg<128, 256, 32, 4, 20082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 30082003) { using C = Cfg<128, 256, 32, 4, 30082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 10182003) { using C = Cfg<128, 256, 32, 4, 10182003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 20182003) { using C = Cfg<128, 256, 32, 4, 20182003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 30182003) { using C = Cfg<128, 256, 32, 4, 30182003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 40082003) { using C = Cfg<128, 256, 32, 4, 40082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 50082003) { using C = Cfg<128, 256, 32, 4, 50082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 40182003) { using C = Cfg<128, 256, 32, 4, 40182003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 50182003) { using C = Cfg<128, 256, 32, 4, 50182003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 41082003) { using C = Cfg<128, 256, 32, 4, 41082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 51082003) { using C = Cfg<128, 256, 32, 4, 51082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 600082003) { using C = Cfg<128, 256, 32, 4, 600082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 100082003) { using C = Cfg<128, 256, 32, 4, 100082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 700082003) { using C = Cfg<128, 256, 32, 4, 700082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 600182003) { using C = Cfg<128, 256, 32, 4, 600182003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 100182003) { using C = Cfg<128, 256, 32, 4, 100182003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 700182003) { using C = Cfg<128, 256, 32, 4, 700182003>; EXPR_; }
#elif defined(TG_ONLY) && TG_ONLY == 2   // current experiment
#define TG_CGEMM_DISPATCH(EXPR_) \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 0) { using C = Cfg<128, 256, 32, 4, 0>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 2003) { using C = Cfg<128, 256, 32, 4, 2003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 80000) { using C = Cfg<128, 256, 32, 4, 80000>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 82003) { using C = Cfg<128, 256, 32, 4, 82003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1000000) { using C = Cfg<128, 256, 32, 4, 1000000>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1082003) { using C = Cfg<128, 256, 32, 4, 1082003>; EXPR_; }
#elif defined(TG_ONLY)
#define TG_CGEMM_DISPATCH(EXPR_) \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 0) { using C = Cfg<128, 256, 32, 4, 0>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 102001) { using C = Cfg<128, 256, 32, 4, 102001>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 102002) { using C = Cfg<128, 256, 32, 4, 102002>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 102003) { using C = Cfg<128, 256, 32, 4, 102003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 102006) { using C = Cfg<128, 256, 32, 4, 102006>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 102024) { using C = Cfg<128, 256, 32, 4, 102024>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 103624) { using C = Cfg<128, 256, 32, 4, 103624>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5606) { using C = Cfg<128, 256, 32, 4, 5606>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5706) { using C = Cfg<128, 256, 32, 4, 5706>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5806) { using C = Cfg<128, 256, 32, 4, 5806>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 2003) { using C = Cfg<128, 256, 32, 4, 2003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 105706) { using C = Cfg<128, 256, 32, 4, 105706>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 105806) { using C = Cfg<128, 256, 32, 4, 105806>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 105506) { using C = Cfg<128, 256, 32, 4, 105506>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 105606) { using C = Cfg<128, 256, 32, 4, 105606>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 105603) { using C = Cfg<128, 256, 32, 4, 105603>; EXPR_; }
#else
#define TG_CGEMM_DISPATCH(EXPR_)                                                     \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 0) { using C = Cfg<128, 256, 32, 4>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1) { using C = Cfg<128, 256, 32, 4, 1>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 2) { using C = Cfg<128, 256, 32, 4, 2>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 3) { using C = Cfg<128, 256, 32, 4, 3>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4) { using C = Cfg<128, 256, 32, 4, 4>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5) { using C = Cfg<128, 256, 32, 4, 5>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1055) { using C = Cfg<128, 256, 32, 4, 1055>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1054) { using C = Cfg<128, 256, 32, 4, 1054>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1044) { using C = Cfg<128, 256, 32, 4, 1044>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1043) { using C = Cfg<128, 256, 32, 4, 1043>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1033) { using C = Cfg<128, 256, 32, 4, 1033>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1166) { using C = Cfg<128, 256, 32, 4, 1166>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1155) { using C = Cfg<128, 256, 32, 4, 1155>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1154) { using C = Cfg<128, 256, 32, 4, 1154>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1144) { using C = Cfg<128, 256, 32, 4, 1144>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1143) { using C = Cfg<128, 256, 32, 4, 1143>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1133) { using C = Cfg<128, 256, 32, 4, 1133>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 2002) { using C = Cfg<128, 256, 32, 4, 2002>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 2003) { using C = Cfg<128, 256, 32, 4, 2003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 2006) { using C = Cfg<128, 256, 32, 4, 2006>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 2102) { using C = Cfg<128, 256, 32, 4, 2102>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 2103) { using C = Cfg<128, 256, 32, 4, 2103>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 2106) { using C = Cfg<128, 256, 32, 4, 2106>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 2012) { using C = Cfg<128, 256, 32, 4, 2012>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 2024) { using C = Cfg<128, 256, 32, 4, 2024>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 2048) { using C = Cfg<128, 256, 32, 4, 2048>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 2148) { using C = Cfg<128, 256, 32, 4, 2148>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 3748) { using C = Cfg<128, 256, 32, 4, 3748>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 3648) { using C = Cfg<128, 256, 32, 4, 3648>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 3448) { using C = Cfg<128, 256, 32, 4, 3448>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 3624) { using C = Cfg<128, 256, 32, 4, 3624>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 102001) { using C = Cfg<128, 256, 32, 4, 102001>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 102002) { using C = Cfg<128, 256, 32, 4, 102002>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 102003) { using C = Cfg<128, 256, 32, 4, 102003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 102006) { using C = Cfg<128, 256, 32, 4, 102006>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 102024) { using C = Cfg<128, 256, 32, 4, 102024>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 103624) { using C = Cfg<128, 256, 32, 4, 103624>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 3106) { using C = Cfg<128, 256, 32, 4, 3106>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 3206) { using C = Cfg<128, 256, 32, 4, 3206>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 3306) { using C = Cfg<128, 256, 32, 4, 3306>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 3406) { using C = Cfg<128, 256, 32, 4, 3406>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 3506) { using C = Cfg<128, 256, 32, 4, 3506>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 3606) { using C = Cfg<128, 256, 32, 4, 3606>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 3706) { using C = Cfg<128, 256, 32, 4, 3706>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5106) { using C = Cfg<128, 256, 32, 4, 5106>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5306) { using C = Cfg<128, 256, 32, 4, 5306>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5206) { using C = Cfg<128, 256, 32, 4, 5206>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5406) { using C = Cfg<128, 256, 32, 4, 5406>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 6006) { using C = Cfg<128, 256, 32, 4, 6006>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 6106) { using C = Cfg<128, 256, 32, 4, 6106>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 6206) { using C = Cfg<128, 256, 32, 4, 6206>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 6306) { using C = Cfg<128, 256, 32, 4, 6306>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 6406) { using C = Cfg<128, 256, 32, 4, 6406>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 6506) { using C = Cfg<128, 256, 32, 4, 6506>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 6606) { using C = Cfg<128, 256, 32, 4, 6606>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 6706) { using C = Cfg<128, 256, 32, 4, 6706>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 6806) { using C = Cfg<128, 256, 32, 4, 6806>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 6906) { using C = Cfg<128, 256, 32, 4, 6906>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 102012) { using C = Cfg<128, 256, 32, 4, 102012>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 102048) { using C = Cfg<128, 256, 32, 4, 102048>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 10000) { using C = Cfg<128, 256, 32, 4, 10000>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 20000) { using C = Cfg<128, 256, 32, 4, 20000>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 40000) { using C = Cfg<128, 256, 32, 4, 40000>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 80000) { using C = Cfg<128, 256, 32, 4, 80000>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 82003) { using C = Cfg<128, 256, 32, 4, 82003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 82006) { using C = Cfg<128, 256, 32, 4, 82006>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1000000) { using C = Cfg<128, 256, 32, 4, 1000000>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 2000000) { using C = Cfg<128, 256, 32, 4, 2000000>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 3000000) { using C = Cfg<128, 256, 32, 4, 3000000>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1002006) { using C = Cfg<128, 256, 32, 4, 1002006>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 2002006) { using C = Cfg<128, 256, 32, 4, 2002006>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 1082003) { using C = Cfg<128, 256, 32, 4, 1082003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5706) { using C = Cfg<128, 256, 32, 4, 5706>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5806) { using C = Cfg<128, 256, 32, 4, 5806>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 105706) { using C = Cfg<128, 256, 32, 4, 105706>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 105806) { using C = Cfg<128, 256, 32, 4, 105806>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 105506) { using C = Cfg<128, 256, 32, 4, 105506>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 105606) { using C = Cfg<128, 256, 32, 4, 105606>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 105603) { using C = Cfg<128, 256, 32, 4, 105603>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5002) { using C = Cfg<128, 256, 32, 4, 5002>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5502) { using C = Cfg<128, 256, 32, 4, 5502>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5602) { using C = Cfg<128, 256, 32, 4, 5602>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5003) { using C = Cfg<128, 256, 32, 4, 5003>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5503) { using C = Cfg<128, 256, 32, 4, 5503>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5603) { using C = Cfg<128, 256, 32, 4, 5603>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5006) { using C = Cfg<128, 256, 32, 4, 5006>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5506) { using C = Cfg<128, 256, 32, 4, 5506>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5606) { using C = Cfg<128, 256, 32, 4, 5606>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5012) { using C = Cfg<128, 256, 32, 4, 5012>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5512) { using C = Cfg<128, 256, 32, 4, 5512>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5612) { using C = Cfg<128, 256, 32, 4, 5612>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5024) { using C = Cfg<128, 256, 32, 4, 5024>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5524) { using C = Cfg<128, 256, 32, 4, 5524>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5624) { using C = Cfg<128, 256, 32, 4, 5624>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5048) { using C = Cfg<128, 256, 32, 4, 5048>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5548) { using C = Cfg<128, 256, 32, 4, 5548>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5648) { using C = Cfg<128, 256, 32, 4, 5648>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5224) { using C = Cfg<128, 256, 32, 4, 5224>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5424) { using C = Cfg<128, 256, 32, 4, 5424>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 5724) { using C = Cfg<128, 256, 32, 4, 5724>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4202) { using C = Cfg<128, 256, 32, 4, 4202>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4402) { using C = Cfg<128, 256, 32, 4, 4402>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4502) { using C = Cfg<128, 256, 32, 4, 4502>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4602) { using C = Cfg<128, 256, 32, 4, 4602>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4203) { using C = Cfg<128, 256, 32, 4, 4203>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4403) { using C = Cfg<128, 256, 32, 4, 4403>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4503) { using C = Cfg<128, 256, 32, 4, 4503>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4603) { using C = Cfg<128, 256, 32, 4, 4603>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4206) { using C = Cfg<128, 256, 32, 4, 4206>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4406) { using C = Cfg<128, 256, 32, 4, 4406>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4506) { using C = Cfg<128, 256, 32, 4, 4506>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4606) { using C = Cfg<128, 256, 32, 4, 4606>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4212) { using C = Cfg<128, 256, 32, 4, 4212>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4412) { using C = Cfg<128, 256, 32, 4, 4412>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4512) { using C = Cfg<128, 256, 32, 4, 4512>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4612) { using C = Cfg<128, 256, 32, 4, 4612>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4224) { using C = Cfg<128, 256, 32, 4, 4224>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4424) { using C = Cfg<128, 256, 32, 4, 4424>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4524) { using C = Cfg<128, 256, 32, 4, 4524>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4624) { using C = Cfg<128, 256, 32, 4, 4624>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4248) { using C = Cfg<128, 256, 32, 4, 4248>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4448) { using C = Cfg<128, 256, 32, 4, 4448>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4548) { using C = Cfg<128, 256, 32, 4, 4548>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4648) { using C = Cfg<128, 256, 32, 4, 4648>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4124) { using C = Cfg<128, 256, 32, 4, 4124>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4324) { using C = Cfg<128, 256, 32, 4, 4324>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 4 && stagger == 4724) { using C = Cfg<128, 256, 32, 4, 4724>; EXPR_; } \
  if (ts.m == 128 && ts.n == 256 && ts.k == 32 && stages == 3 && stagger == 0) { using C = Cfg<128, 256, 32, 3>; EXPR_; } \
  if (ts.m == 128 && ts.n == 128 && ts.k == 32 && stages == 4 && stagger == 0) { using C = Cfg<128, 128, 32, 4>; EXPR_; }
#endif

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
