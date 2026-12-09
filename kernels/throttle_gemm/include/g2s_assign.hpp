// G2S thread -> chunk assignment for each k1 (host side; the kernel only reads
// the resulting table).
//
// One cp.async instruction = 32 lanes x 16 B. The SMEM layout is untouched; only
// which lane copies which chunk changes. The number of chunks that land on the
// same physical slot (bank group) within one instruction is its wavefront count:
//
//   k1 = 1 :  4 rows x 8 slots          -> 4 per slot
//   k1 = 2 :  8 rows x 4 slots          -> 8
//   k1 = 3 :  3 slots with 12, 12, 8    -> 12
//   k1 = 4 : 16 rows x 2 slots          -> 16
//   k1 = 8 : 32 rows x 1 slot           -> 32
//
// Table format: entry[thread * (nA + nB) + j] = physical chunk id (row * 8 + slot)
// inside the A region for j < nA, inside the B region otherwise.
#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "smem_layout.hpp"

namespace tg {

// Physical chunk for instruction `i`, lane `t` of a region with `rows` SMEM rows.
inline uint32_t g2s_chunk(int k1, int rows, int i, int t) {
  int row, slot;
  if (k1 == 3) {
    // Per slot column: rows [0, 3R/4) are cut into pieces of 12, rows [3R/4, R) into pieces of 8.
    // Instruction i = (a = i % 4, q = i / 4) takes the q-th 12-piece of columns 2a and 2a+1
    // and one 8-piece from a third column.
    int a = i % 4, q = i / 4;
    if (t < 24) {
      slot = 2 * a + t / 12;
      row = 12 * q + t % 12;
    } else {
      slot = (2 * a + 2 + (q % 2)) % 8;
      row = rows * 3 / 4 + 8 * (q / 2) + (t - 24);
    }
  } else {
    int slots_per = kSlotsPerRow / k1;       // 8, 4, 2, 1
    int rows_per = 32 / slots_per;           // 4, 8, 16, 32
    int block = i / k1, part = i % k1;
    row = block * rows_per + t / slots_per;
    slot = part * slots_per + t % slots_per;
  }
  return uint32_t(row * kSlotsPerRow + slot);
}

struct G2SAssignment {
  int n_a = 0, n_b = 0;            // cp.async instructions per thread for A and B
  std::vector<uint16_t> table;     // [threads][n_a + n_b]
  int max_wavefront = 0;           // largest per-slot chunk count over all instructions
  int min_wavefront = 0;
};

inline G2SAssignment make_g2s_assignment(const TileShape& ts, int k1) {
  if (k1 != 1 && k1 != 2 && k1 != 3 && k1 != 4 && k1 != 8)
    throw std::invalid_argument("k1 must be one of 1, 2, 3, 4, 8");
  const int warps = ts.warps(), threads = ts.threads();
  G2SAssignment out;
  out.min_wavefront = 1 << 30;
  auto check_region = [&](int rows, const char* name) {
    int instr = rows * kSlotsPerRow / 32;
    if (rows % 32 != 0 || instr % warps != 0)
      throw std::invalid_argument(std::string("tile not supported for G2S assignment: ") + name);
    return instr / warps;
  };
  out.n_a = check_region(ts.a_rows(), "A");
  out.n_b = check_region(ts.b_rows(), "B");
  const int per = out.n_a + out.n_b;
  out.table.assign(size_t(threads) * per, 0);

  auto fill = [&](int rows, int n, int col0) {
    std::vector<uint8_t> seen(size_t(rows) * kSlotsPerRow, 0);
    for (int i = 0; i < n * warps; ++i) {
      int w = i % warps, j = i / warps;
      int per_slot[kSlotsPerRow] = {0};
      for (int t = 0; t < 32; ++t) {
        uint32_t c = g2s_chunk(k1, rows, i, t);
        if (c >= seen.size() || seen[c]) throw std::logic_error("G2S assignment is not a permutation");
        seen[c] = 1;
        per_slot[c % kSlotsPerRow]++;
        out.table[size_t(w * 32 + t) * per + col0 + j] = uint16_t(c);
      }
      int wf = *std::max_element(per_slot, per_slot + kSlotsPerRow);
      out.max_wavefront = std::max(out.max_wavefront, wf);
      out.min_wavefront = std::min(out.min_wavefront, wf);
    }
  };
  fill(ts.a_rows(), out.n_a, 0);
  fill(ts.b_rows(), out.n_b, out.n_a);
  return out;
}

// ---- CUTLASS-based GEMM: thread permutation ----------------------------------------------
// In the CUTLASS SMEM layout every thread writes all its chunks to one bank slot
// (`slots[t]`, from cgemm_thread_slots). Thread t of the kernel issues the copies of
// thread perm[t], so choosing which source threads sit together in a warp sets the
// per-slot chunk count of every cp.async instruction:
//
//   k1 = 1 : identity                       4 per slot
//   k1 = 2 : 4 slots x 8 threads            8
//   k1 = 3 : slots with 12, 12, 8 threads  12
//   k1 = 4 : 2 slots x 16 threads          16
//   k1 = 8 : 1 slot  x 32 threads          32
//
// Source threads are taken from warps as close as possible to the executing warp, which
// keeps the global-memory footprint of an instruction as compact as the grouping allows.
struct ThreadPerm {
  std::vector<uint16_t> perm;   // [threads]
  int max_wavefront = 0, min_wavefront = 0;
};

// Builds the permutation from demand[w][s] = number of source threads of slot s that
// executing warp w takes. Source threads come from warps as close as possible to w.
inline ThreadPerm perm_from_demand(const std::vector<int>& slots, const std::vector<std::vector<int>>& demand) {
  const int threads = int(slots.size()), warps = threads / 32;
  ThreadPerm out;
  out.perm.assign(threads, 0);
  std::vector<uint8_t> used(threads, 0);
  {
    for (int w = 0; w < warps; ++w) {
      int lane = 0;
      for (int s = 0; s < kSlotsPerRow; ++s) {
        // nearest source warps first: w, w^1, then the rest of its group of k1, then anything
        for (int need = demand[w][s], dist = 0; need > 0; ++dist) {
          if (dist >= warps) throw std::invalid_argument("k1 not realizable with this tile (too few warps)");
          const int sw = w ^ dist;
          if (sw >= warps) continue;
          for (int l = 0; l < 32 && need > 0; ++l) {
            const int t = sw * 32 + l;
            if (!used[t] && slots[t] == s) {
              used[t] = 1;
              out.perm[w * 32 + lane++] = uint16_t(t);
              --need;
            }
          }
        }
      }
      if (lane != 32) throw std::logic_error("thread permutation: warp not filled");
    }
  }
  // verify: bijection, and per-instruction slot histogram
  std::vector<uint8_t> seen(threads, 0);
  out.min_wavefront = 1 << 30;
  for (int w = 0; w < warps; ++w) {
    int per_slot[kSlotsPerRow] = {0};
    for (int l = 0; l < 32; ++l) {
      const int t = out.perm[w * 32 + l];
      if (seen[t]) throw std::logic_error("thread permutation is not a bijection");
      seen[t] = 1;
      per_slot[slots[t]]++;
    }
    const int wf = *std::max_element(per_slot, per_slot + kSlotsPerRow);
    out.max_wavefront = std::max(out.max_wavefront, wf);
    out.min_wavefront = std::min(out.min_wavefront, wf);
  }
  return out;
}


inline ThreadPerm make_thread_perm(const std::vector<int>& slots, int k1) {
  if (k1 != 1 && k1 != 2 && k1 != 3 && k1 != 4 && k1 != 8)
    throw std::invalid_argument("k1 must be one of 1, 2, 3, 4, 8");
  const int threads = int(slots.size()), warps = threads / 32;
  if (threads == 0 || threads % 32) throw std::invalid_argument("bad thread slot table");
  // demand[w][s]: how many source threads of slot s executing warp w takes
  std::vector<std::vector<int>> demand(warps, std::vector<int>(kSlotsPerRow, 0));
  for (int w = 0; w < warps; ++w) {
    if (k1 == 3) {
      demand[w][w % 8] += 12;
      demand[w][(w + 1) % 8] += 12;
      demand[w][(w + 2) % 8] += 8;
    } else {
      const int nslots = kSlotsPerRow / k1;
      for (int i = 0; i < nslots; ++i) demand[w][((w % k1) * nslots + i) % kSlotsPerRow] += 32 / nslots;
    }
  }
  if (k1 == 1) {
    ThreadPerm out;
    out.perm.resize(threads);
    for (int t = 0; t < threads; ++t) out.perm[t] = uint16_t(t);
    out.max_wavefront = out.min_wavefront = 4;
    return out;
  }
  return perm_from_demand(slots, demand);
}

// Arbitrary per-instruction slot histogram, e.g. {10, 10, 6, 6}: every warp copies
// hist[i] chunks into slot (w + i * stride) % 8. Rotating by the warp index uses each
// slot's 32 threads exactly once when there are 8 warps (or the histogram is periodic).
inline ThreadPerm make_hist_perm(const std::vector<int>& slots, const std::vector<int>& hist, int stride = 1) {
  const int threads = int(slots.size()), warps = threads / 32;
  if (threads == 0 || threads % 32) throw std::invalid_argument("bad thread slot table");
  if (hist.empty() || int(hist.size()) > kSlotsPerRow) throw std::invalid_argument("histogram needs 1..8 entries");
  int sum = 0;
  for (int h : hist) { if (h < 0) throw std::invalid_argument("negative histogram entry"); sum += h; }
  if (sum != 32) throw std::invalid_argument("histogram entries must sum to 32");
  std::vector<std::vector<int>> demand(warps, std::vector<int>(kSlotsPerRow, 0));
  std::vector<int> total(kSlotsPerRow, 0);
  for (int w = 0; w < warps; ++w)
    for (size_t i = 0; i < hist.size(); ++i) {
      const int s = (w + int(i) * stride) % kSlotsPerRow;
      demand[w][s] += hist[i];
      total[s] += hist[i];
    }
  for (int s = 0; s < kSlotsPerRow; ++s)
    if (total[s] != threads / kSlotsPerRow) throw std::invalid_argument("histogram not realizable with this tile/stride");
  return perm_from_demand(slots, demand);
}

// Control for the experiment: same kind of regrouping (each warp copies chunks that belong
// to `spread` different source warps, so the global-memory pattern is disturbed the same
// way) but every instruction still has 4 chunks per slot, i.e. no added bank conflict.
inline ThreadPerm make_control_perm(const std::vector<int>& slots, int spread) {
  const int threads = int(slots.size()), warps = threads / 32;
  if (spread != 2 && spread != 4 && spread != 8) throw std::invalid_argument("control spread must be 2, 4 or 8");
  if (warps % spread) throw std::invalid_argument("control spread does not divide the warp count");
  ThreadPerm out;
  out.perm.assign(threads, 0);
  std::vector<uint8_t> seen(threads, 0);
  out.min_wavefront = 1 << 30;
  for (int w = 0; w < warps; ++w) {
    int per_slot[kSlotsPerRow] = {0};
    for (int l = 0; l < 32; ++l) {
      // lanes come in 4 octets that each hold all 8 slots; octet o is taken from another warp
      const int step = spread >= 4 ? spread / 4 : 1;   // spread 8 reaches every other warp
      const int sw = (w / spread) * spread + (w + (l / 8) * step) % spread;
      const int t = sw * 32 + l;
      if (seen[t]) throw std::logic_error("control permutation is not a bijection");
      seen[t] = 1;
      out.perm[w * 32 + l] = uint16_t(t);
      per_slot[slots[t]]++;
    }
    const int wf = *std::max_element(per_slot, per_slot + kSlotsPerRow);
    out.max_wavefront = std::max(out.max_wavefront, wf);
    out.min_wavefront = std::min(out.min_wavefront, wf);
  }
  return out;
}

}  // namespace tg
