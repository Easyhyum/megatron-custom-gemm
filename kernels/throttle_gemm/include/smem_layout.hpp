// SMEM layout shared by all throttle_bench modes (host and device code).
//
// One pipeline stage holds an A tile [tileM x tileK] and a B tile [tileN x tileK],
// both BF16 with K contiguous. Everything is counted in 16-byte chunks (8 BF16
// along K = one ldmatrix row = one cp.async of 16B).
//
//   SMEM row   : 128 B = 8 slots of 16 B. The slot index is the bank group
//                (32 banks x 4 B = 128 B), so two chunks with the same physical
//                slot always collide and chunks in different slots never do.
//   linear     : chunk = m * chunks_per_mrow + kc      (m = matrix row, kc = K chunk)
//                row r = chunk / 8, logical slot l = chunk % 8
//   swizzle    : physical slot p = l XOR (r & ((1 << bits) - 1))   (involution)
//
// With tileK = 32 a matrix row is 64 B, so one SMEM row holds two matrix rows.
#pragma once
#include <cstdint>

#if defined(__CUDACC__)
#define TG_HD __host__ __device__ __forceinline__
#else
#define TG_HD inline
#endif

namespace tg {

constexpr int kChunkBytes = 16;
constexpr int kSlotsPerRow = 8;
constexpr int kRowBytes = kChunkBytes * kSlotsPerRow;   // 128
constexpr int kMaxSwizzleBits = 3;

struct TileShape {
  int m, n, k;     // thread block tile (elements)
  constexpr int chunks_per_mrow() const { return k * 2 / kChunkBytes; }
  constexpr int a_chunks() const { return m * chunks_per_mrow(); }
  constexpr int b_chunks() const { return n * chunks_per_mrow(); }
  constexpr int a_bytes() const { return a_chunks() * kChunkBytes; }
  constexpr int b_bytes() const { return b_chunks() * kChunkBytes; }
  constexpr int stage_bytes() const { return a_bytes() + b_bytes(); }
  constexpr int a_rows() const { return a_chunks() / kSlotsPerRow; }   // SMEM rows
  constexpr int b_rows() const { return b_chunks() / kSlotsPerRow; }
  constexpr int warps() const { return (m / 64) * (n / 64); }          // warp tile 64 x 64
  constexpr int threads() const { return warps() * 32; }
};

// logical <-> physical slot (same function both ways)
TG_HD uint32_t swizzle_slot(uint32_t row, uint32_t slot, uint32_t bits) {
  return slot ^ (row & ((1u << bits) - 1u));
}

// A "physical chunk id" is row * 8 + physical_slot; its byte offset inside the
// operand region of a stage is id * 16, independent of the swizzle.
TG_HD uint32_t phys_chunk_to_smem_offset(uint32_t phys_chunk) { return phys_chunk * kChunkBytes; }

// physical chunk id -> linear (logical) chunk index for a given swizzle
TG_HD uint32_t phys_to_linear_chunk(uint32_t phys_chunk, uint32_t bits) {
  uint32_t row = phys_chunk / kSlotsPerRow, p = phys_chunk % kSlotsPerRow;
  return row * kSlotsPerRow + swizzle_slot(row, p, bits);
}

// linear chunk -> byte offset from the tile origin in global memory, for an
// operand stored with K contiguous and `ld_bytes` between matrix rows.
// The caller adds kblock * tileK * 2.
TG_HD uint64_t linear_chunk_to_global_offset(uint32_t chunk, uint32_t log2_chunks_per_mrow,
                                              uint64_t ld_bytes) {
  uint32_t m = chunk >> log2_chunks_per_mrow;
  uint32_t kc = chunk & ((1u << log2_chunks_per_mrow) - 1u);
  return uint64_t(m) * ld_bytes + uint64_t(kc) * kChunkBytes;
}

// S2R multiplier k2 -> swizzle bits per pipeline buffer (even, odd buffer index).
// k2 = 1.5 alternates 3 and 2 bits; writer and reader both select by buffer index.
inline bool k2_to_swizzle_bits(double k2, int& bits_even, int& bits_odd) {
  if (k2 == 1.0) { bits_even = bits_odd = 3; return true; }
  if (k2 == 1.5) { bits_even = 3; bits_odd = 2; return true; }
  if (k2 == 2.0) { bits_even = bits_odd = 2; return true; }
  if (k2 == 4.0) { bits_even = bits_odd = 1; return true; }
  return false;
}

TG_HD uint32_t swizzle_bits_for_stage(uint32_t stage, uint32_t bits_even, uint32_t bits_odd) {
  return (stage & 1u) ? bits_odd : bits_even;
}

}  // namespace tg
