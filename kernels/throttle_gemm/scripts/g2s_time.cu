// G2S breakdown micro-benchmark (companion of breakdown_time.cu, which covers S2R and MMA).
// One CTA per SM, 8 warps, one "stage" = what the 128x256x32 GEMM tile loads per k-block:
// 6 cp.async (16 B per lane) per thread = 24,576 B into a 4-stage SMEM pipeline, 4 chunks per
// bank slot per instruction (k1 = 1), source rows of 64 B (K = 32 BF16) like the A/B operands.
//
// It measures what the in-GEMM traces cannot separate:
//   1. exposed cost: cycles to issue a stage, to issue + land it alone, and the max pipelined rate
//   2. cost added to a GEMM-like stage (64 mma, with or without interleaved ldmatrix)
//   3. landing profile of a stage (mbarrier per warp and instruction; one barrier test per stage at
//      a rotating position, like the bandwidth trace of the GEMM, because polling more often slows
//      the loop several times) alone / under MMA / under S2R + MMA
//   4. all of it against the source footprint (how far back the same line was last read), which
//      moves the source from L2 to DRAM
//
// build: nvcc -O3 -std=c++17 -gencode=arch=compute_120a,code=sm_120a scripts/g2s_time.cu -o build/g2s_time
// run:   build/g2s_time [gpu]
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>
#define MMA(d, a, b) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]))
#define LD4(r0, r1, r2, r3, addr) asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" \
  : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr))

static int kSMs = 0;                                       // SM count of the GPU in use, set in main (host only; the kernel reads p.sms)
constexpr int kWarps = 8, kInstr = 6;          // cp.async per thread per stage
constexpr unsigned kStageBytes = 24576, kStages = 4;
constexpr unsigned kRows = 384;                             // 64 B source rows per stage
constexpr unsigned kBarBytes = kWarps * kStages * kInstr * 8;
constexpr unsigned kSmem = kStages * kStageBytes + kBarBytes;   // 99,840 B: one CTA per SM

enum { kNone = 0, kMma = 1, kInter = 2 };                   // LOAD: what runs while the copies are in flight
enum { kPlain = 0, kLand = 1, kIssue = 2 };                 // TRACE: nothing / landing samples / issue and wait time
constexpr int kPos = 16;                                    // poll positions per stage

struct P {
  const unsigned char* src;   // kSMs * kRows * pitch bytes
  unsigned long long* out;    // [cta][warp] cycles of the loop; TRACE kIssue: [2][cta][warp] cycles issuing, waiting
  unsigned* lat;              // TRACE kLand: [cta][warp][iteration] = cycles since the polled stage was issued << 1 | landed
  int iters;
  unsigned dcyc;              // TRACE kLand without load: the poll of position s is s * dcyc cycles after the issue;
                              // G2S 2: idle cycles per stage
  unsigned period;            // the same source line comes back every `period` iterations; pitch = 64 * period
  unsigned zero;
  int sms;                    // SM count (kSMs): offset of the second half of out
};

__device__ __forceinline__ unsigned long long clk() {
  unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t;
}

// LOAD  kNone / kMma (2 x 32 mma per iteration) / kInter (the same with one ldmatrix.x4 per 4 mma)
// G2S   0 = no copies (control), 1 = one stage per iteration, 2 = control: every warp idles dcyc cycles instead
// DEPTH 0 = every stage is drained before the next is issued, 2 = commit + wait_group 2 (the GEMM
//       back-pressure: a stage has 2 iterations to land)
template <int LOAD, int G2S, int DEPTH, int TRACE>
__global__ void k(P p) {
  extern __shared__ __align__(128) unsigned char smem[];
  const unsigned sbase = unsigned(__cvta_generic_to_shared(smem));
  const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const bool lane0 = lane == 0;
  for (unsigned i = threadIdx.x; i < kStages * kStageBytes / 4; i += blockDim.x) ((unsigned*)smem)[i] = 0x3f803f80u;
  const unsigned bar0 = sbase + kStages * kStageBytes + warp * (kStages * kInstr * 8);
  if (lane0) {
    for (unsigned i = 0; i < kStages * kInstr; ++i)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar0 + 8u * i), "r"(32) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  unsigned a[4][4], b[8][2], chk = 0; float d[32][4];
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) a[i][j] = 0x3f803f80u + p.zero;
  for (int i = 0; i < 8; ++i) for (int j = 0; j < 2; ++j) b[i][j] = 0x3f803f80u + p.zero;
  for (int i = 0; i < 32; ++i) for (int j = 0; j < 4; ++j) d[i][j] = 0.f;
  const int iters = p.iters + int(p.zero);

  // lane -> chunk of instruction j: 4 SMEM rows x 8 slots (4 chunks per bank slot); a 128 B SMEM row
  // holds two 64 B source rows that are `pitch` apart in global memory
  const unsigned pitch = 64u * p.period;
  const unsigned char* const src0 = p.src + size_t(blockIdx.x) * kRows * pitch + (lane % 4) * 16;
  unsigned drow[kInstr], grow[kInstr], koff = 0;
  for (int j = 0; j < kInstr; ++j) {
    const unsigned r = (unsigned(j) * kWarps + warp) * 4 + lane / 8;
    drow[j] = r * 128 + (lane % 8) * 16;
    grow[j] = r * 2 + (lane % 8) / 4;
  }
  unsigned* const lat = p.lat + size_t(blockIdx.x * kWarps + warp) * size_t(p.iters);

  // Landing trace: one barrier test per stage. The position inside the stage is st % 16 (a constant in
  // each of the 16 unrolled stage bodies); the polled stage (newest or the one before) and instruction
  // rotate every 16 stages. The host rebuilds (age, instruction) from the indices.
  int st = 0;                       // stage = iteration index
  const unsigned rot0 = blockIdx.x * 5u + warp;
  unsigned long long tc = 0, to = 0, issue_cyc = 0, wait_cyc = 0;
  auto poll = [&] {
    const unsigned q = ((unsigned(st) >> 4) + rot0) % (DEPTH == 2 ? 2u * kInstr : unsigned(kInstr));
    const unsigned age = q / kInstr, j = q % kInstr;
    const int s = st - int(age);
    if (s < 0) return;
    const unsigned long long dt = clk() - (age ? to : tc);
    unsigned ok;
    asm volatile("{ .reg .pred q; mbarrier.test_wait.parity.shared::cta.b64 q, [%1], %2; selp.u32 %0, 1, 0, q; }"
                 : "=r"(ok) : "r"(bar0 + 8u * ((unsigned(s) & 3u) * kInstr + j)), "r"((unsigned(s) >> 2) & 1u) : "memory");
    if (lane0) lat[st] = unsigned(dt << 1) | ok;
  };

  auto issue = [&] {
    const unsigned dst0 = sbase + (unsigned(st) & 3u) * kStageBytes;
    const unsigned char* const s0 = src0 + koff;
    koff += 64u; if (koff == pitch) koff = 0;
    #pragma unroll
    for (int j = 0; j < kInstr; ++j) {
      asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" :: "r"(dst0 + drow[j]), "l"(s0 + size_t(grow[j]) * pitch) : "memory");
      if (TRACE == kLand)
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar0 + 8u * ((unsigned(st) & 3u) * kInstr + j)) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  // S2R reads the stage slot after the one being written (the GEMM reads stage i while i + 3 is written)
  auto addr = [&](int i) { return sbase + ((unsigned(st) + 1u) & 3u) * kStageBytes + ((warp * 8u + unsigned(st) * 8u + unsigned(i)) & 31u) * 512u + lane * 16u; };
  // h0: index of the step's first mma inside the stage; pos: mma index after which the poll goes (-1 none)
  // (both are types, so every instantiation has them as constants whether or not it is inlined: a position
  // chosen at run time costs a compare per mma.sync)
  auto step = [&](auto h0_tag, auto pos_tag) {
    constexpr int h0 = decltype(h0_tag)::value, pos = decltype(pos_tag)::value;
    if (LOAD == kMma) {
      for (int m = 0; m < 4; ++m) for (int n = 0; n < 8; ++n) { MMA(d[m * 8 + n], a[m], b[n]); if (h0 + m * 8 + n == pos) poll(); }
    } else if (LOAD == kInter) {   // one ldmatrix after every 4 mma.sync (operands of the next step)
      unsigned na[4][4], nb[8][2];
      for (int m = 0; m < 4; ++m) for (int n = 0; n < 8; ++n) {
        MMA(d[m * 8 + n], a[m], b[n]);
        if (n == 3) { LD4(na[m][0], na[m][1], na[m][2], na[m][3], addr(m)); }
        if (n == 7) { LD4(nb[2 * m][0], nb[2 * m][1], nb[2 * m + 1][0], nb[2 * m + 1][1], addr(4 + m)); }
        if (h0 + m * 8 + n == pos) poll();
      }
      for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) a[i][j] = na[i][j];
      for (int i = 0; i < 8; ++i) for (int j = 0; j < 2; ++j) b[i][j] = nb[i][j];
      chk ^= a[0][0];
    }
  };
  // GEMM order at the stage boundary: issue, commit, wait for the stage that is due, sync, 2 MMA steps
  auto stage = [&](auto pos_tag) {
    constexpr int pos = decltype(pos_tag)::value;
    const unsigned long long ti = clk();
    if (G2S == 1) issue();
    if (G2S == 2) { while (clk() - ti < p.dcyc) {} }
    if (TRACE == kLand) { to = tc; tc = ti; }
    if (TRACE == kIssue) issue_cyc += clk() - ti;
    if (TRACE == kLand && LOAD == kNone) {            // no MMA stream to count positions with: spin on the clock
      const unsigned long long until = ti + (unsigned long long)(pos) * p.dcyc;
      while (clk() < until) {}
      poll();
    }
    if (G2S == 1) {
      const unsigned long long tw = clk();
      if (DEPTH == 2) asm volatile("cp.async.wait_group 2;" ::: "memory");
      else if (LOAD == kNone) asm volatile("cp.async.wait_all;" ::: "memory");
      if (TRACE == kIssue) wait_cyc += clk() - tw;
    }
    constexpr int mpos = TRACE == kLand ? pos * (64 / kPos) + (64 / kPos - 1) : -1;
    step(std::integral_constant<int, 0>{}, std::integral_constant<int, mpos>{});
    step(std::integral_constant<int, 32>{}, std::integral_constant<int, mpos>{});
    if (G2S == 1 && DEPTH == 0 && LOAD != kNone) asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
  };

  const unsigned long long t0 = clk();
  for (st = 0; st < iters; ++st) {
    if (TRACE == kLand) {
      switch (st & (kPos - 1)) {
#define TG_POS(q) case q: stage(std::integral_constant<int, q>{}); break;
        TG_POS(0) TG_POS(1) TG_POS(2) TG_POS(3) TG_POS(4) TG_POS(5) TG_POS(6) TG_POS(7)
        TG_POS(8) TG_POS(9) TG_POS(10) TG_POS(11) TG_POS(12) TG_POS(13) TG_POS(14) TG_POS(15)
#undef TG_POS
      }
    } else {
      stage(std::integral_constant<int, -1>{});
    }
  }
  const unsigned long long t1 = clk();
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  float s = 0; for (int j = 0; j < 32; ++j) for (int i = 0; i < 4; ++i) s += d[j][i];
  if (lane0) p.out[blockIdx.x * kWarps + warp] = TRACE == kIssue ? issue_cyc : t1 - t0;
  if (lane0 && TRACE == kIssue) p.out[(p.sms + blockIdx.x) * kWarps + warp] = wait_cyc;
  p.out[p.sms * kWarps + (blockIdx.x * 256 + threadIdx.x) % 64] = (unsigned long long)__float_as_uint(s) + chk;
}

struct Bufs { unsigned char* src; unsigned long long* out; unsigned* lat; };
constexpr int kIters = 4000;
static double footprint_mb(unsigned period, int grid) { return double(grid) * kRows * 64.0 * period / 1e6; }
static double median(std::vector<double> c) { std::sort(c.begin(), c.end()); return c[c.size() / 2]; }

// returns the median cycles per stage; dcyc: poll spacing of the trace without load
template <int LOAD, int G2S, int DEPTH, int TRACE>
double run(const char* name, const Bufs& bf, unsigned period, int grid = kSMs, unsigned dcyc = 0) {
  P p{bf.src, bf.out, bf.lat, kIters, dcyc, period, 0, kSMs};
  cudaFuncSetAttribute(k<LOAD, G2S, DEPTH, TRACE>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem);
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  float ms = 0;
  for (int r = 0; r < 2; ++r) {
    cudaEventRecord(e0);
    k<LOAD, G2S, DEPTH, TRACE><<<grid, kWarps * 32, kSmem>>>(p);
    cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&ms, e0, e1);
  }
  if (cudaGetLastError() != cudaSuccess) { std::printf("%-32s launch failed\n", name); return 0; }
  std::vector<unsigned long long> h(2 * kSMs * kWarps);
  cudaMemcpy(h.data(), bf.out, h.size() * 8, cudaMemcpyDeviceToHost);
  std::vector<double> c, w;
  for (int i = 0; i < grid * kWarps; ++i) { c.push_back(double(h[i]) / kIters); w.push_back(double(h[kSMs * kWarps + i]) / kIters); }
  const double cyc = median(c);
  char fp[32]; if (G2S == 1) std::snprintf(fp, sizeof fp, "%5.0f MB", footprint_mb(period, grid)); else std::snprintf(fp, sizeof fp, "       -");
  std::printf("%-32s grid=%3d src=%s: ", name, grid, fp);
  if (TRACE == kIssue) {
    std::printf("%7.1f cycles per stage in the 6 cp.async + commit, %7.1f in the wait\n", cyc, median(w));
    return cyc;
  }
  const double mhz = cyc * kIters / (ms * 1e3);                // loop cycles / wall time (includes launch overhead)
  std::printf("%8.1f cycles per stage (min %.1f max %.1f)", cyc, *std::min_element(c.begin(), c.end()), *std::max_element(c.begin(), c.end()));
  if (G2S == 1 && LOAD == kNone) std::printf("  -> %.1f GB/s per SM at %.0f MHz", kStageBytes / (cyc / mhz * 1e-6) / 1e9, mhz);
  std::printf("\n");
  if (TRACE != kLand) return cyc;

  // landed share of a stage against the time since its issue, in bins of 1/8 stage
  std::vector<unsigned> l(size_t(grid) * kWarps * kIters);
  cudaMemcpy(l.data(), bf.lat, l.size() * 4, cudaMemcpyDeviceToHost);
  constexpr int kBins = 20;                                    // 2.5 stages
  static double hit[kInstr][kBins], cnt[kInstr][kBins];
  for (auto& r : hit) for (auto& x : r) x = 0;
  for (auto& r : cnt) for (auto& x : r) x = 0;
  const unsigned nq = DEPTH == 2 ? 2u * kInstr : unsigned(kInstr);
  for (int g = 0; g < grid; ++g) for (int wp = 0; wp < kWarps; ++wp)
    for (int it = 64; it < kIters; ++it) {
      const unsigned v = l[(size_t(g) * kWarps + wp) * kIters + it];
      const unsigned q = ((unsigned(it) >> 4) + unsigned(g) * 5u + unsigned(wp)) % nq;
      const int bin = int((v >> 1) / (cyc / 8));
      if (bin >= kBins) continue;
      hit[q % kInstr][bin] += v & 1u; cnt[q % kInstr][bin] += 1;
    }
  double F[kBins]; int last = 0;
  for (int bn = 0; bn < kBins; ++bn) {
    double f = 0; int n = 0;
    for (int j = 0; j < kInstr; ++j) if (cnt[j][bn] > 0) { f += hit[j][bn] / cnt[j][bn]; ++n; }
    F[bn] = n == kInstr ? f / n : -1;
    if (F[bn] >= 0) last = bn;
  }
  std::printf("    landed %% by 1/8 stage after issue:");
  for (int bn = 0; bn <= last; ++bn) { if (F[bn] < 0) std::printf("   -"); else std::printf(" %3.0f", 100 * F[bn]); }
  auto cross = [&](double f) {   // bin centers, linear interpolation
    double pt = 0, pf = 0;
    for (int bn = 0; bn <= last; ++bn) {
      if (F[bn] < 0) continue;
      const double t = (bn + 0.5) / 8;
      if (F[bn] >= f) return pt + (t - pt) * (f - pf) / (F[bn] - pf > 0 ? F[bn] - pf : 1);
      pt = t; pf = F[bn];
    }
    return -1.0;
  };
  std::printf("\n    50 %% landed after %.2f stage (%.0f cycles), 90 %% after %.2f (%.0f), 99 %% after %.2f (%.0f)\n",
              cross(.5), cross(.5) * cyc, cross(.9), cross(.9) * cyc, cross(.99), cross(.99) * cyc);
  return cyc;
}

int main(int argc, char** argv) {
  if (argc > 1) cudaSetDevice(std::atoi(argv[1]));
  { int dev = 0; cudaGetDevice(&dev); cudaDeviceProp dp; cudaGetDeviceProperties(&dp, dev); kSMs = dp.multiProcessorCount; std::printf("GPU: %s, SMs=%d\n", dp.name, kSMs); }
  Bufs bf{};
  const size_t src_bytes = size_t(kSMs) * kRows * 64 * 256;
  if (cudaMalloc(&bf.src, src_bytes) != cudaSuccess) { std::puts("cudaMalloc failed"); return 1; }
  cudaMalloc(&bf.out, 2 * kSMs * kWarps * 8 + 64 * 8);
  cudaMalloc(&bf.lat, size_t(kSMs) * kWarps * kIters * 4);
  cudaMemset(bf.src, 0x3f, src_bytes);
  // the same source line comes back every `period` stages: footprint kSMs x 384 rows x 64 B x period
  const unsigned hot = 4, cold = 256;                         // 18 MB and 1.18 GB

  std::puts("== 1. G2S alone (cycles per stage of 24,576 B; median over CTA x warp) ==");
  run<kNone, 1, 0, kPlain>("drained", bf, hot, 1);
  run<kNone, 1, 2, kPlain>("pipelined", bf, hot, 1);
  const double c_dr = run<kNone, 1, 0, kPlain>("drained", bf, hot);
  for (unsigned per : {4u, 16u, 24u, 32u, 48u, 64u, 256u}) run<kNone, 1, 2, kPlain>("pipelined", bf, per);
  run<kNone, 1, 2, kIssue>("pipelined, issue/wait split", bf, hot);

  std::puts("== 2. GEMM-like stage (issue, commit, wait_group 2, sync, 64 mma) with and without G2S ==");
  run<kMma, 0, 2, kPlain>("64 mma", bf, hot);
  for (unsigned idle : {100u, 200u, 400u}) { char nm[48]; std::snprintf(nm, sizeof nm, "64 mma + %u-cycle idle", idle); run<kMma, 2, 2, kPlain>(nm, bf, hot, kSMs, idle); }
  run<kMma, 1, 2, kPlain>("64 mma + G2S", bf, hot);
  run<kMma, 1, 2, kIssue>("64 mma + G2S, split", bf, hot);
  run<kMma, 1, 2, kPlain>("64 mma + G2S", bf, cold);
  run<kInter, 0, 2, kPlain>("64 mma + 16 ld", bf, hot);
  for (unsigned idle : {100u, 200u, 400u, 800u, 1600u}) { char nm[48]; std::snprintf(nm, sizeof nm, "64 mma + 16 ld + %u-cycle idle", idle); run<kInter, 2, 2, kPlain>(nm, bf, hot, kSMs, idle); }
  run<kInter, 2, 2, kIssue>("  (idle really spent, 400)", bf, hot, kSMs, 400);
  run<kInter, 1, 2, kPlain>("64 mma + 16 ld + G2S", bf, hot);
  run<kInter, 1, 2, kIssue>("64 mma + 16 ld + G2S, split", bf, hot);
  run<kInter, 1, 2, kPlain>("64 mma + 16 ld + G2S", bf, cold);
  run<kInter, 1, 2, kIssue>("64 mma + 16 ld + G2S, split", bf, cold);

  std::puts("== 3. landing profile (one barrier test per stage; the traced loop is the one timed here) ==");
  run<kNone, 1, 0, kLand>("alone, drained", bf, hot, 1, 96);
  run<kNone, 1, 0, kLand>("alone, drained", bf, hot, kSMs, unsigned(c_dr / 12));
  run<kMma, 1, 2, kLand>("under MMA", bf, hot);
  run<kInter, 1, 2, kLand>("under S2R + MMA", bf, hot);
  return 0;
}
