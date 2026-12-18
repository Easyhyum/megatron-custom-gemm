// throttle_bench: argument handling, timing, NVML power sampling, CSV output.
// Implemented modes: g2s, gemm.  (s2r, mma: not yet.)

#include <numeric>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <nvml.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "g2s_assign.hpp"
#include "kernels.hpp"
#include "smem_layout.hpp"

namespace {

struct Args {
  int gpu = -1;
  std::string mode = "g2s";
  long m = 8192, n = 16384, k = 2048;
  tg::TileShape tile{128, 256, 32};
  int stages = 4;
  int k1 = 1;
  double k2 = 1.0;
  std::string g2s_method = "conflict";
  std::vector<int> g2s_hist;   // gemm mode: explicit per-instruction slot histogram
  int hist_stride = 1;
  std::string perm_file;       // gemm mode: explicit thread permutation (256 integers)
  bool dump_threads = false;
  int freq_trace = 0;          // gemm mode: isolated launches with the frequency monitor on one SM
  std::string freq_out = "ft.bin";
  int single_runs = 0;         // gemm mode: isolated launches (idle before each), max/mean/median/min
  int idle_ms = 400;           // idle before each isolated launch
  double warm_sec = 5;         // continuous warm-up before the isolated launches
  double sm_stagger_us = 0;    // gemm mode: SM stagger step per group (microseconds at 2170 MHz)
  int sm_group = 16;           // SMs (first-wave CTAs) per stagger group
  int perm_ops = 3;            // gemm mode: operands the G2S permutation applies to (1 A, 2 B, 3 both)
  int c_hint = 0;              // gemm mode: L2 eviction priority of the C stores
  int pre = 0;                 // gemm mode (N0): before every launch 1 = flush L2, 2 = read A, 4 = read B (sum)
  bool no_load = false;        // gemm mode diagnostic: main loop without loads
#ifndef TG_DEFAULT_STAGGER
#define TG_DEFAULT_STAGGER 0
#endif
  int stagger = TG_DEFAULT_STAGGER;   // gemm mode: time staggering of the G2S copies
  double sustain_sec = 0;      // gemm mode: continuous run with a per-second clock/power/throughput trace
  double burst_ms = 0, gap_ms = 2000, burst_sec = 20;   // gemm mode: on/off bursts for the oscilloscope (0 = off)
  int burst_launches = 0;      // bursts: exactly this many launches per burst instead of burst_ms (1 = isolated single launches)
  std::string launch_log;      // bursts: file with the time of every launch (B / G / E lines)
  bool cublas = false;         // bursts: run cuBLAS instead of the CUTLASS-based kernel (baseline)
  int iters = 50, warmup = 5;
  bool check = false;
  std::string csv;
  double power_sec = 2.0;   // 0 disables the power phase
};

[[noreturn]] void die(const std::string& msg) {
  std::fprintf(stderr, "throttle_bench: %s\n", msg.c_str());
  std::exit(2);
}

void usage() {
  std::puts(
      "throttle_bench --gpu N [options]\n"
      "  --gpu N                  GPU index (required)\n"
      "  --mode g2s|s2r|mma|gemm  (g2s and gemm are implemented)\n"
      "  --mnk M,N,K              default 8192,16384,2048\n"
      "  --tile MxNxK             128x256x32 (default) or 128x128x32\n"
      "  --stages 2|3|4           default 4\n"
      "  --k1 1|2|3|4|8           G2S multiplier\n"
      "  --k2 1|1.5|2|4           S2R multiplier (selects the swizzle bits of the SMEM layout)\n"
      "  --g2s-method conflict|diverge|control\n"
      "                           diverge: g2s mode only. control: gemm mode only, regroups threads\n"
      "                           across k1 (2|4|8) warps without adding bank conflict\n"
      "  --g2s-hist a,b,...       gemm mode: chunks per bank slot of every cp.async instruction\n"
      "                           (sum 32, e.g. 10,10,6,6); replaces --k1. --hist-stride S spaces the slots\n"
      "  --g2s-perm-file F        gemm mode: thread permutation from a text file (one integer per thread)\n"
      "  --stagger 0|1|2|3|4      gemm mode: when the cp.async of a k-block are issued. 0 stock (all warps\n"
      "                           after MMA step 0), 1 upper half of the warps after the last MMA step,\n"
      "                           2 odd warps late, 3 every warp splits its copies early/late,\n"
      "                           4 blocking: lower half waits for completion, then upper half issues\n"
      "                           5 completion-chained: upper half polls an mbarrier that flips when the\n"
      "                           lower half's copies have landed (non-blocking), issues then\n"
      "  --sustain-sec S          gemm mode: after the measurement run back-to-back for S seconds and print\n"
      "                           one SUST line per second (TFLOPS, clock, power, temperature)\n"
      "                           1TEO split: even warps issue E, odd warps O of their 6 copies early, the\n"
      "                           rest late (1033 = half, 1055 = 5/6 early). T = 1 adds the load-timing trace\n"
      "                           20NN even: copies cut into N = 2|3|6 equal parts issued at N equally\n"
      "                           spaced points of the k-block (21NN adds the trace)\n"
      "  --no-load                gemm mode diagnostic: the main loop issues no cp.async (same code, no\n"
      "                           memory traffic; results are invalid, do not combine with --check)\n"
      "  --pre N                  gemm mode (N0): L2 state before every launch, bit field: 1 = read a 1 GiB\n"
      "                           scratch buffer (flush), 4 = read B, 2 = read A (in this order)\n"
      "  --c-evict off|first|last|normal\n"
      "                           gemm mode: L2 eviction priority hint on the stores of C (default off = stock store)\n"
      "  --dump-threads           gemm mode: print slot and global coordinates of every thread, then exit\n"
      "  --iters 50 --warmup 5\n"
      "  --burst-ms B             gemm mode, oscilloscope pattern: 3 s idle, then launches back to back for B ms and\n"
      "                           idle for --gap-ms G (2000), repeated for --burst-sec S (20). --launch-log FILE gets\n"
      "                           the time of every launch; --cublas runs cuBLAS instead of the kernel (baseline)\n"
      "  --burst-launches N       bursts of exactly N launches instead of --burst-ms (1 = isolated single launches)\n"
      "  --check                  g2s: verify SMEM contents; gemm: compare with cuBLAS (rel err <= 1e-2)\n"
      "  --csv out.csv            append one result row\n"
      "  --power-sec S            seconds of repeated launches for NVML power (default 2, 0 = off)");
}

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string f = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) die("missing value for " + f);
      return argv[++i];
    };
    if (f == "--gpu") a.gpu = std::stoi(val());
    else if (f == "--mode") a.mode = val();
    else if (f == "--mnk") {
      if (std::sscanf(val().c_str(), "%ld,%ld,%ld", &a.m, &a.n, &a.k) != 3) die("--mnk expects M,N,K");
    } else if (f == "--tile") {
      if (std::sscanf(val().c_str(), "%dx%dx%d", &a.tile.m, &a.tile.n, &a.tile.k) != 3) die("--tile expects MxNxK");
    } else if (f == "--stages") a.stages = std::stoi(val());
    else if (f == "--k1") a.k1 = std::stoi(val());
    else if (f == "--k2") a.k2 = std::stod(val());
    else if (f == "--g2s-method") a.g2s_method = val();
    else if (f == "--g2s-hist") {
      std::string v = val(); size_t pos = 0;
      while (pos <= v.size()) {
        size_t e = v.find(',', pos); if (e == std::string::npos) e = v.size();
        a.g2s_hist.push_back(std::stoi(v.substr(pos, e - pos)));
        pos = e + 1;
      }
    } else if (f == "--hist-stride") a.hist_stride = std::stoi(val());
    else if (f == "--g2s-perm-file") a.perm_file = val();
    else if (f == "--dump-threads") a.dump_threads = true;
    else if (f == "--no-load") a.no_load = true;
    else if (f == "--pre") {
      a.pre = std::stoi(val());
#ifndef TG_N0
      if (a.pre) die("--pre is an N0 option: use the n0_bench binary");
#endif
    }
    else if (f == "--c-evict") {
      const std::string v = val();
      a.c_hint = v == "first" ? 1 : v == "last" ? 2 : v == "normal" ? 3 : v == "off" ? 0 : -1;
      if (a.c_hint < 0) die("--c-evict must be off, first, last or normal");
#ifndef TG_N0
      if (a.c_hint) die("--c-evict is an N0 option: use the n0_bench binary");
#endif
    }
    else if (f == "--freq-trace") a.freq_trace = std::stoi(val());
    else if (f == "--freq-out") a.freq_out = val();
    else if (f == "--single-runs") a.single_runs = std::stoi(val());
    else if (f == "--idle-ms") a.idle_ms = std::stoi(val());
    else if (f == "--warm-sec") a.warm_sec = std::stod(val());
    else if (f == "--sm-stagger-us") a.sm_stagger_us = std::stod(val());
    else if (f == "--sm-stagger-group") a.sm_group = std::stoi(val());
    else if (f == "--g2s-perm-ops") { const std::string v = val(); a.perm_ops = v == "a" ? 1 : v == "b" ? 2 : 3; }
    else if (f == "--stagger") a.stagger = std::stoi(val());
    else if (f == "--sustain-sec") a.sustain_sec = std::stod(val());
    else if (f == "--burst-ms") a.burst_ms = std::stod(val());
    else if (f == "--gap-ms") a.gap_ms = std::stod(val());
    else if (f == "--burst-launches") a.burst_launches = std::stoi(val());
    else if (f == "--burst-sec") a.burst_sec = std::stod(val());
    else if (f == "--launch-log") a.launch_log = val();
    else if (f == "--cublas") a.cublas = true;
    else if (f == "--iters") a.iters = std::stoi(val());
    else if (f == "--warmup") a.warmup = std::stoi(val());
    else if (f == "--check") a.check = true;
    else if (f == "--csv") a.csv = val();
    else if (f == "--power-sec") a.power_sec = std::stod(val());
    else if (f == "-h" || f == "--help") { usage(); std::exit(0); }
    else die("unknown argument " + f);
  }
  if (a.gpu < 0) { usage(); die("--gpu is required"); }
  if (a.iters < 1 || a.warmup < 0) die("--iters must be >= 1 and --warmup >= 0");
  if (a.g2s_method != "conflict" && a.g2s_method != "diverge" && a.g2s_method != "control")
    die("--g2s-method must be conflict, diverge (g2s mode) or control (gemm mode)");
  if ((a.tile.k != 32 && a.tile.k != 64) || a.tile.m % 64 || a.tile.n % 64 || a.tile.m <= 0 || a.tile.n <= 0)
    die("tile must be Mx Nx32 with M, N multiples of 64");
  if (a.m % a.tile.m || a.n % a.tile.n || a.k % a.tile.k || a.m <= 0 || a.n <= 0 || a.k <= 0)
    die("M, N, K must be positive multiples of the tile");
  if (!a.perm_file.empty()) {
    if (a.mode != "gemm" || !a.g2s_hist.empty()) die("--g2s-perm-file is for gemm mode, without --g2s-hist");
    const size_t sl = a.perm_file.find_last_of('/');
    a.g2s_method = "file:" + a.perm_file.substr(sl == std::string::npos ? 0 : sl + 1);
    a.k1 = 0;
  }
  if (!a.g2s_hist.empty()) {
    if (a.mode != "gemm") die("--g2s-hist is for gemm mode");
    a.g2s_method = "hist:";
    for (size_t i = 0; i < a.g2s_hist.size(); ++i) a.g2s_method += (i ? "-" : "") + std::to_string(a.g2s_hist[i]);
    if (a.hist_stride != 1) a.g2s_method += "/s" + std::to_string(a.hist_stride);
    a.k1 = 0;
  }
  if (a.mode != "gemm" && a.stagger == TG_DEFAULT_STAGGER) a.stagger = 0;   // compiled-in default is gemm only
  if (a.stagger < 0 || (a.stagger > 5 && a.stagger < 1000) || (a.stagger && a.mode != "gemm")) die("--stagger must be 0..5 or a split code 1TEO (gemm mode)");
  if (a.stagger) a.g2s_method += "+stagger" + std::to_string(a.stagger);
  if (a.no_load) a.g2s_method += "+noload";
  if (a.c_hint) a.g2s_method += a.c_hint == 1 ? "+Cfirst" : a.c_hint == 2 ? "+Clast" : "+Cnormal";
  if (a.perm_ops != 3) a.g2s_method += a.perm_ops == 1 ? "+permA" : "+permB";
  return a;
}

#define CUDA_OK(call)                                                                   \
  do {                                                                                  \
    cudaError_t e_ = (call);                                                            \
    if (e_ != cudaSuccess) die(std::string(#call) + ": " + cudaGetErrorString(e_));     \
  } while (0)

// Deterministic fill so that --check can recompute any source byte on the host.
inline uint32_t fill_word(uint64_t word_index, uint32_t seed) {
  uint64_t x = (word_index + 1) * 0x9E3779B97F4A7C15ull + seed;
  x ^= x >> 29; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 32;
  return uint32_t(x);
}
std::vector<uint32_t> make_fill(size_t bytes, uint32_t seed) {
  std::vector<uint32_t> v(bytes / 4);
  for (size_t i = 0; i < v.size(); ++i) v[i] = fill_word(i, seed);
  return v;
}

// ---- NVML power / clock sampling ------------------------------------------------
struct PowerSampler {
  nvmlDevice_t dev{};
  bool ok = false;
  std::atomic<bool> run{false};
  std::thread th;
  double sum_w = 0, max_w = 0;
  long samples = 0;
  unsigned clock_mhz = 0;

  void init(int cuda_gpu) {
    char bus[64] = {0};
    if (nvmlInit_v2() != NVML_SUCCESS) return;
    if (cudaDeviceGetPCIBusId(bus, sizeof(bus), cuda_gpu) != cudaSuccess) return;
    ok = nvmlDeviceGetHandleByPciBusId_v2(bus, &dev) == NVML_SUCCESS;
  }
  void start() {
    if (!ok) return;
    run = true;
    th = std::thread([this] {
      while (run.load()) {
        unsigned mw = 0, mhz = 0;
        if (nvmlDeviceGetPowerUsage(dev, &mw) == NVML_SUCCESS) {
          double w = mw / 1000.0;
          sum_w += w; max_w = std::max(max_w, w); ++samples;
        }
        if (nvmlDeviceGetClockInfo(dev, NVML_CLOCK_GRAPHICS, &mhz) == NVML_SUCCESS)
          clock_mhz = std::max(clock_mhz, mhz);
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
    });
  }
  void stop() {
    if (!ok || !th.joinable()) return;
    run = false;
    th.join();
  }
  double avg_w() const { return samples ? sum_w / samples : 0.0; }
};

std::string now_string() {
  char buf[32];
  std::time_t t = std::time(nullptr);
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", std::localtime(&t));
  return buf;
}


// ---- sustained run: per-second throughput with NVML clock / power / temperature ----------
template <class Launch>
void sustain(const Args& a, Launch&& launch, double flops) {
  nvmlDevice_t dev{};
  char bus[64] = {0};
  bool ok = nvmlInit_v2() == NVML_SUCCESS && cudaDeviceGetPCIBusId(bus, sizeof(bus), a.gpu) == cudaSuccess &&
            nvmlDeviceGetHandleByPciBusId_v2(bus, &dev) == NVML_SUCCESS;
  std::atomic<bool> run{true};
  std::atomic<int> window{0};
  struct Acc { double clk_sum = 0, clk_min = 1e9, clk_max = 0, p_sum = 0, p_max = 0; long n = 0; };
  std::vector<Acc> acc(size_t(a.sustain_sec) + 8);
  std::thread th([&] {
    while (ok && run.load()) {
      unsigned mhz = 0, mw = 0;
      Acc& c = acc[std::min(size_t(window.load()), acc.size() - 1)];
      if (nvmlDeviceGetClockInfo(dev, NVML_CLOCK_GRAPHICS, &mhz) == NVML_SUCCESS &&
          nvmlDeviceGetPowerUsage(dev, &mw) == NVML_SUCCESS) {
        c.clk_sum += mhz; c.clk_min = std::min(c.clk_min, double(mhz)); c.clk_max = std::max(c.clk_max, double(mhz));
        c.p_sum += mw / 1000.0; c.p_max = std::max(c.p_max, mw / 1000.0); ++c.n;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  });
  std::printf("SUST,sec,tflops,clock_avg_mhz,clock_min_mhz,clock_max_mhz,power_avg_w,power_max_w,temp_c,throttle_reasons\n");
  const auto t0 = std::chrono::steady_clock::now();
  auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  for (int w = 0; secs() < a.sustain_sec; ++w) {
    window = w;
    const double ws = secs();
    long n = 0;
    do {
      for (int i = 0; i < 16; ++i) launch();
      CUDA_OK(cudaDeviceSynchronize());
      n += 16;
    } while (secs() - ws < 1.0);
    const double dt = secs() - ws;
    unsigned temp = 0;
    unsigned long long reasons = 0;
    if (ok) {
      nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &temp);
      nvmlDeviceGetCurrentClocksThrottleReasons(dev, &reasons);
    }
    const Acc& c = acc[std::min(size_t(w), acc.size() - 1)];
    std::printf("SUST,%.1f,%.1f,%.0f,%.0f,%.0f,%.1f,%.1f,%u,0x%llx\n", secs(), flops * n / dt / 1e12,
                c.n ? c.clk_sum / c.n : 0.0, c.n ? c.clk_min : 0.0, c.clk_max, c.n ? c.p_sum / c.n : 0.0, c.p_max,
                temp, reasons);
    std::fflush(stdout);
  }
  run = false;
  th.join();
  if (ok) nvmlShutdown();
}

// ---- on/off bursts for the oscilloscope ---------------------------------------------------------
// 3 s idle, then: launches back to back for burst_ms (at least 2 s when the NVML power matters, it needs about 1.4 s
// to level), idle for gap_ms. Launch log: "B <burst> <unix time of its start, s>" is written and flushed when the burst
// starts (a scope capture is timed on it; "P <unix time>" announces burst 0 three seconds ahead); after the burst "G <burst> <us from the burst start> <launches>", one line
// per synchronisation (host time at which that group of launches had finished), and "E <burst> <ON ms>".
template <class Launch>
void bursts(const Args& a, Launch&& launch, double flops, const char* what) {
  auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  for (int i = 0; i < 8; ++i) launch();
  CUDA_OK(cudaDeviceSynchronize());
  const double c0 = now();
  for (int i = 0; i < 16; ++i) launch();
  CUDA_OK(cudaDeviceSynchronize());
  const double one_us = (now() - c0) * 1e6 / 16;
  const int q = a.burst_launches > 0 ? a.burst_launches : std::max(1, std::min(256, int(1000.0 / one_us)));   // about 1 ms of work per synchronisation
  FILE* lf = a.launch_log.empty() ? nullptr : std::fopen(a.launch_log.c_str(), "w");
  std::printf("BURST %s: one launch %.1f us = %.1f TFLOPS, %d launches per synchronisation; %.0f ms on / %.0f ms off for %.0f s; GPU idle for 3 s first\n",
              what, one_us, flops / one_us / 1e6, q, a.burst_ms, a.gap_ms, a.burst_sec);
  std::fflush(stdout);
  {  // "P <unix time>": planned start of burst 0, announced 3 s ahead so that a capture can be timed on the very first burst
    const auto start = std::chrono::system_clock::now() + std::chrono::seconds(3);
    if (lf) { std::fprintf(lf, "P %.6f\n", std::chrono::duration<double>(start.time_since_epoch()).count()); std::fflush(lf); }
    std::this_thread::sleep_until(start);
  }
  std::vector<double> gend, tf, us;
  long nb = 0;
  const double tend = now() + a.burst_sec;
  while (now() < tend) {
    gend.clear();
    if (lf) {
      std::fprintf(lf, "B %ld %.6f\n", nb, std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count());
      std::fflush(lf);
    }
    const double b0 = now();
    long n = 0;
    do {
      for (int i = 0; i < q; ++i) launch();
      CUDA_OK(cudaDeviceSynchronize());
      n += q;
      gend.push_back((now() - b0) * 1e6);
    } while (a.burst_launches <= 0 && (now() - b0) * 1e3 < a.burst_ms);
    const double on = now() - b0;
    tf.push_back(flops * n / on / 1e12); us.push_back(on * 1e6 / n);
    std::printf("BURST,%ld,%.1f ms,%ld launches,%.1f us per launch,%.1f TFLOPS\n", nb, on * 1e3, n, on * 1e6 / n, tf.back());
    std::fflush(stdout);
    if (lf) {
      for (double g : gend) std::fprintf(lf, "G %ld %.1f %d\n", nb, g, q);
      std::fprintf(lf, "E %ld %.3f\n", nb, on * 1e3);
      std::fflush(lf);
    }
    ++nb;
    if (a.gap_ms > 0) std::this_thread::sleep_for(std::chrono::microseconds(long(a.gap_ms * 1000)));
  }
  if (lf) std::fclose(lf);
  std::sort(tf.begin(), tf.end()); std::sort(us.begin(), us.end());
  std::printf("BURST_SUMMARY kernel=%s bursts=%ld median=%.1f min=%.1f max=%.1f TFLOPS  launch_us=%.1f\n", what, nb,
              tf[tf.size() / 2], tf.front(), tf.back(), us[us.size() / 2]);
}

// ---- isolated launches: warm-up, then N launches, each after an idle period ------------------
template <class Launch>
void single_runs(const Args& a, Launch&& launch, double flops) {
  nvmlDevice_t dev{};
  char bus[64] = {0};
  bool ok = nvmlInit_v2() == NVML_SUCCESS && cudaDeviceGetPCIBusId(bus, sizeof(bus), a.gpu) == cudaSuccess &&
            nvmlDeviceGetHandleByPciBusId_v2(bus, &dev) == NVML_SUCCESS;
  auto clk = [&] { unsigned mhz = 0; if (ok) nvmlDeviceGetClockInfo(dev, NVML_CLOCK_GRAPHICS, &mhz); return mhz; };
  auto pwr = [&] { unsigned mw = 0; if (ok) nvmlDeviceGetPowerUsage(dev, &mw); return mw / 1000.0; };
  auto tmp = [&] { unsigned t = 0; if (ok) nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &t); return t; };
  const auto t0 = std::chrono::steady_clock::now();
  auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  long nw = 0;
  while (secs() < a.warm_sec) { for (int i = 0; i < 16; ++i) launch(); CUDA_OK(cudaDeviceSynchronize()); nw += 16; }
  std::printf("SINGLE warm-up: %.1f s, %ld launches, %.1f TFLOPS, clock %u MHz, power %.1f W, temp %u C\n", secs(), nw,
              flops * nw / secs() / 1e12, clk(), pwr(), tmp());
  cudaEvent_t e0, e1;
  CUDA_OK(cudaEventCreate(&e0)); CUDA_OK(cudaEventCreate(&e1));
  std::vector<double> tf;
  double clk_b = 0, clk_a = 0, p_sum = 0, t_sum = 0;
  std::printf("SINGLE,run,ms,tflops,clock_before_mhz,clock_after_mhz,power_w,temp_c\n");
  for (int i = 0; i < a.single_runs; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(a.idle_ms));
    const unsigned cb = clk();
    CUDA_OK(cudaEventRecord(e0)); launch(); CUDA_OK(cudaEventRecord(e1));
    CUDA_OK(cudaEventSynchronize(e1));
    float ms = 0; CUDA_OK(cudaEventElapsedTime(&ms, e0, e1));
    const unsigned ca = clk(); const double p = pwr(); const unsigned t = tmp();
    const double x = flops / (ms * 1e-3) / 1e12;
    tf.push_back(x); clk_b += cb; clk_a += ca; p_sum += p; t_sum += t;
    std::printf("SINGLE,%d,%.4f,%.1f,%u,%u,%.1f,%u\n", i, ms, x, cb, ca, p, t);
  }
  cudaEventDestroy(e0); cudaEventDestroy(e1);
  std::vector<double> s = tf; std::sort(s.begin(), s.end());
  const double n = double(s.size()), mean = std::accumulate(s.begin(), s.end(), 0.0) / n;
  std::printf("SINGLE_SUMMARY runs=%d idle_ms=%d max=%.1f mean=%.1f median=%.1f min=%.1f TFLOPS  clock_before=%.0f clock_after=%.0f MHz  power=%.1f W  temp=%.1f C\n",
              a.single_runs, a.idle_ms, s.back(), mean, s[s.size() / 2], s.front(), clk_b / n, clk_a / n, p_sum / n, t_sum / n);
  if (ok) nvmlShutdown();
}

// ---- shared measurement / reporting ---------------------------------------------------
struct Result {
  double t_med = 0, t_min = 0;
  double tflops = 0, gbps_total = 0, gbps_per_sm = 0, t_kblock_us = 0;
  double power_avg = 0, power_max = 0;
  long power_samples = 0;
  bool power_ok = false;
  unsigned clock_mhz = 0;
  int wavefront = 0, num_sms = 0;
  tg::LaunchInfo info{};
  std::string check = "-";
};

// warmup, `iters` cudaEvent timings (median / min), then the NVML power phase
template <class Launch>
Result measure(const Args& a, Launch&& launch) {
  Result r;
  cudaEvent_t e0, e1;
  CUDA_OK(cudaEventCreate(&e0));
  CUDA_OK(cudaEventCreate(&e1));
  for (int i = 0; i < a.warmup; ++i) launch();
  CUDA_OK(cudaDeviceSynchronize());
  std::vector<double> ms(a.iters);
  for (int i = 0; i < a.iters; ++i) {
    CUDA_OK(cudaEventRecord(e0));
    launch();
    CUDA_OK(cudaEventRecord(e1));
    CUDA_OK(cudaEventSynchronize(e1));
    float t = 0;
    CUDA_OK(cudaEventElapsedTime(&t, e0, e1));
    ms[i] = t;
  }
  CUDA_OK(cudaGetLastError());
  std::sort(ms.begin(), ms.end());
  r.t_med = (a.iters % 2) ? ms[a.iters / 2] : 0.5 * (ms[a.iters / 2 - 1] + ms[a.iters / 2]);
  r.t_min = ms.front();
  cudaEventDestroy(e0); cudaEventDestroy(e1);

  if (a.power_sec > 0) {
    PowerSampler ps;
    ps.init(a.gpu);
    ps.start();
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < a.power_sec) {
      for (int i = 0; i < 4; ++i) launch();
      CUDA_OK(cudaDeviceSynchronize());
    }
    ps.stop();
    r.power_ok = ps.ok; r.power_avg = ps.avg_w(); r.power_max = ps.max_w;
    r.power_samples = ps.samples; r.clock_mhz = ps.clock_mhz;
    if (ps.ok) nvmlShutdown();
  }
  return r;
}

void report(const Args& a, const Result& r, long num_cta) {
  std::printf("mode=%s mnk=%ld,%ld,%ld tile=%dx%dx%d stages=%d k1=%d k2=%g method=%s wavefront/instr=%d\n",
              a.mode.c_str(), a.m, a.n, a.k, a.tile.m, a.tile.n, a.tile.k, a.stages, a.k1, a.k2,
              a.g2s_method.c_str(), r.wavefront);
  std::printf("  CTAs=%ld threads=%d smem=%zuB blocks/SM=%d SMs=%d\n", num_cta, r.info.threads,
              r.info.smem_bytes, r.info.blocks_per_sm, r.num_sms);
  std::printf("  time median=%.4f ms  min=%.4f ms  (%d iters)\n", r.t_med, r.t_min, a.iters);
  if (a.power_sec > 0) {
    if (r.power_ok) std::printf("  power avg=%.1f W max=%.1f W (%ld samples), clock=%u MHz\n", r.power_avg, r.power_max, r.power_samples, r.clock_mhz);
    else std::printf("  power: NVML not available\n");
  }
}

void write_csv(const Args& a, const Result& r) {
  if (a.csv.empty()) return;
  bool fresh = !std::ifstream(a.csv).good();
  std::FILE* f = std::fopen(a.csv.c_str(), "a");
  if (!f) die("cannot open " + a.csv);
  if (fresh)
    std::fprintf(f, "timestamp,gpu,mode,M,N,K,tile,stages,k1,k2,g2s_method,wavefront_per_instr,iters,"
                    "time_ms_median,time_ms_min,tflops,gbps_total,gbps_per_sm,t_kblock_us,blocks_per_sm,num_sms,"
                    "power_avg_w,power_max_w,clock_mhz,check\n");
  std::fprintf(f, "%s,%d,%s,%ld,%ld,%ld,%dx%dx%d,%d,%d,%g,%s,%d,%d,%.5f,%.5f,%.2f,%.2f,%.3f,%.5f,%d,%d,%.1f,%.1f,%u,%s\n",
               now_string().c_str(), a.gpu, a.mode.c_str(), a.m, a.n, a.k, a.tile.m, a.tile.n, a.tile.k,
               a.stages, a.k1, a.k2, a.g2s_method.c_str(), r.wavefront, a.iters, r.t_med, r.t_min, r.tflops,
               r.gbps_total, r.gbps_per_sm, r.t_kblock_us, r.info.blocks_per_sm, r.num_sms, r.power_avg,
               r.power_max, r.clock_mhz, r.check.c_str());
  std::fclose(f);
}

// ---- g2s mode -----------------------------------------------------------------------
int run_g2s(const Args& a) {
  const tg::TileShape& ts = a.tile;
  int bits_even = 3, bits_odd = 3;
  if (!tg::k2_to_swizzle_bits(a.k2, bits_even, bits_odd)) die("--k2 must be 1, 1.5, 2 or 4");

  if (a.g2s_method == "control") die("--g2s-method control is for gemm mode");
  const bool diverge = a.g2s_method == "diverge";
  // diverge keeps the conflict-free assignment and splits each instruction into k1 issues
  tg::G2SAssignment asg = tg::make_g2s_assignment(ts, diverge ? 1 : a.k1);
  if (diverge && a.k1 != 1 && a.k1 != 2 && a.k1 != 3 && a.k1 != 4 && a.k1 != 8) die("--k1 must be 1, 2, 3, 4 or 8");
  const int wavefront = diverge ? 4 * a.k1 : asg.max_wavefront;

  tg::LaunchInfo info{};
  if (!tg::g2s_prepare(ts, a.stages, asg.n_a, asg.n_b, &info))
    die("no g2s kernel for this tile/stages (or it does not fit in SMEM)");

  cudaDeviceProp prop{};
  CUDA_OK(cudaGetDeviceProperties(&prop, a.gpu));
  const int num_sms = prop.multiProcessorCount;

  const int grid_m = int(a.m / ts.m), grid_n = int(a.n / ts.n);
  const long num_cta = long(grid_m) * grid_n;
  const uint32_t kblocks = uint32_t(a.k / ts.k);
  const size_t a_bytes = size_t(a.m) * a.k * 2, b_bytes = size_t(a.n) * a.k * 2;

  std::vector<uint32_t> ha = make_fill(a_bytes, 1), hb = make_fill(b_bytes, 2);
  uint8_t *da = nullptr, *db = nullptr, *ddump = nullptr;
  uint16_t* dtable = nullptr;
  CUDA_OK(cudaMalloc(&da, a_bytes));
  CUDA_OK(cudaMalloc(&db, b_bytes));
  CUDA_OK(cudaMalloc(&dtable, asg.table.size() * sizeof(uint16_t)));
  CUDA_OK(cudaMemcpy(da, ha.data(), a_bytes, cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(db, hb.data(), b_bytes, cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(dtable, asg.table.data(), asg.table.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

  tg::G2SParams p{};
  p.a = da; p.b = db;
  p.ld_a_bytes = uint64_t(a.k) * 2; p.ld_b_bytes = uint64_t(a.k) * 2;
  p.table = dtable; p.dump = nullptr;
  p.tile_m = ts.m; p.tile_n = ts.n; p.tile_k = ts.k;
  p.kblocks = kblocks;
  p.bits_even = bits_even; p.bits_odd = bits_odd;
  p.diverge_groups = diverge ? a.k1 : 1;
  p.grid_m = grid_m;

  // ---- optional correctness check of layout + assignment ---------------------------------
  std::string check_result = "-";
  if (a.check) {
    const size_t per_cta = size_t(a.stages) * ts.stage_bytes();
    const size_t dump_bytes = size_t(num_cta) * per_cta;
    CUDA_OK(cudaMalloc(&ddump, dump_bytes));
    CUDA_OK(cudaMemset(ddump, 0xA5, dump_bytes));
    tg::G2SParams pc = p;
    pc.dump = ddump;
    tg::g2s_launch(ts, a.stages, pc, grid_m, grid_n, nullptr);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<uint8_t> hd(dump_bytes);
    CUDA_OK(cudaMemcpy(hd.data(), ddump, dump_bytes, cudaMemcpyDeviceToHost));
    CUDA_OK(cudaFree(ddump));

    const uint8_t* A = reinterpret_cast<const uint8_t*>(ha.data());
    const uint8_t* B = reinterpret_cast<const uint8_t*>(hb.data());
    const int cpm = ts.chunks_per_mrow();
    size_t bad = 0, checked = 0;
    for (int iy = 0; iy < grid_n; ++iy)
      for (int ix = 0; ix < grid_m; ++ix) {
        const uint8_t* cta = hd.data() + (size_t(iy) * grid_m + ix) * per_cta;
        for (int s = 0; s < a.stages; ++s) {
          if (uint32_t(s) >= kblocks) continue;   // buffer never written
          // last k-block that landed in buffer s
          const uint32_t kb = ((kblocks - 1 - s) / a.stages) * a.stages + s;
          const uint32_t bits = tg::swizzle_bits_for_stage(s, bits_even, bits_odd);
          const uint8_t* st = cta + size_t(s) * ts.stage_bytes();
          for (int region = 0; region < 2; ++region) {
            const int chunks = region ? ts.b_chunks() : ts.a_chunks();
            const uint8_t* dst = st + (region ? ts.a_bytes() : 0);
            const uint8_t* src = region ? B : A;
            const size_t row0 = region ? size_t(iy) * ts.n : size_t(ix) * ts.m;
            for (int pc_ = 0; pc_ < chunks; ++pc_) {
              uint32_t lin = tg::phys_to_linear_chunk(pc_, bits);
              size_t off = (row0 + lin / cpm) * size_t(a.k) * 2 + size_t(kb) * ts.k * 2 +
                           size_t(lin % cpm) * tg::kChunkBytes;
              bad += std::memcmp(dst + size_t(pc_) * tg::kChunkBytes, src + off, tg::kChunkBytes) != 0;
              ++checked;
            }
          }
        }
      }
    check_result = bad == 0 ? "PASS" : "FAIL";
    std::printf("check: %s (%zu / %zu chunks wrong)\n", check_result.c_str(), bad, checked);
  }

  auto launch = [&] { tg::g2s_launch(ts, a.stages, p, grid_m, grid_n, nullptr); };
  Result r = measure(a, launch);
  r.wavefront = wavefront;
  r.check = check_result;
  r.info = info;
  r.num_sms = num_sms;

  const double total_bytes = double(num_cta) * kblocks * ts.stage_bytes();
  const double sec = r.t_med * 1e-3;
  r.gbps_total = total_bytes / sec / 1e9;
  const long concurrent = std::min<long>(num_cta, long(num_sms) * info.blocks_per_sm);
  const long busy_sms = std::min<long>(num_sms, (num_cta + info.blocks_per_sm - 1) / info.blocks_per_sm);
  r.gbps_per_sm = r.gbps_total / busy_sms;
  // wall time one CTA spends per k-block (prologue/epilogue included, they are tiny here)
  r.t_kblock_us = sec * 1e6 * double(concurrent) / (double(num_cta) * kblocks);

  report(a, r, num_cta);
  std::printf("  G2S %.1f GB/s total, %.2f GB/s per SM, %.4f us per k-block\n", r.gbps_total,
              r.gbps_per_sm, r.t_kblock_us);
  write_csv(a, r);

  cudaFree(da); cudaFree(db); cudaFree(dtable);
  return check_result == "FAIL" ? 1 : 0;
}

// ---- gemm mode ----------------------------------------------------------------------
// BF16 with values in (-1, 1): top 16 bits of the float, rounded to nearest even
std::vector<uint16_t> make_bf16(size_t n, uint32_t seed) {
  std::vector<uint16_t> v(n);
  for (size_t i = 0; i < n; ++i) {
    float f = float(fill_word(i, seed) >> 8) * (2.0f / 16777216.0f) - 1.0f;
    uint32_t u; std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    v[i] = uint16_t(u >> 16);
  }
  return v;
}
inline float bf16_to_float(uint16_t h) {
  uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f;
}

int run_gemm(const Args& a) {
  const tg::TileShape& ts = a.tile;
  if (a.k2 != 1.0) die("gemm mode runs the stock CUTLASS SMEM layout: only --k2 1 is available");
  const bool from_file = !a.perm_file.empty();
  const bool hist = !a.g2s_hist.empty() || from_file;
  const bool control = !hist && a.g2s_method.rfind("control", 0) == 0;
  if (!hist && a.g2s_method.rfind("conflict", 0) != 0 && !control) die("gemm mode supports --g2s-method conflict or control");

  tg::LaunchInfo info{};
  if (!tg::cgemm_prepare(ts, a.stages, &info, a.stagger))
    die("no gemm kernel for this tile/stages (128x256x32 with 3 or 4 stages, 128x128x32 with 4)");

  // G2S thread permutation for the main loop, derived from CUTLASS's own SMEM layout
  std::vector<int> slots = tg::cgemm_thread_slots(ts, a.stages);
  if (slots.empty()) die("SMEM layout has no per-thread bank slot; cannot build the k1 permutation");
  if (a.dump_threads) {
    auto g = tg::cgemm_thread_global(ts, a.stages);
    for (size_t t = 0; t < slots.size(); ++t) {
      std::printf("%zu %d", t, slots[t]);
      for (int v : g[t]) std::printf(" %d", v);
      std::printf("\n");
    }
    return 0;
  }
  tg::ThreadPerm tp;
  if (from_file) {
    std::ifstream in(a.perm_file);
    std::vector<int> v; int x;
    while (in >> x) v.push_back(x);
    if (v.size() != slots.size()) die("permutation file must hold one integer per thread");
    std::vector<int> seen(v.size(), 0);
    tp.perm.resize(v.size());
    tp.min_wavefront = 1 << 30;
    for (size_t w = 0; w < v.size() / 32; ++w) {
      int per[tg::kSlotsPerRow] = {0};
      for (int l = 0; l < 32; ++l) {
        const int t = v[w * 32 + l];
        if (t < 0 || size_t(t) >= v.size() || seen[t]++) die("permutation file is not a bijection");
        tp.perm[w * 32 + l] = uint16_t(t);
        per[slots[t]]++;
      }
      const int wf = *std::max_element(per, per + tg::kSlotsPerRow);
      tp.max_wavefront = std::max(tp.max_wavefront, wf);
      tp.min_wavefront = std::min(tp.min_wavefront, wf);
    }
  } else
  try {
    // control: regroup across k1 source warps without adding bank conflict
    tp = hist ? tg::make_hist_perm(slots, a.g2s_hist, a.hist_stride)
       : control ? tg::make_control_perm(slots, a.k1) : tg::make_thread_perm(slots, a.k1);
  } catch (const std::exception& e) { die(e.what()); }
  const int want = control ? 4 : 4 * a.k1;
  if (from_file) {
  } else if (hist) {
    if (tp.max_wavefront != *std::max_element(a.g2s_hist.begin(), a.g2s_hist.end()) || tp.min_wavefront != tp.max_wavefront)
      die("thread permutation does not give the requested histogram");
  } else if (tp.max_wavefront != want || tp.min_wavefront != want) die("thread permutation does not give the requested wavefront");

  cudaDeviceProp prop{};
  CUDA_OK(cudaGetDeviceProperties(&prop, a.gpu));
  const int grid_m = int(a.m / ts.m), grid_n = int(a.n / ts.n);
  const long num_cta = long(grid_m) * grid_n;
  const uint32_t kblocks = uint32_t(a.k / ts.k);
  const size_t a_bytes = size_t(a.m) * a.k * 2, b_bytes = size_t(a.n) * a.k * 2, c_bytes = size_t(a.m) * a.n * 2;

  std::vector<uint16_t> ha = make_bf16(size_t(a.m) * a.k, 1), hb = make_bf16(size_t(a.n) * a.k, 2);
  uint8_t *da = nullptr, *db = nullptr, *dc = nullptr;
  uint16_t* dperm = nullptr;
  CUDA_OK(cudaMalloc(&da, a_bytes));
  CUDA_OK(cudaMalloc(&db, b_bytes));
  CUDA_OK(cudaMalloc(&dc, c_bytes));
  CUDA_OK(cudaMalloc(&dperm, tp.perm.size() * sizeof(uint16_t)));
  CUDA_OK(cudaMemcpy(da, ha.data(), a_bytes, cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(db, hb.data(), b_bytes, cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(dperm, tp.perm.data(), tp.perm.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemset(dc, 0, c_bytes));

  tg::CGemmArgs p{};
  p.a = da; p.b = db; p.c = dc;
  p.m = int(a.m); p.n = int(a.n); p.k = int(a.k);
  p.stagger = a.stagger;
  p.no_load = a.no_load;
  p.c_hint = a.c_hint;
  p.perm_ops = a.perm_ops;
  p.sm_ticks = unsigned(a.sm_stagger_us * 2170.0 + 0.5); p.sm_group = unsigned(a.sm_group);
  {
    cudaDeviceProp pr{};
    CUDA_OK(cudaGetDeviceProperties(&pr, a.gpu));
    p.sm_first = unsigned(pr.multiProcessorCount);
  }
  if (a.no_load && a.check) die("--no-load produces invalid results; drop --check");
  unsigned long long* dstats = nullptr;
  const bool bw_trace = (a.stagger / 100000) % 10 == 1;
  const int ph_trace = (a.stagger / 1000000) % 10;
  const size_t dstats_bytes = bw_trace ? size_t(num_cta) * 8 * 128 * 8 : size_t(num_cta) * 4 * 8 + 256;
  CUDA_OK(cudaMalloc(&dstats, dstats_bytes));
  CUDA_OK(cudaMemset(dstats, 0, dstats_bytes));
  p.stats = dstats;
  p.thread_perm = (a.k1 == 1 && !control && !hist) ? nullptr : dperm;   // k1 = 1 is the unmodified CUTLASS path

#ifdef TG_N0
  void* dflush = nullptr;
  const size_t flush_bytes = size_t(1) << 30;
  if (a.pre & 1) { CUDA_OK(cudaMalloc(&dflush, flush_bytes)); CUDA_OK(cudaMemset(dflush, 1, flush_bytes)); }
  // --pre: state of the L2 cache at the start of the launch. The read kernels run before the launch
  // on the same stream (inside the timed interval only as far as the events of measure() go: see README)
  auto launch = [&] {
    if (a.pre & 1) tg::touch_launch(dflush, flush_bytes);
    if (a.pre & 4) tg::touch_launch(db, b_bytes);
    if (a.pre & 2) tg::touch_launch(da, a_bytes);
    tg::cgemm_launch(ts, a.stages, p, nullptr);
  };
#else
  auto launch = [&] { tg::cgemm_launch(ts, a.stages, p, nullptr); };
#endif
  const double flops = 2.0 * double(a.m) * double(a.n) * double(a.k);

  // ---- --check: compare with cuBLAS BF16 (FP32 compute) -------------------------------------
  std::string check_result = "-";
  if (a.check) {
    launch();
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<uint16_t> got(size_t(a.m) * a.n), ref(size_t(a.m) * a.n);
    CUDA_OK(cudaMemcpy(got.data(), dc, c_bytes, cudaMemcpyDeviceToHost));

    // Row-major C[M,N] = A B^T is, in cuBLAS column-major terms, C'(N x M) = B'^T(N x K) A'(K x M)
    uint8_t* dref = nullptr;
    CUDA_OK(cudaMalloc(&dref, c_bytes));
    cublasHandle_t h;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) die("cublasCreate failed");
    const float one = 1.f, zero = 0.f;
    auto ref_gemm = [&] {
      cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, int(a.n), int(a.m), int(a.k), &one,
                                       db, CUDA_R_16BF, int(a.k), da, CUDA_R_16BF, int(a.k), &zero,
                                       dref, CUDA_R_16BF, int(a.n), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
      if (st != CUBLAS_STATUS_SUCCESS) die("cublasGemmEx failed: " + std::to_string(int(st)));
    };
    ref_gemm();
    CUDA_OK(cudaDeviceSynchronize());
    CUDA_OK(cudaMemcpy(ref.data(), dref, c_bytes, cudaMemcpyDeviceToHost));
    // cuBLAS time for context
    std::vector<double> ct;
    cudaEvent_t e0, e1;
    CUDA_OK(cudaEventCreate(&e0)); CUDA_OK(cudaEventCreate(&e1));
    for (int i = 0; i < 12; ++i) {
      CUDA_OK(cudaEventRecord(e0)); ref_gemm(); CUDA_OK(cudaEventRecord(e1));
      CUDA_OK(cudaEventSynchronize(e1));
      float t = 0; CUDA_OK(cudaEventElapsedTime(&t, e0, e1));
      if (i >= 2) ct.push_back(t);
    }
    std::sort(ct.begin(), ct.end());
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cublasDestroy(h);
    CUDA_OK(cudaFree(dref));

    double max_err = 0, max_ref = 0;
    for (size_t i = 0; i < got.size(); ++i) {
      double g = bf16_to_float(got[i]), r = bf16_to_float(ref[i]);
      if (!(std::isfinite(g))) { max_err = INFINITY; break; }
      max_err = std::max(max_err, std::fabs(g - r));
      max_ref = std::max(max_ref, std::fabs(r));
    }
    const double rel = max_err / (max_ref + 1e-30);
    check_result = rel <= 1e-2 ? "PASS" : "FAIL";
    std::printf("check: %s (max rel err %.3e vs cuBLAS; cuBLAS median %.4f ms = %.1f TFLOPS)\n",
                check_result.c_str(), rel, ct[ct.size() / 2], flops / (ct[ct.size() / 2] * 1e-3) / 1e12);
  }

  Result r = measure(a, launch);
  r.wavefront = tp.max_wavefront;
  if (a.stagger == 5) {
    unsigned long long hs[2] = {0, 0};
    CUDA_OK(cudaMemcpy(hs, dstats, 16, cudaMemcpyDeviceToHost));
    std::printf("  stagger 5 polls: early copies already done %.2f%% (%llu hit, %llu miss)\n",
                100.0 * double(hs[0]) / double(hs[0] + hs[1] ? hs[0] + hs[1] : 1), hs[0], hs[1]);
  }
  r.check = check_result;
  r.info = info;
  r.num_sms = prop.multiProcessorCount;
  const double sec = r.t_med * 1e-3;
  r.tflops = flops / sec / 1e12;
  const long concurrent = std::min<long>(num_cta, long(r.num_sms) * info.blocks_per_sm);
  r.t_kblock_us = sec * 1e6 * double(concurrent) / (double(num_cta) * kblocks);
  if (ph_trace == 1 || ph_trace == 2 || ph_trace == 4 || ph_trace == 5 || ph_trace >= 6) {   // 4 (N0), 6 - 8 (N1): start and end in globaltimer ns
    // SM phase: per CTA kernel start, end of k-blocks 16 and 48, main loop end (clock64 ticks)
    std::vector<unsigned long long> t(size_t(num_cta) * 4);
    CUDA_OK(cudaMemcpy(t.data(), dstats, t.size() * 8, cudaMemcpyDeviceToHost));
    const std::string fn = "ph_" + std::to_string(a.stagger) + ".bin";
    if (FILE* f = std::fopen(fn.c_str(), "wb")) {
      std::fwrite(t.data(), 8, t.size(), f);
      std::fclose(f);
      std::printf("PH trace written to %s (t_kblock_us=%.5f tflops=%.2f)\n", fn.c_str(), r.t_kblock_us, r.tflops);
    }
  }
  if (bw_trace) {
    // bandwidth trace: raw records of the last launch, see tg_bw_poll in mma_multistage_throttled.h
    std::vector<unsigned long long> t(size_t(num_cta) * 8 * 128);
    CUDA_OK(cudaMemcpy(t.data(), dstats, t.size() * 8, cudaMemcpyDeviceToHost));
    const std::string fn = "bw_" + std::to_string(a.stagger) + ".bin";
    if (FILE* f = std::fopen(fn.c_str(), "wb")) {
      std::fwrite(t.data(), 8, t.size(), f);
      std::fclose(f);
      std::printf("BW trace written to %s (t_kblock_us=%.5f tflops=%.2f)\n", fn.c_str(), r.t_kblock_us, r.tflops);
    }
  }
  if (a.stagger >= 2100 && a.stagger < 2200) {
    unsigned long long t[20];
    CUDA_OK(cudaMemcpy(t, dstats, sizeof(t), cudaMemcpyDeviceToHost));
    const double n = double(t[0] ? t[0] : 1), period = t[1] / n;
    std::printf("TRACE period=%.1f ticks (%.3f us), second MMA step ends at %.3f of the k-block\n", period,
                r.t_kblock_us, t[3] / n / period);
    const double at[4] = {1.0, 1.0 + t[3] / n / period, 2.0, 2.0 + t[3] / n / period};
    for (int j = 0; j < 4; ++j)
      std::printf("TRACE whole stage landed %.2f k-block (%.3f us) after its first issue: %.2f%%\n", at[j],
                  at[j] * r.t_kblock_us, 100.0 * double(t[4 + j]) / double(t[8 + j] ? t[8 + j] : 1));
  }
  if (a.stagger >= 1100 && a.stagger < 2000) {
    unsigned long long t[20];
    CUDA_OK(cudaMemcpy(t, dstats, sizeof(t), cudaMemcpyDeviceToHost));
    const double n = double(t[0] ? t[0] : 1), period = t[1] / n;
    const double kb_us = r.t_kblock_us;
    const double ns = kb_us * 1000.0 / period;   // ns per %clock64 tick (from the wall time)
    const double off1 = t[3] / n;                         // late issue point, ticks after the early one
    std::printf("TRACE period=%.1f ticks (%.3f us), late issue point at %.3f of the k-block (%.3f us)\n",
                period, kb_us, off1 / period, off1 * ns / 1000.0);
    const double early_at[4] = {off1, period, period + off1, 2 * period};
    const double late_at[4] = {period - off1, period, 2 * period - off1, 2 * period};
    for (int j = 0; j < 4; ++j)
      std::printf("TRACE early group: %.3f us after issue (%.2f k-block) complete %.2f%%\n", early_at[j] * ns / 1000.0,
                  early_at[j] / period, 100.0 * double(t[4 + j]) / double(t[8 + j] ? t[8 + j] : 1));
    for (int j = 0; j < 4; ++j)
      std::printf("TRACE late group:  %.3f us after issue (%.2f k-block) complete %.2f%%\n", late_at[j] * ns / 1000.0,
                  late_at[j] / period, 100.0 * double(t[12 + j]) / double(t[16 + j] ? t[16 + j] : 1));
  }

  report(a, r, num_cta);
  std::printf("  GEMM %.1f TFLOPS, %.4f us per k-block\n", r.tflops, r.t_kblock_us);
  write_csv(a, r);
  if (a.freq_trace > 0) {
    // one SM runs the monitor (its SMEM request keeps GEMM CTAs off that SM), the GEMM runs on the rest
    const int n = 1600; const unsigned step = 4096;
    const size_t mon_smem = 8 * 1024;  // GEMM CTA (98,368 B) no longer fits on that SM (102,400 B)
    if (!tg::freqmon_prepare(mon_smem)) die("frequency monitor: SMEM request refused");
    unsigned long long *dmon = nullptr, *dt0 = nullptr;
    CUDA_OK(cudaMalloc(&dmon, size_t(n) * 16)); CUDA_OK(cudaMalloc(&dt0, 8));
    cudaStream_t sm, sg;
    CUDA_OK(cudaStreamCreate(&sm)); CUDA_OK(cudaStreamCreate(&sg));
    tg::CGemmArgs pf = p; pf.t0 = dt0; pf.sm_first = p.sm_first - 1;
    const auto w0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() < a.warm_sec) {
      for (int i = 0; i < 16; ++i) launch();
      CUDA_OK(cudaDeviceSynchronize());
    }
    cudaEvent_t e0, e1;
    CUDA_OK(cudaEventCreate(&e0)); CUDA_OK(cudaEventCreate(&e1));
    FILE* f = std::fopen(a.freq_out.c_str(), "wb");
    if (!f) die("cannot open " + a.freq_out);
    std::vector<unsigned long long> h(size_t(n) * 2 + 4);
    for (int i = 0; i < a.freq_trace; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(a.idle_ms));
      tg::freqmon_launch(dmon, n, step, mon_smem, sm);
      {  // let the monitor record ~100 us of idle clock before the GEMM starts
        const auto h0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - h0).count() < 100.0) {}
      }
      CUDA_OK(cudaEventRecord(e0, sg));
      tg::cgemm_launch(ts, a.stages, pf, sg);
      CUDA_OK(cudaEventRecord(e1, sg));
      CUDA_OK(cudaEventSynchronize(e1));
      CUDA_OK(cudaStreamSynchronize(sm));
      float ms = 0; CUDA_OK(cudaEventElapsedTime(&ms, e0, e1));
      CUDA_OK(cudaMemcpy(h.data() + 4, dmon, size_t(n) * 16, cudaMemcpyDeviceToHost));
      CUDA_OK(cudaMemcpy(h.data(), dt0, 8, cudaMemcpyDeviceToHost));
      h[1] = (unsigned long long)(double(ms) * 1e6); h[2] = n; h[3] = step;
      std::fwrite(h.data(), 8, h.size(), f);
    }
    std::fclose(f);
    std::printf("FREQ trace: %d runs written to %s (per run: t0 ns, kernel ns, n, step, n x (globaltimer ns, clock64))\n",
                a.freq_trace, a.freq_out.c_str());
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaStreamDestroy(sm); cudaStreamDestroy(sg);
    cudaFree(dmon); cudaFree(dt0);
  }
  if (a.burst_ms > 0 || a.burst_launches > 0) {
    if (a.cublas) {   // baseline: the same product with cuBLAS (see --check for the argument order)
      cublasHandle_t h;
      if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) die("cublasCreate failed");
      const float one = 1.f, zero = 0.f;
      auto cb = [&] {
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, int(a.n), int(a.m), int(a.k), &one, db, CUDA_R_16BF, int(a.k), da,
                     CUDA_R_16BF, int(a.k), &zero, dc, CUDA_R_16BF, int(a.n), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
      };
      bursts(a, cb, flops, "cuBLAS");
      cublasDestroy(h);
    } else {
      bursts(a, launch, flops, a.stagger == 0 ? "CUTLASS" : ("stagger" + std::to_string(a.stagger)).c_str());
    }
  }
  if (a.single_runs > 0) single_runs(a, launch, flops);
  if (a.sustain_sec > 0) sustain(a, launch, flops);

  cudaFree(da); cudaFree(db); cudaFree(dc); cudaFree(dperm);
  return check_result == "FAIL" ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  Args a = parse(argc, argv);
  int ndev = 0;
  CUDA_OK(cudaGetDeviceCount(&ndev));
  if (a.gpu >= ndev) die("--gpu " + std::to_string(a.gpu) + " not visible (" + std::to_string(ndev) + " devices)");
  CUDA_OK(cudaSetDevice(a.gpu));

  if (a.mode == "g2s") return run_g2s(a);
  if (a.mode == "gemm") return run_gemm(a);
  if (a.mode == "s2r" || a.mode == "mma") die("mode " + a.mode + " is not implemented yet");
  die("unknown --mode " + a.mode);
}
