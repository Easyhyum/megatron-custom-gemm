// C0 benchmark: times one flash_attn 2.7.4 attention launch (training forward, training backward or decode step) and
// prints a checksum of the output. The same file is compiled twice: against the original sources (bench_base) and
// against C0/src (bench_c0). Setup code is the same as spike_check/spike.cu.
//   bench <fwd|bwd|dec> <B> <S> [--reps 50] [--layers 8] [--mem-gb 90% of GPU memory]
#include "flash_fwd_launch_template.h"
#include "flash_bwd_launch_template.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <functional>
#include <vector>
#include <algorithm>
#include <cmath>
#include <unistd.h>
using namespace FLASH_NAMESPACE;
using T = cutlass::bfloat16_t;
using FT = Flash_fwd_kernel_traits<128, 128, 64, 4, false, false, T>;            // training forward
using BT = Flash_bwd_kernel_traits<128, 64, 64, 8, 4, 2, 2, true, false, T>;     // training backward
using DT = Flash_fwd_kernel_traits<128, 64, 128, 4, false, false, T>;            // decode (split-KV)
static const int H = 16, D = 128; static void* g_out; static size_t g_out_bytes;
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now().time_since_epoch()).count(); }
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error: %s (%s)\n", cudaGetErrorString(e_), #x); exit(1); } } while (0)
static void* rnd_alloc(size_t elems) {   // bf16 tensor with pseudo-random values in [-0.5, 0.5): 32 MB from the host, then doubled on the device
  void* p; CK(cudaMalloc(&p, elems * 2)); size_t c = std::min(elems, (size_t)1 << 24); std::vector<__nv_bfloat16> h(c); static unsigned x = 1;
  for (auto& e : h) { x = x * 1664525u + 1013904223u; e = __float2bfloat16(((x >> 8) & 0xffff) / 65536.f - 0.5f); }
  CK(cudaMemcpy(p, h.data(), c * 2, cudaMemcpyHostToDevice));
  for (size_t done = c; done < elems; ) { size_t m = std::min(done, elems - done); CK(cudaMemcpy((char*)p + done * 2, p, m * 2, cudaMemcpyDeviceToDevice)); done += m; }
  return p; }
static int num_splits_heuristic(int bhm, int num_SMs, int num_n_blocks, int max_splits) {   // copy of flash_api.cpp
  if (bhm >= 0.8f * num_SMs) return 1;
  max_splits = std::min({max_splits, num_SMs, num_n_blocks}); float max_eff = 0.f; std::vector<float> eff;
  auto cd = [](int a, int b) { return (a + b - 1) / b; }; auto ok = [&](int n) { return n == 1 || cd(num_n_blocks, n) != cd(num_n_blocks, n - 1); };
  for (int n = 1; n <= max_splits; n++) { if (!ok(n)) { eff.push_back(0.f); continue; } float w = float(bhm * n) / num_SMs, e = w / ceil(w); max_eff = std::max(max_eff, e); eff.push_back(e); }
  for (int n = 1; n <= max_splits; n++) { if (ok(n) && eff[n - 1] >= 0.85 * max_eff) return n; }
  return 1; }
template<bool Split> static void launch_dec(dim3 g, Flash_fwd_params& P) {
  auto k = &flash_fwd_splitkv_kernel<DT, false, false, false, false, true, false, Split, true>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, DT::kSmemSize); k<<<g, DT::kNThreads, DT::kSmemSize>>>(P); }
static int num_sms() { int dev = 0; cudaGetDevice(&dev); cudaDeviceProp p; cudaGetDeviceProperties(&p, dev); return p.multiProcessorCount; }   // SM count of the GPU in use (188 on RTX PRO 6000 Blackwell, 170 on RTX 5090)
int main(int argc, char** argv) {
  if (argc < 4) { printf("usage: bench <fwd|bwd|dec> <B> <S> [--reps 50] [--layers 8] [--mem-gb 90% of GPU memory]\n"); return 1; }
  std::string kind = argv[1]; int B = atoi(argv[2]), S = atoi(argv[3]); double mem_gb = 0; int layers = 8, reps = 50;
  for (int i = 4; i + 1 < argc; i += 2) { std::string a = argv[i]; double v = atof(argv[i + 1]);
    if (a == "--reps") reps = (int)v; else if (a == "--layers") layers = (int)v; else if (a == "--mem-gb") mem_gb = v;
    else { printf("unknown option %s\n", a.c_str()); return 1; } }
  size_t n = (size_t)B * S * H * D; std::vector<std::function<void()>> steps; std::string desc; int nl = 1;
  Flash_bwd_params P; memset(&P, 0, sizeof(P)); std::vector<Flash_fwd_params> PD;
  P.is_bf16 = true; P.b = B; P.h = P.h_k = H; P.h_h_k_ratio = 1; P.d = P.d_rounded = D;
  P.scale_softmax = 1.f / sqrtf(D); P.scale_softmax_log2 = P.scale_softmax * M_LOG2E; P.p_dropout = 1.f; P.p_dropout_in_uint8_t = 255; P.rp_dropout = 1.f; P.scale_softmax_rp_dropout = P.scale_softmax; P.num_splits = 1;
  if (kind == "fwd" || kind == "bwd") {
    if (S % 128) { printf("S must be a multiple of 128 for fwd/bwd\n"); return 1; }
    void *q = rnd_alloc(n), *k = rnd_alloc(n), *v = rnd_alloc(n), *dO = rnd_alloc(n), *o, *dq, *dk, *dv; float *lse, *dqa, *dps;
    for (void** p : {&o, &dq, &dk, &dv}) CK(cudaMalloc(p, n * 2));
    CK(cudaMalloc(&lse, (size_t)B * H * S * 4)); CK(cudaMalloc(&dps, (size_t)B * H * S * 4)); CK(cudaMalloc(&dqa, n * 4));
    P.q_ptr = q; P.k_ptr = k; P.v_ptr = v; P.o_ptr = o; P.do_ptr = dO; P.dq_ptr = dq; P.dk_ptr = dk; P.dv_ptr = dv;
    P.q_row_stride = P.k_row_stride = P.v_row_stride = P.o_row_stride = P.do_row_stride = P.dq_row_stride = P.dk_row_stride = P.dv_row_stride = H * D;
    P.q_head_stride = P.k_head_stride = P.v_head_stride = P.o_head_stride = P.do_head_stride = P.dq_head_stride = P.dk_head_stride = P.dv_head_stride = D;
    P.q_batch_stride = P.k_batch_stride = P.v_batch_stride = P.o_batch_stride = P.do_batch_stride = P.dq_batch_stride = P.dk_batch_stride = P.dv_batch_stride = (int64_t)S * H * D;
    P.softmax_lse_ptr = lse; P.seqlen_q = P.seqlen_k = P.seqlen_q_rounded = P.seqlen_k_rounded = S; P.is_causal = true; P.window_size_left = -1; P.window_size_right = 0; P.is_seqlens_k_cumulative = true;
    P.dq_accum_ptr = dqa; P.dsoftmax_sum = dps; g_out = kind == "fwd" ? o : dk; g_out_bytes = n * 2;
    auto kf = &flash_fwd_kernel<FT, false, true, false, false, true, true, false, false>;
    auto kb = &flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel<BT, false, true, false, false, true, true, false>;
    auto kc = &flash_bwd_convert_dq_kernel<BT>;
    CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, FT::kSmemSize)); CK(cudaFuncSetAttribute(kb, cudaFuncAttributeMaxDynamicSharedMemorySize, BT::kSmemSize1colblock));
    dim3 gf(S / 128, B, H), gm(S / 64, B, H);
    auto fwd = [=, &P] { Flash_fwd_params PF = P; kf<<<gf, FT::kNThreads, FT::kSmemSize>>>(PF); };
    fwd(); CK(cudaDeviceSynchronize());   // O and LSE are inputs of the backward
    if (kind == "fwd") { steps.push_back(fwd); desc = "training forward: flash_fwd_kernel"; }
    else { steps.push_back([=, &P] { flash_bwd_dot_do_o_kernel<true, BT><<<gm, BT::kNThreads, 0>>>(P); kb<<<gm, BT::kNThreads, BT::kSmemSize1colblock>>>(P); kc<<<gm, BT::kNThreads, BT::kSmemdQSize>>>(P, 1); });
           desc = "training backward: dot_do_o + flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel + convert_dq"; }
  } else if (kind == "dec") {
    if (mem_gb <= 0) { size_t fr = 0, tot = 0; CK(cudaMemGetInfo(&fr, &tot)); mem_gb = 0.9 * tot / 1e9; }   // default: 90 % of this GPU's memory
    double per_layer = n * 4.0 / 1e9; nl = std::max(1, std::min(layers, (int)(mem_gb / per_layer)));
    int ns = num_splits_heuristic(B * H, num_sms() * 2, (S + 127) / 128, 128); size_t n1 = (size_t)B * H * D;
    void *q = rnd_alloc(n1), *kn = rnd_alloc(n1), *vn = rnd_alloc(n1), *o; float *lse, *lsea, *oa; int* sl;
    CK(cudaMalloc(&o, n1 * 2)); CK(cudaMalloc(&lse, B * H * 4)); CK(cudaMalloc(&lsea, (size_t)ns * B * H * 4)); CK(cudaMalloc(&oa, (size_t)ns * B * H * D * 4)); CK(cudaMalloc(&sl, B * 4));
    { std::vector<int> s(B, S - 1); CK(cudaMemcpy(sl, s.data(), B * 4, cudaMemcpyHostToDevice)); }
    Flash_fwd_params F = P; F.q_ptr = q; F.o_ptr = o; F.knew_ptr = kn; F.vnew_ptr = vn; F.seqlen_knew = 1;
    F.q_row_stride = F.k_row_stride = F.v_row_stride = F.o_row_stride = F.knew_row_stride = F.vnew_row_stride = H * D;
    F.q_head_stride = F.k_head_stride = F.v_head_stride = F.o_head_stride = F.knew_head_stride = F.vnew_head_stride = D;
    F.q_batch_stride = F.o_batch_stride = F.knew_batch_stride = F.vnew_batch_stride = H * D; F.k_batch_stride = F.v_batch_stride = (int64_t)S * H * D;
    g_out = o; g_out_bytes = n1 * 2; F.softmax_lse_ptr = lse; F.softmax_lseaccum_ptr = lsea; F.oaccum_ptr = oa; F.cu_seqlens_k = sl; F.is_seqlens_k_cumulative = false;
    F.seqlen_q = 1; F.seqlen_k = S; F.seqlen_q_rounded = 128; F.seqlen_k_rounded = (S + 127) / 128 * 128; F.is_causal = false; F.window_size_left = -1; F.window_size_right = -1; F.num_splits = ns;
    for (int l = 0; l < nl; l++) { Flash_fwd_params X = F; X.k_ptr = rnd_alloc(n); X.v_ptr = rnd_alloc(n); PD.push_back(X); }   // one KV cache per layer, visited in turn like a real model
    dim3 g(1, ns > 1 ? ns : B, ns > 1 ? B * H : H), gc((B * H + 3) / 4);
    for (int l = 0; l < nl; l++) steps.push_back([=, &PD] { Flash_fwd_params& X = PD[l];
      if (ns > 1) launch_dec<true>(g, X); else launch_dec<false>(g, X);
      if (ns <= 1) return;
      if (ns <= 2) flash_fwd_splitkv_combine_kernel<DT, 4, 1, true><<<gc, DT::kNThreads>>>(X); else if (ns <= 4) flash_fwd_splitkv_combine_kernel<DT, 4, 2, true><<<gc, DT::kNThreads>>>(X);
      else if (ns <= 8) flash_fwd_splitkv_combine_kernel<DT, 4, 3, true><<<gc, DT::kNThreads>>>(X); else if (ns <= 16) flash_fwd_splitkv_combine_kernel<DT, 4, 4, true><<<gc, DT::kNThreads>>>(X);
      else if (ns <= 32) flash_fwd_splitkv_combine_kernel<DT, 4, 5, true><<<gc, DT::kNThreads>>>(X); else if (ns <= 64) flash_fwd_splitkv_combine_kernel<DT, 4, 6, true><<<gc, DT::kNThreads>>>(X);
      else flash_fwd_splitkv_combine_kernel<DT, 4, 7, true><<<gc, DT::kNThreads>>>(X); });
    desc = "decode step: flash_fwd_splitkv_kernel" + std::string(ns > 1 ? " + combine" : "") + ", splits " + std::to_string(ns) + ", " + std::to_string(nl) + " KV caches (layers) visited in turn";
  } else { printf("kind must be fwd, bwd or dec\n"); return 1; }
  // warm-up, then time every launch separately (synchronised), R rounds over all steps
  auto sync = [] { CK(cudaDeviceSynchronize()); };
  for (int r = 0; r < 5; r++) for (auto& s : steps) s(); sync();
  std::vector<double> t; for (int r = 0; r < reps; r++) for (auto& s : steps) { double t0 = now_ms(); s(); sync(); t.push_back((now_ms() - t0) * 1000); }
  std::sort(t.begin(), t.end()); double sum = 0; for (double x : t) sum += x;
  // output checksum (FNV-1a over the raw bf16 output of the last launch) to compare builds bit for bit
  std::vector<unsigned char> h(g_out_bytes); CK(cudaMemcpy(h.data(), g_out, g_out_bytes, cudaMemcpyDeviceToHost));
  unsigned long long f = 1469598103934665603ull; size_t nan = 0; for (size_t i = 0; i < g_out_bytes; i++) { f ^= h[i]; f *= 1099511628211ull; }
  for (size_t i = 0; i + 1 < g_out_bytes; i += 2) { unsigned short v = h[i] | (h[i + 1] << 8); if ((v & 0x7f80) == 0x7f80) nan++; }
  printf("RESULT kind=%s B=%d S=%d launches=%zu min_us=%.2f med_us=%.2f mean_us=%.2f p90_us=%.2f checksum=%016llx naninf=%zu\n", kind.c_str(), B, S, t.size(), t[0], t[t.size() / 2], sum / t.size(), t[t.size() * 9 / 10], f, nan);
  return 0;
}
