// Standalone harness for the flash_attn 2.7.4 decode step (flash_attn_with_kvcache, 1 query token, new K/V appended), trace fork.
#include "flash_fwd_launch_template.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cmath>
using namespace FLASH_NAMESPACE;
using T = cutlass::bfloat16_t;
using DT = Flash_fwd_kernel_traits<128, 64, 128, 4, false, false, T>;
static int num_splits_heuristic(int bhm, int num_SMs, int num_n_blocks, int max_splits) {   // copy of flash_api.cpp
  if (bhm >= 0.8f * num_SMs) return 1;
  max_splits = std::min({max_splits, num_SMs, num_n_blocks}); float max_eff = 0.f; std::vector<float> eff;
  auto cd = [](int a, int b) { return (a + b - 1) / b; };
  auto ok = [&](int n) { return n == 1 || cd(num_n_blocks, n) != cd(num_n_blocks, n - 1); };
  for (int n = 1; n <= max_splits; n++) { if (!ok(n)) { eff.push_back(0.f); continue; } float w = float(bhm * n) / num_SMs, e = w / ceil(w); max_eff = std::max(max_eff, e); eff.push_back(e); }
  for (int n = 1; n <= max_splits; n++) { if (ok(n) && eff[n - 1] >= 0.85 * max_eff) return n; }
  return 1; }
template<class F> static double timeit(F f, int n) { std::vector<double> v;
  for (int i = 0; i < n; i++) { cudaDeviceSynchronize(); auto t0 = std::chrono::high_resolution_clock::now(); f(); cudaDeviceSynchronize();
    v.push_back(std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t0).count()); }
  std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
template<bool Split> static void launch(dim3 g, Flash_fwd_params& P) {
  auto k = &flash_fwd_splitkv_kernel<DT, false, false, false, false, true, false, Split, true>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, DT::kSmemSize); k<<<g, DT::kNThreads, DT::kSmemSize>>>(P); }
static int num_sms() { int dev = 0; cudaGetDevice(&dev); cudaDeviceProp p; cudaGetDeviceProperties(&p, dev); return p.multiProcessorCount; }   // SM count of the GPU in use (188 on RTX PRO 6000 Blackwell, 170 on RTX 5090)
int main(int argc, char** argv) {
  int B = atoi(argv[1]), S = atoi(argv[2]), H = 16, D = 128; const char* out = argc > 3 ? argv[3] : nullptr;
  size_t n = (size_t)B * S * H * D, n1 = (size_t)B * H * D; void *kc, *vc, *q, *kn, *vn, *o; float *lse, *lsea, *oa; int* sl;
  cudaMalloc(&kc, n * 2); cudaMalloc(&vc, n * 2); for (void** p : {&q, &kn, &vn, &o}) cudaMalloc(p, n1 * 2);
  int ns = num_splits_heuristic(B * H, num_sms() * 2, (S + 127) / 128, 128);
  cudaMalloc(&lse, B * H * 4); cudaMalloc(&lsea, (size_t)ns * B * H * 4); cudaMalloc(&oa, (size_t)ns * B * H * D * 4); cudaMalloc(&sl, B * 4);
  { std::vector<__nv_bfloat16> h(1 << 24); unsigned x = 1; for (auto& e : h) { x = x * 1664525u + 1013904223u; e = __float2bfloat16(((x >> 8) & 0xffff) / 65536.f - 0.5f); }
    for (void* p : {kc, vc}) for (size_t off = 0; off < n; off += h.size()) cudaMemcpy((char*)p + off * 2, h.data(), std::min(h.size(), n - off) * 2, cudaMemcpyHostToDevice);
    for (void* p : {q, kn, vn}) cudaMemcpy(p, h.data(), n1 * 2, cudaMemcpyHostToDevice);
    std::vector<int> s(B, S - 1); cudaMemcpy(sl, s.data(), B * 4, cudaMemcpyHostToDevice); }
  Flash_fwd_params P; memset(&P, 0, sizeof(P));
  P.is_bf16 = true; P.q_ptr = q; P.k_ptr = kc; P.v_ptr = vc; P.o_ptr = o; P.knew_ptr = kn; P.vnew_ptr = vn; P.seqlen_knew = 1;
  P.q_row_stride = P.k_row_stride = P.v_row_stride = P.o_row_stride = P.knew_row_stride = P.vnew_row_stride = H * D;
  P.q_head_stride = P.k_head_stride = P.v_head_stride = P.o_head_stride = P.knew_head_stride = P.vnew_head_stride = D;
  P.q_batch_stride = P.o_batch_stride = P.knew_batch_stride = P.vnew_batch_stride = H * D; P.k_batch_stride = P.v_batch_stride = (int64_t)S * H * D;
  P.softmax_lse_ptr = lse; P.softmax_lseaccum_ptr = lsea; P.oaccum_ptr = oa; P.cu_seqlens_k = sl; P.is_seqlens_k_cumulative = false;
  P.b = B; P.h = P.h_k = H; P.h_h_k_ratio = 1; P.seqlen_q = 1; P.seqlen_k = S; P.seqlen_q_rounded = 128; P.seqlen_k_rounded = (S + 127) / 128 * 128; P.d = P.d_rounded = D;
  P.scale_softmax = 1.f / sqrtf(D); P.scale_softmax_log2 = P.scale_softmax * M_LOG2E; P.p_dropout = 1.f; P.p_dropout_in_uint8_t = 255; P.rp_dropout = 1.f; P.scale_softmax_rp_dropout = P.scale_softmax;
  P.is_causal = false; P.window_size_left = -1; P.window_size_right = -1; P.num_splits = ns;
  dim3 g(1, ns > 1 ? ns : B, ns > 1 ? B * H : H);
  auto dec = [&] { if (ns > 1) launch<true>(g, P); else launch<false>(g, P); };
  auto comb = [&] { if (ns <= 1) return; dim3 gc((B * H + 3) / 4);
    if (ns <= 2) flash_fwd_splitkv_combine_kernel<DT, 4, 1, true><<<gc, DT::kNThreads>>>(P); else if (ns <= 4) flash_fwd_splitkv_combine_kernel<DT, 4, 2, true><<<gc, DT::kNThreads>>>(P);
    else if (ns <= 8) flash_fwd_splitkv_combine_kernel<DT, 4, 3, true><<<gc, DT::kNThreads>>>(P); else if (ns <= 16) flash_fwd_splitkv_combine_kernel<DT, 4, 4, true><<<gc, DT::kNThreads>>>(P);
    else if (ns <= 32) flash_fwd_splitkv_combine_kernel<DT, 4, 5, true><<<gc, DT::kNThreads>>>(P); else if (ns <= 64) flash_fwd_splitkv_combine_kernel<DT, 4, 6, true><<<gc, DT::kNThreads>>>(P);
    else flash_fwd_splitkv_combine_kernel<DT, 4, 7, true><<<gc, DT::kNThreads>>>(P); };
  for (int i = 0; i < 5; i++) { dec(); comb(); }
  if (cudaDeviceSynchronize() != cudaSuccess) { printf("launch failed: %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
  double td = timeit(dec, 21), tc = ns > 1 ? timeit(comb, 21) : 0; int ncta = g.x * g.y * g.z, nblk = (S + 127) / 128, per = (nblk + ns - 1) / ns;
  printf("B=%d S=%d splits=%d grid=[1,%d,%d] CTAs=%d key-blocks/CTA=%d | splitkv %.1f us combine %.1f us | %.2f TB/s\n", B, S, ns, g.y, g.z, ncta, per, td, tc, n * 4.0 / td / 1e6);
#ifdef TGTRACE
  if (out) { int nit = S / 64; size_t nf = (size_t)ncta * nit * TG_NPH; unsigned long long* tg; cudaMalloc(&tg, nf * 8); std::vector<unsigned long long> h(nf);
    cudaMemset(tg, 0, nf * 8); P.tg = tg; dec(); cudaDeviceSynchronize(); P.tg = nullptr; cudaMemcpy(h.data(), tg, nf * 8, cudaMemcpyDeviceToHost);
    FILE* f = fopen(out, "wb"); int hd[4] = {ncta, nit, TG_NPH, ns}; fwrite(hd, 4, 4, f); fwrite(h.data(), 8, nf, f); fclose(f); }
#endif
  return 0;
}
