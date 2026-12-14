// Standalone harness for the flash_attn 2.7.4 kernels this GPU selects for head dim 128, BF16, causal (trace fork).
#include "flash_fwd_launch_template.h"
#include "flash_bwd_launch_template.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
using namespace FLASH_NAMESPACE;
using T = cutlass::bfloat16_t;
using FT = Flash_fwd_kernel_traits<128, 128, 64, 4, false, false, T>;
using BT = Flash_bwd_kernel_traits<128, 64, 64, 8, 4, 2, 2, true, false, T>;
#ifndef TG_NPH
#define TG_NPH 24
#endif
template<class F> static double timeit(F f, int n) { std::vector<double> v;
  for (int i = 0; i < n; i++) { cudaDeviceSynchronize(); auto t0 = std::chrono::high_resolution_clock::now(); f(); cudaDeviceSynchronize();
    v.push_back(std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t0).count()); }
  std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
int main(int argc, char** argv) {
  int B = atoi(argv[1]), S = atoi(argv[2]), H = 16, D = 128; const char* out = argc > 3 ? argv[3] : nullptr;
  size_t n = (size_t)B * S * H * D; void *q, *k, *v, *o, *dO, *dq, *dk, *dv; float *lse, *dqa, *dps;
  for (void** p : {&q, &k, &v, &o, &dO, &dq, &dk, &dv}) cudaMalloc(p, n * 2);
  cudaMalloc(&lse, (size_t)B * H * S * 4); cudaMalloc(&dps, (size_t)B * H * S * 4); cudaMalloc(&dqa, n * 4);
  { std::vector<__nv_bfloat16> h(n); unsigned x = 1; for (void* p : {q, k, v, dO}) { for (auto& e : h) { x = x * 1664525u + 1013904223u; e = __float2bfloat16(((x >> 8) & 0xffff) / 65536.f - 0.5f); } cudaMemcpy(p, h.data(), n * 2, cudaMemcpyHostToDevice); } }
  Flash_bwd_params P; memset(&P, 0, sizeof(P));
  P.is_bf16 = true; P.q_ptr = q; P.k_ptr = k; P.v_ptr = v; P.o_ptr = o; P.do_ptr = dO; P.dq_ptr = dq; P.dk_ptr = dk; P.dv_ptr = dv;
  P.q_row_stride = P.k_row_stride = P.v_row_stride = P.o_row_stride = P.do_row_stride = P.dq_row_stride = P.dk_row_stride = P.dv_row_stride = H * D;
  P.q_head_stride = P.k_head_stride = P.v_head_stride = P.o_head_stride = P.do_head_stride = P.dq_head_stride = P.dk_head_stride = P.dv_head_stride = D;
  P.q_batch_stride = P.k_batch_stride = P.v_batch_stride = P.o_batch_stride = P.do_batch_stride = P.dq_batch_stride = P.dk_batch_stride = P.dv_batch_stride = (int64_t)S * H * D;
  P.softmax_lse_ptr = lse; P.b = B; P.h = P.h_k = H; P.h_h_k_ratio = 1; P.seqlen_q = P.seqlen_k = P.seqlen_q_rounded = P.seqlen_k_rounded = S; P.d = P.d_rounded = D;
  P.scale_softmax = 1.f / sqrtf(D); P.scale_softmax_log2 = P.scale_softmax * M_LOG2E; P.p_dropout = 1.f; P.p_dropout_in_uint8_t = 255; P.rp_dropout = 1.f; P.scale_softmax_rp_dropout = P.scale_softmax;
  P.is_causal = true; P.window_size_left = -1; P.window_size_right = 0; P.is_seqlens_k_cumulative = true; P.dq_accum_ptr = dqa; P.dsoftmax_sum = dps; P.num_splits = 1;
  auto kf = &flash_fwd_kernel<FT, false, true, false, false, true, true, false, false>;
  auto kb = &flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel<BT, false, true, false, false, true, true, false>;
  auto kc = &flash_bwd_convert_dq_kernel<BT>;
  cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, FT::kSmemSize);
  cudaFuncSetAttribute(kb, cudaFuncAttributeMaxDynamicSharedMemorySize, BT::kSmemSize1colblock);
  dim3 gf(S / 128, B, H), gm(S / 64, B, H), gn(S / 64, B, H);
  Flash_fwd_params PF = P;
  auto fwd = [&] { kf<<<gf, FT::kNThreads, FT::kSmemSize>>>(PF); };
  auto pre = [&] { flash_bwd_dot_do_o_kernel<true, BT><<<gm, BT::kNThreads, 0>>>(P); };
  auto bwd = [&] { kb<<<gn, BT::kNThreads, BT::kSmemSize1colblock>>>(P); };
  auto cvt = [&] { kc<<<gm, BT::kNThreads, BT::kSmemdQSize>>>(P, 1); };
  for (int i = 0; i < 3; i++) { fwd(); pre(); bwd(); cvt(); }
  if (cudaDeviceSynchronize() != cudaSuccess) { printf("launch failed: %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
  double tf = timeit(fwd, 15), tp = timeit(pre, 15), tb = timeit([&] { pre(); bwd(); }, 15) - tp, tc = timeit(cvt, 15);
  printf("B=%d S=%d smem fwd %d bwd %d | fwd %.1f us  dot_do_o %.1f us  bwd %.1f us  convert_dq %.1f us\n", B, S, (int)FT::kSmemSize, (int)BT::kSmemSize1colblock, tf, tp, tb, tc);
#ifdef TGTRACE
  if (out) { // one traced launch of each main kernel: slot [cta][iter][phase] = clock64
    int nit_f = S / 64, nit_b = S / 64; size_t nf = (size_t)gf.x * gf.y * gf.z * nit_f * TG_NPH, nb = (size_t)gn.x * gn.y * gn.z * nit_b * TG_NPH;
    unsigned long long* tg; cudaMalloc(&tg, std::max(nf, nb) * 8); std::vector<unsigned long long> h(std::max(nf, nb)); char fn[512];
    cudaMemset(tg, 0, nf * 8); PF.tg = tg; fwd(); cudaDeviceSynchronize(); PF.tg = nullptr; cudaMemcpy(h.data(), tg, nf * 8, cudaMemcpyDeviceToHost);
    snprintf(fn, 512, "%s.fwd.bin", out); FILE* f = fopen(fn, "wb"); int hd[4] = {(int)(gf.x * gf.y * gf.z), nit_f, TG_NPH, (int)gf.x}; fwrite(hd, 4, 4, f); fwrite(h.data(), 8, nf, f); fclose(f);
    pre(); cudaMemset(tg, 0, nb * 8); P.tg = tg; bwd(); cudaDeviceSynchronize(); P.tg = nullptr; cudaMemcpy(h.data(), tg, nb * 8, cudaMemcpyDeviceToHost);
    snprintf(fn, 512, "%s.bwd.bin", out); f = fopen(fn, "wb"); int hb[4] = {(int)(gn.x * gn.y * gn.z), nit_b, TG_NPH, (int)gn.x}; fwrite(hb, 4, 4, f); fwrite(h.data(), 8, nb, f); fclose(f);
    printf("trace written: %s.{fwd,bwd}.bin\n", out);
  }
#endif
  return 0;
}
