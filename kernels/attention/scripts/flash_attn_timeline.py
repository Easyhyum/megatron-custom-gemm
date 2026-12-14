#!/usr/bin/env python3
"""Timeline schematics of the flash_attn 2.7.4 kernels as they run on this GPU (SM120, 188 SMs), head dim 128, BF16, causal.
Order of operations: flash_fwd_kernel.h / flash_bwd_kernel.h / flash_bwd_preprocess_kernel.h (exact).
Measured: iteration period (kernel time x clock x 188 / iterations, S=8192 B=4, 1,845 MHz lock), mma.sync cost per warp
(micro-benchmark: 16.1 cyc at <=4 warps per SM, 31.9 cyc at 8 warps), launch configuration (kineto).
Estimated (hatched): how the non-mma remainder of an iteration is divided between the CUDA-core phases."""
import sys, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
cG, cS, cT, cC, cM, cR, ink, sub = '#257de0', '#00b894', '#f47230', '#8e5bd0', '#c0392b', '#b8860b', '#222222', '#666666'
MHZ = 1845.0
out = sys.argv[1] if len(sys.argv) > 1 else '.'

def box(ax, x0, x1, y, txt, c, h=0.9, est=False, fs=8, tc='white', alpha=0.92, rot=0):
    ax.add_patch(Rectangle((x0, y), x1 - x0, h, fc=c, ec='white' if est else 'none', hatch='///' if est else None, lw=0, alpha=alpha))
    if txt: ax.text((x0 + x1) / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, color=tc, clip_on=True, rotation=rot,
                    bbox=dict(fc=c, ec='none', pad=0.6) if est else None)
def ticks(ax, x0, x1, n, y, w, c=cS):
    for j in range(n): ax.add_patch(Rectangle((x0 + j * (x1 - x0) / n + 3, y), w, 0.9, fc=c, ec='none'))
def window(ax, x0, xd, y, land, txt, h=0.42):
    ax.add_patch(Rectangle((x0, y), xd - x0, h, fc=cG, ec='none', alpha=0.22))
    ax.add_patch(Rectangle((x0, y), land, h, fc=cG, ec='none', alpha=0.95))
    ax.text(x0 + 12, y + h / 2, txt, ha='left', va='center', fontsize=7.5, color='white', clip_on=True)
def finish(ax, fig, rows, xt, xlabel, title, foot, fn, footh=0.12):
    ax.set_yticks([y for y, _ in rows]); ax.set_yticklabels([l for _, l in rows], fontsize=9.5)
    ax.set_xticks(xt); ax.set_xticklabels([f"{x:,.0f} cyc\n{x / MHZ:.2f} us" for x in xt], fontsize=8.5)
    ax.set_xlabel(xlabel, fontsize=9.5)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0); ax.set_title(title, loc='left', fontsize=12)
    fig.text(0.01, 0.01, foot, fontsize=8.3, color=sub)
    fig.tight_layout(rect=(0, footh, 1, 1)); p = os.path.join(out, fn); fig.savefig(p, dpi=130); print(p); plt.close(fig)

# ---------------------------------------------------------------- forward: Flash_fwd_kernel_traits<128, 128, 64, 4>
T = 5526.0; G = 16 * 16.1 * 8   # 128 mma per warp per gemm = 2,061 cyc
L2 = 925.0                      # 16,384 B at the L2-hit rate measured in the GEMM (24,576 B in 1,388 cyc), scaled
fig, ax = plt.subplots(figsize=(17, 7.6)); rC, rT, rS, rG = 0.0, 1.5, 3.0, 4.5
for it in range(-1, 3):
    x = it * T; n = 'n' if it == 0 else f'n{-it:+d}'; n1 = f'n{-it - 1:+d}'
    a0, a1 = x, x + G; c0 = a1 + 40; b0 = x + T - 65 - G; b1 = b0 + G
    box(ax, a0, a1, rT, f"S = Q . K[{n}]^T\n128 x 64 scores, k = 128\n128 mma / warp, 2,061 cyc", cT)
    box(ax, b0, b1, rT, f"O += P . V[{n}]\n128 x 128 output, k = 64\n128 mma / warp, 2,061 cyc", cT)
    ticks(ax, a0, a1, 8, rS, 40); ticks(ax, b0, b1, 4, rS, 40)
    ax.text((a0 + a1) / 2, rS - 0.06, 'ldmatrix Q + K, 8 k-steps', ha='center', va='top', fontsize=7.5, color=sub, clip_on=True)
    ax.text((b0 + b1) / 2, rS - 0.06, 'ldmatrix V^T, 4 k-steps (P stays in registers)', ha='center', va='top', fontsize=7.5, color=sub, clip_on=True)
    w = (b0 - c0) ; seg = [('row max', .15), ('rescale O', .24), ('exp2 x 8,192', .38), ('row sum', .09), ('to bf16', .14)]; p = c0
    for t, f in seg: box(ax, p, p + f * w - 4, rC, t, cC, est=True, fs=7.5, rot=90); p += f * w
    box(ax, a1, c0, rC, '', ink); box(ax, b1, x + T, rC, '', ink)
    window(ax, a0, a1, rG + 0.5, min(L2, G), f"V[{n}] 16,384 B   window 2,061 cyc")
    window(ax, c0, x + T, rG, L2, f"K[{n1}] 16,384 B   window 3,425 cyc")
    for xx in (a0, c0): ax.plot([xx, xx], [rC, rG + 0.95], color=sub, lw=0.6, ls=':')
    ax.axvline(x, color='#cccccc', lw=0.8, zorder=0)
ax.text(G + 20, rC - 0.12, 'black = cp_async_wait<0> + __syncthreads', ha='left', va='top', fontsize=8, color=ink)
ax.set_xlim(-0.12 * T, 2.12 * T); ax.set_ylim(-0.6, rG + 1.2)
finish(ax, fig, [(rC + .45, 'CUDA core\n(softmax)'), (rT + .45, 'TC\n(mma.sync)'), (rS + .45, 'S2R\n(ldmatrix)'), (rG + .47, 'G2S\n(cp.async)')],
       [k * T for k in range(3)], 'time from the start of key-block iteration n (cycles; us at 1,845 MHz).  One iteration = 5,526 cycles (S = 8192, B = 4)',
       'flash_attn forward (flash_fwd_kernel, 128 query rows x 64 keys per iteration, 4 warps, 1 CTA per SM): two iterations of the key-block loop',
       'TC: 256 mma per warp per iteration x 16.1 cyc (4 warps saturate the tensor core: 16.1 cyc at 1, 2, 4 warps per SM) = 4,122 cyc = 75 % of the iteration. Hatched: the remaining 1,404 cyc; its division between the phases is an estimate.\n'
       'G2S: one buffer for K and one for V (Q 32 KB + K 16 KB + V 16 KB = 65,536 B of the 102,400 B per SM), so V[n] is issued only when iteration n starts and K[n-1] only after Q.K^T of iteration n has finished.\n'
       'Dark blue = expected landing on an L2 hit (rate measured in the GEMM, scaled to 16,384 B); light = until the wait. At the DRAM rate (8.2 GB/s per SM) 16,384 B takes about 3,690 cyc, longer than either window.\n'
       'Loop runs from the last key block to the first; the first 2 iterations of a CTA also apply the causal mask (not drawn).  Load 32,768 B per iteration = 32 B per mma (GEMM 48 B per mma).', 'fwd_iteration.png', 0.13)

# ---------------------------------------------------------------- backward: Flash_bwd_kernel_traits<128, 64, 64, 8, 4, 2, 2, V in regs, double buffer>
T = 6557.0; G = 32 * 31.9       # 32 mma per warp per gemm at 8 warps = 1,021 cyc
fig, ax = plt.subplots(figsize=(17, 9.2)); rC, rT, rS, rR, rM, rG = 0.0, 1.5, 3.0, 4.3, 5.6, 6.9
sched = [('w', 60), ('T', 'S = Q[m] . K^T'), ('C', 420, 'P = exp2\n(S - LSE)\n4,096 el'), ('R', 140, 'P'), ('T', 'dP = dO[m] . V^T'), ('C', 200, 'dS = P o (dP - D)'), ('q', 40), ('R', 140, 'dS'),
         ('T', 'dV += P^T . dO[m]'), ('d', 40), ('T', 'dQ = dS . K'), ('A', 417), ('T', 'dK += dS^T . Q[m]')]
ld = {1: 'Q, K', 4: 'dO  (V in regs)', 8: 'P^T, dO^T', 10: 'dS, K^T', 12: 'dS^T, Q^T'}
for it in range(-1, 2):
    x = it * T; p = x; m = 'm' if it == 0 else f'm{-it:+d}'; m1 = f'm{-it - 1:+d}'; marks = {}
    for i, s in enumerate(sched):
        if s[0] == 'T':
            box(ax, p, p + G, rT, s[1].replace('[m]', f'[{m}]') + '\n32 mma / warp\n1,021 cyc', cT, fs=7.8); ticks(ax, p, p + G, 8 if i != 8 else 4, rS, 30)
            ax.text(p + G / 2, rS - 0.06, 'ldmatrix ' + ld[i], ha='center', va='top', fontsize=7.3, color=sub, clip_on=True); p += G
        elif s[0] == 'C': box(ax, p, p + s[1], rC, s[2], cC, est=True, fs=7, rot=90 if s[1] < 300 else 0); p += s[1]
        elif s[0] == 'R': box(ax, p, p + s[1], rR, s[2] + '  8 KB', cR, est=True, fs=7.3, rot=90); box(ax, p, p + s[1], rC, 'to bf16', cC, est=True, fs=7, rot=90); p += s[1]
        elif s[0] == 'A':
            box(ax, p, p + 60, rM, '', cM, alpha=0.55); box(ax, p + 60, p + s[1], rM, 'atomicAdd\ndQ 32 KB\nrd + wr', cM, est=True, fs=7); marks['A'] = p; p += s[1]
        else:
            box(ax, p, p + s[1], rC, '', ink); marks[s[0]] = p
            if s[0] == 'w': box(ax, p, p + s[1], rM, '', cM, alpha=0.55)
            p += s[1]
    window(ax, marks['q'], x + T, rG + 0.5, L2, f"Q[{m1}] 16,384 B -> other sQ buffer   window 3,677 cyc")
    window(ax, marks['d'], x + T, rG, L2, f"dO[{m1}] 16,384 B   window 2,477 cyc")
    for k in ('q', 'd'): ax.plot([marks[k], marks[k]], [rC, rG + 0.95], color=sub, lw=0.6, ls=':')
    ax.axvline(x, color='#cccccc', lw=0.8, zorder=0)
ax.text(30, rM + 1.0, 'read D = dot(dO, O)\n256 B', ha='left', va='bottom', fontsize=7.3, color=cM)
ax.text(1040 + 4 * G, rM + 1.0, 'read LSE[m-1] 256 B, then atomicAdd dQ 32,768 B (read + write)', ha='left', va='bottom', fontsize=7.3, color=cM)
ax.set_xlim(-0.08 * T, 1.45 * T); ax.set_ylim(-0.6, rG + 1.2)
finish(ax, fig, [(rC + .45, 'CUDA core'), (rT + .45, 'TC\n(mma.sync)'), (rS + .45, 'S2R\n(ldmatrix)'), (rR + .45, 'R2S\n(smem store)'), (rM + .45, 'gmem direct\n(ld / atomic)'), (rG + .47, 'G2S\n(cp.async)')],
       [0, T / 4, T / 2, 3 * T / 4, T, 1.25 * T], 'time from the start of query-block iteration m (cycles; us at 1,845 MHz).  One iteration = 6,557 cycles (S = 8192, B = 4)',
       'flash_attn backward (flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel, 64 keys x 64 query rows per iteration, 8 warps, 1 CTA per SM): one iteration of the query-block loop',
       'TC: five GEMMs per iteration, 160 mma per warp x 31.9 cyc (8 warps) = 5,104 cyc = 78 % of the iteration. Hatched: the remaining 1,453 cyc; its division between the phases is an estimate. Black = cp_async_wait<0> / __syncthreads.\n'
       'K and V of the CTA\'s 64 keys are loaded once in the prologue (V is held in registers). Per iteration the kernel loads Q[m-1] and dO[m-1] (32,768 B by cp.async) and reads and writes 32,768 B of dQ in global memory with atomicAdd,\n'
       'because every key block (CTA) adds into the same dQ rows. P and dS go registers -> shared memory because the transposed products (dV, dK) need them as ldmatrix operands. smem 81,920 B of 102,400 B per SM.\n'
       'Dark blue = expected landing on an L2 hit (rate measured in the GEMM, scaled); light = until the wait at the top of the next iteration. Loop runs from the last query block down to the diagonal block (causal mask there, not drawn).', 'bwd_iteration.png', 0.12)

# ---------------------------------------------------------------- overview: kernel sequence + CTA lifetimes + the two small kernels
fig, axs = plt.subplots(4, 1, figsize=(17, 11.5), gridspec_kw=dict(height_ratios=[1.0, 1.5, 1.7, 1.3]))
ax = axs[0]; seq = [('flash_fwd_kernel', 353.6, cT, 'TC + softmax'), ('dot_do_o', 44.3, cC, 'CUDA core,\nmemory'), ('flash_bwd_dq_dk_dv', 733.1, cT, 'TC + exp2 + atomicAdd'), ('convert_dq', 48.0, cC, 'CUDA core,\nmemory')]; p = 0
for nme, d, c, t in seq:
    big = d > 100; box(ax, p, p + d - 3, 0, f"{nme}\n{d:.0f} us\n{t}" if big else '', c, fs=8.5)
    if not big: ax.text(p + d / 2, 1.04, f"{nme}\n{d:.0f} us, CUDA core + memory", ha='center', va='bottom', fontsize=8, color=ink)
    p += d + (120 if nme == 'flash_fwd_kernel' else 0)
ax.text(353.6 + 60, 0.45, 'loss /\nautograd\n(not flash)', ha='center', va='center', fontsize=8, color=sub)
ax.set_xlim(-10, p + 10); ax.set_ylim(-0.1, 1.5); ax.set_yticks([])
for sp in ('top', 'right', 'left'): ax.spines[sp].set_visible(False); ax.set_xticks([0, 200, 400, 600, 800, 1000, 1200]); ax.set_xticklabels([f'{v} us' for v in (0, 200, 400, 600, 800, 1000, 1200)], fontsize=8.5)
ax.set_title('(a) Kernel sequence of one attention forward + backward (S = 2048, B = 4, 16 heads, 1,845 MHz lock; measured kernel times, gap not to scale)', loc='left', fontsize=11)
def lanes(ax, names):
    ax.set_yticks([i + 0.45 for i in range(len(names))]); ax.set_yticklabels(names, fontsize=9); ax.set_ylim(-0.25, len(names) + 0.1)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0)
ax = axs[1]; T = 5526.0; G = 2061.0; pro = 1800.0; ni = 4   # forward CTA, query block 1 (4 iterations)
window(ax, 0, pro, 3.45, 1500, 'Q 32 KB', h=0.42); window(ax, 150, pro, 3.0, L2, 'K[last]', h=0.42)
for i in range(ni):
    x = pro + i * T; box(ax, x, x + G, 2, 'Q.K^T', cT); box(ax, x + G + 40, x + T - G - 65, 0, 'softmax' + ('\n+ mask' if i < 2 else ''), cC, est=True); box(ax, x + T - G - 65, x + T - 65, 2, 'P.V', cT)
    window(ax, x, x + G, 3.45, L2, 'V', h=0.42)
    if i < ni - 1: window(ax, x + G + 40, x + T, 3.0, L2, 'K', h=0.42)
    ticks(ax, x, x + G, 8, 1, 40); ticks(ax, x + T - G - 65, x + T - 65, 4, 1, 40)
e = pro + ni * T; box(ax, e, e + 500, 0, '1/sum, LSE', cC, est=True, fs=7, rot=90); box(ax, e + 500, e + 800, 1, 'R2S O', cR, est=True, fs=7, rot=90); box(ax, e + 800, e + 1700, 3, 'S2G O 32 KB\n+ LSE', cM, est=True, fs=7)
ax.set_xlim(-200, e + 1900); lanes(ax, ['CUDA core', 'S2R / R2S', 'TC', 'G2S / S2G']); xt = [0, pro] + [pro + i * T for i in range(1, ni + 1)]
ax.set_xticks(xt); ax.set_xticklabels([f"{v:,.0f} cyc" for v in xt], fontsize=8.5)
ax.set_title('(b) Forward CTA lifetime: one CTA = 128 query rows of one head. Example: query block 1 -> 4 key-block iterations (block i runs 2(i+1) iterations; prologue / epilogue widths estimated)', loc='left', fontsize=11)
ax = axs[2]; T = 6557.0; G = 1021.0; pro = 2400.0; ni = 3   # backward CTA
window(ax, 0, 900, 5.45, 900, 'V -> regs', h=0.42); window(ax, 100, pro, 5.0, 2000, 'dO, Q, K 3 x 16 KB', h=0.42)
names = ['S', 'dP', 'dV', 'dQ', 'dK']; offs = [60, 60 + G + 560, 60 + 2 * G + 940, 60 + 3 * G + 980, 60 + 4 * G + 1397]
for i in range(ni):
    x = pro + i * T
    for nme, o in zip(names, offs): box(ax, x + o, x + o + G, 2, nme, cT); ticks(ax, x + o, x + o + G, 4, 1, 60)
    box(ax, x + 60 + G, x + 60 + G + 420, 0, 'exp2', cC, est=True, fs=7, rot=90); box(ax, x + offs[1] + G, x + offs[1] + G + 200, 0, 'dS', cC, est=True, fs=7, rot=90)
    box(ax, x + 60 + G + 420, x + offs[1], 3, 'P', cR, est=True, fs=7); box(ax, x + offs[2] - 140, x + offs[2], 3, 'dS', cR, est=True, fs=7)
    box(ax, x + offs[3] + G, x + offs[4], 4, 'atomic dQ', cM, est=True, fs=6.5, rot=90)
    if i < ni - 1: window(ax, x + offs[2] - 180, x + T, 5.45, L2, 'Q[m-1]', h=0.42); window(ax, x + offs[3] - 40, x + T, 5.0, L2, 'dO[m-1]', h=0.42)
e = pro + ni * T; box(ax, e, e + 400, 0, 'scale', cC, est=True, fs=7, rot=90); box(ax, e + 400, e + 700, 3, 'dK dV', cR, est=True, fs=7, rot=90); box(ax, e + 700, e + 1600, 4, 'S2G dK, dV\n2 x 16 KB', cM, est=True, fs=7)
ax.set_xlim(-200, e + 1800); lanes(ax, ['CUDA core', 'S2R', 'TC', 'R2S', 'gmem direct', 'G2S']); xt = [0, pro] + [pro + i * T for i in range(1, ni + 1)]
ax.set_xticks(xt); ax.set_xticklabels([f"{v:,.0f} cyc" for v in xt], fontsize=8.5)
ax.set_title('(c) Backward CTA lifetime: one CTA = 64 keys of one head. Example: 3 query-block iterations (key block n runs 32 - n iterations at S = 2048; prologue / epilogue widths estimated)', loc='left', fontsize=11)
ax = axs[3]
box(ax, 0, 900, 2, 'G2R: dO 16,384 B + O 16,384 B\n(global -> registers, no smem)', cM, est=True, fs=8); box(ax, 900, 1300, 0, 'D = sum(dO * O)\nper row', cC, est=True, fs=8); box(ax, 1300, 2200, 2, 'R2G: D 256 B\n+ zero dQ accumulator 32,768 B', cM, est=True, fs=8)
ax.text(1100, 3.05, 'flash_bwd_dot_do_o_kernel  (2,048 CTAs of 64 rows, 8 warps, no smem, 58 regs)', ha='center', fontsize=9, color=ink)
o = 3000
box(ax, o, o + 900, 2, 'G2R: dQ accumulator\n32,768 B fp32', cM, est=True, fs=8); box(ax, o + 900, o + 1200, 0, 'scale,\nfp32->bf16', cC, est=True, fs=8); box(ax, o + 1200, o + 1500, 1, 'R2S\n+ S2R', cR, est=True, fs=7.5); box(ax, o + 1500, o + 2100, 2, 'R2G: dQ\n16,384 B bf16', cM, est=True, fs=8)
ax.text(o + 1050, 3.05, 'flash_bwd_convert_dq_kernel  (2,048 CTAs of 64 rows, 8 warps, smem 16,384 B, 48 regs)', ha='center', fontsize=9, color=ink)
ax.set_xlim(-200, 5400); lanes(ax, ['CUDA core', 'R2S / S2R', 'gmem direct']); ax.set_ylim(-0.25, 3.5); ax.set_xticks([])
ax.set_title('(d) The two small backward kernels: no tensor core, one pass over memory per CTA (widths schematic, not measured per phase)', loc='left', fontsize=11)
fig.text(0.01, 0.008, 'Colours: orange = tensor core (mma.sync), purple = CUDA core arithmetic, green = S2R (ldmatrix), olive = R2S (register -> shared memory), blue = G2S (cp.async; dark = expected landing on an L2 hit, light = until the wait),\n'
         'red = global memory accessed directly from registers (load / store / atomicAdd). Hatched = width estimated. Launch: fwd grid [16,4,16] x 128 threads, smem 65,536 B, 255 regs; bwd grid [32,4,16] x 256 threads, smem 81,920 B, 255 regs.', fontsize=8.3, color=sub)
fig.tight_layout(rect=(0, 0.045, 1, 1)); p = os.path.join(out, 'overview.png'); fig.savefig(p, dpi=130); print(p)
