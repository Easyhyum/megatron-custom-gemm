#!/usr/bin/env python3
"""Measured per-step cycles of the flash_attn 2.7.4 forward / backward kernels and the room each step has to be
stretched. Numbers: results/flash_attn_steps_2026-12-10/steps.txt (trace fork fa_trace/, S=8192, B=4, 1,845 MHz lock)."""
import sys, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
cG, cS, cT, cC, cM, cR, cW, ink, sub = '#257de0', '#00b894', '#f47230', '#8e5bd0', '#c0392b', '#b8860b', '#333333', '#222222', '#666666'
MHZ = 1845.0; out = sys.argv[1] if len(sys.argv) > 1 else '.'
def box(ax, x0, x1, y, txt, c, h=0.9, fs=8, tc='white', alpha=0.95, rot=0):
    ax.add_patch(Rectangle((x0, y), x1 - x0, h, fc=c, ec='white', lw=0.6, alpha=alpha))
    if txt: ax.text((x0 + x1) / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, color=tc, rotation=rot, clip_on=True)
def lab(ax, x, y, txt, c=ink, ha='center', va='bottom', fs=7.6): ax.text(x, y, txt, ha=ha, va=va, fontsize=fs, color=c, clip_on=True)
def style(ax, rows, T, xt, xlabel, title):
    ax.set_yticks([y for y, _ in rows]); ax.set_yticklabels([l for _, l in rows], fontsize=9.5)
    ax.set_xticks(xt); ax.set_xticklabels([f"{x:,.0f}\n{x / MHZ:.2f} us" for x in xt], fontsize=8.5); ax.set_xlabel(xlabel, fontsize=9.5)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0); ax.set_title(title, loc='left', fontsize=11.5)
def room(ax, items, xmax, title):
    """items: (label, colour, used, window_now, window_possible, note)"""
    n = len(items)
    for i, (l, c, used, now, pos, note) in enumerate(items):
        y = n - 1 - i
        if pos: ax.add_patch(Rectangle((0, y + 0.12), pos, 0.66, fc='none', ec=c, lw=1.3, ls='--'))
        if now: ax.add_patch(Rectangle((0, y + 0.12), now, 0.66, fc=c, ec='none', alpha=0.25))
        ax.add_patch(Rectangle((0, y + 0.12), used, 0.66, fc=c, ec='none', alpha=0.95))
        ax.text(max(pos or 0, now or 0, used) + 60, y + 0.45, note, ha='left', va='center', fontsize=8.6, color=ink)
    ax.set_yticks([n - 1 - i + 0.45 for i in range(n)]); ax.set_yticklabels([it[0] for it in items], fontsize=9.5)
    ax.set_xlim(0, xmax); ax.set_ylim(-0.2, n + 0.1); ax.set_xlabel('cycles   (solid = cycles the step takes now, light = window it has now, dashed outline = window it could have)', fontsize=9.5)
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0); ax.set_title(title, loc='left', fontsize=11.5)

# ======================================================================= forward
T = 5090.0
fig, (ax, bx) = plt.subplots(2, 1, figsize=(17, 11.2), gridspec_kw=dict(height_ratios=[1.25, 1.0]))
rC, rT, rS, rG = 0.0, 1.45, 2.9, 4.2
for it in (-1, 0, 1):
    x = it * T; main = it == 0
    box(ax, x + 0, x + 24, rC, '', cW); box(ax, x + 2289, x + 2304, rC, '', cW)
    box(ax, x + 24, x + 154, rG + 1.0, '130' if main else '', cG, h=0.42, fs=7.5); box(ax, x + 2304, x + 2477, rG, '173' if main else '', cG, h=0.42, fs=7.5)
    ax.add_patch(Rectangle((x + 154, rG + 1.0), 2289 - 154, 0.42, fc=cG, ec='none', alpha=0.18)); ax.add_patch(Rectangle((x + 154, rG + 1.0), 710, 0.42, fc=cG, ec='none', alpha=0.55))
    ax.add_patch(Rectangle((x + 2477, rG), T + 24 - 2477, 0.42, fc=cG, ec='none', alpha=0.18)); ax.add_patch(Rectangle((x + 2477, rG), 680, 0.42, fc=cG, ec='none', alpha=0.55))
    box(ax, x + 154, x + 2289, rT, 'Q . K^T    512 mma\nTC 2,061 cyc' if main else 'Q . K^T', cT, fs=9)
    box(ax, x + 2947, x + 5033, rT, 'P . V    512 mma\nTC 2,061 cyc' if main else 'P . V', cT, fs=9)
    for j in range(8): ax.add_patch(Rectangle((x + 154 + j * 2135 / 8 + 3, rS), 24, 0.9, fc=cS, ec='none'))
    for j in range(4): ax.add_patch(Rectangle((x + 2947 + j * 2086 / 4 + 3, rS), 24, 0.9, fc=cS, ec='none'))
    box(ax, x + 2477, x + 2647, rC, '170' if main else '', cC, fs=7.5); box(ax, x + 2647, x + 2907, rC, '260' if main else '', cC, fs=7.5); box(ax, x + 2907, x + 2947, rC, '', cC); box(ax, x + 5033, x + T, rC, '', cC, alpha=0.6)
    ax.axvline(x, color='#cccccc', lw=0.8, zorder=0)
lab(ax, 90, rG + 1.46, 'issue V[n]', cG); lab(ax, 154 + 355, rG + 1.46, 'landing 710', cG); lab(ax, 1500, rG + 1.46, 'window until the wait: 2,135', cG)
lab(ax, 2390, rG + 0.46, 'issue K[n-1]', cG); lab(ax, 2477 + 420, rG + 0.46, 'landing 680', cG); lab(ax, 4200, rG + 0.46, 'window until the wait of the next iteration: 2,640', cG)
lab(ax, 154 + 1067, rS - 0.05, 'ldmatrix Q + K per k-step: about 75 cyc exposed', sub, va='top'); lab(ax, 2947 + 1043, rS - 0.05, 'ldmatrix V per k-step: about 40 cyc exposed', sub, va='top')
lab(ax, 2640, rC - 0.05, 'row max +\nrescale O', cC, va='top', ha='right'); lab(ax, 2660, rC - 0.05, 'exp2 +\nrow sum', cC, va='top', ha='left'); lab(ax, 2960, rC + 0.95, 'to bf16 40', cC, ha='left')
lab(ax, 12, rC - 0.05, 'wait 24', cW, va='top'); lab(ax, 2289, rC + 0.95, 'wait 15', cW, ha='right'); lab(ax, 5062, rC - 0.05, 'clear 57', cC, va='top', ha='right')
ax.annotate('', xy=(2947, rT + 1.08), xytext=(2289, rT + 1.08), arrowprops=dict(arrowstyle='<->', color=ink, lw=0.9)); lab(ax, 2618, rT + 1.1, 'TC idle 658', ink)
ax.set_xlim(-0.06 * T, 1.3 * T); ax.set_ylim(-0.75, rG + 1.75)
style(ax, [(rC + .45, 'CUDA core'), (rT + .45, 'TC\n(mma.sync)'), (rS + .45, 'S2R\n(ldmatrix)'), (rG + .7, 'G2S\n(cp.async)')], T, [0, 1000, 2000, 3000, 4000, T, 6000],
      'cycles from the start of one key-block iteration (us at 1,845 MHz)', 'FORWARD  flash_fwd_kernel: one iteration = 5,090 cycles, measured (TC 81 %, CUDA core 10 %, G2S issue 6 %, S2R 2 %, waits 1 %)')
room(bx, [
    ('G2S  V[n]\n16,384 B', cG, 710, 2135, 5090, 'lands in 710; window 2,135 now -> 2,790 by waiting only before P.V (no extra memory) -> 5,090 with a 2nd V buffer (+16 KB smem)'),
    ('G2S  K[n-1]\n16,384 B', cG, 680, 2640, 5090, 'lands in 680; window 2,640 now -> 5,090 with a 2nd K buffer (+16 KB smem; 36 KB are free)'),
    ('S2R\nQ, K, V', cS, 115, 0, 0, '115 exposed; already one group per k-step; cannot be read earlier (255 registers in use)'),
    ('CUDA core\nsoftmax', cC, 470, 0, 2556, '470 while the TC is idle; exp2 + sum + bf16 (300) can move into P.V (window 2,556); row max + rescale (170) must stay before P.V'),
    ('TC idle\nper iteration', '#999999', 968, 0, 0, '968 now (658 between the two GEMMs, 310 at the loop boundary) -> about 670 if exp2 is interleaved with P.V'),
    ('TC\n2 GEMMs', cT, 4122, 0, 0, '4,122 = 1,024 mma x 4.0 cyc: the tensor core is saturated, so it can only be stretched by running slower'),
], 9800, 'FORWARD: cycles each step takes and the room it has')
fig.text(0.01, 0.006, 'S = 8192, B = 4, GPU locked at 1,850 MHz; clock64 timestamps from thread 0 of warp 0, steady iterations. Step values +-5 % (softmax parts +-10 %): both kernels use 255 registers and every timestamp perturbs code generation,\n'
         'so intervals come from the least-perturbed builds and are normalised to the uninstrumented period. Landing = separate build that waits directly after the issue. TC = mma count x micro-benchmark (16.1 cyc per mma per warp at 4 warps).', fontsize=8.3, color=sub)
fig.tight_layout(rect=(0, 0.04, 1, 1)); p = os.path.join(out, 'fwd_steps.png'); fig.savefig(p, dpi=130); print(p); plt.close(fig)

# ======================================================================= backward
T = 6385.0
st = [('w', 0, 161, ''), ('T', 161, 1215, 'S = Q.K^T\n1,054'), ('C', 1215, 1421, '206'), ('R', 1421, 1489, ''), ('T', 1489, 2248, 'dP = dO.V^T\n759'), ('C', 2248, 2302, ''), ('Gq', 2302, 2402, ''), ('R', 2402, 2491, ''),
      ('T', 2491, 3565, 'dV += P^T.dO\n1,074'), ('Gd', 3565, 3932, ''), ('T', 3932, 4856, 'dQ = dS.K\n924'), ('L', 4856, 4939, ''), ('A', 4939, 5514, 'atomicAdd dQ\n32,768 B\n575'), ('T', 5514, 6308, 'dK += dS^T.Q\n794'), ('C', 6308, 6385, '')]
fig, (ax, bx) = plt.subplots(2, 1, figsize=(17, 12.4), gridspec_kw=dict(height_ratios=[1.45, 1.0]))
rC, rT, rS, rR, rM, rG = 0.0, 1.45, 2.9, 4.1, 5.3, 6.6
for it in (-1, 0, 1):
    x = it * T; main = it == 0
    for k, a, b, t in st:
        t = t if main else ''
        if k == 'T':
            box(ax, x + a, x + b, rT, t, cT, fs=8.3)
            for j in range(8): ax.add_patch(Rectangle((x + a + j * (b - a) / 8 + 3, rS), 20, 0.9, fc=cS, ec='none'))
        elif k == 'C': box(ax, x + a, x + b, rC, t, cC, fs=7.5)
        elif k == 'R': box(ax, x + a, x + b, rR, '', cR); box(ax, x + a, x + b, rC, '', cC, alpha=0.6)
        elif k == 'w': box(ax, x + a, x + 38, rC, '', cW); box(ax, x + 38, x + b, rM, '', cM, alpha=0.6)
        elif k == 'L': box(ax, x + a, x + b, rM, '', cM, alpha=0.6)
        elif k == 'A': box(ax, x + a, x + b, rM, t, cM, fs=7.5)
        elif k == 'Gq':
            box(ax, x + a, x + b, rG + 1.0, '', cG, h=0.42); ax.add_patch(Rectangle((x + b, rG + 1.0), T + 38 - b, 0.42, fc=cG, ec='none', alpha=0.18)); ax.add_patch(Rectangle((x + b, rG + 1.0), 489, 0.42, fc=cG, ec='none', alpha=0.55))
        elif k == 'Gd':
            box(ax, x + a, x + a + 120, rC, '', cW); box(ax, x + a + 120, x + b, rG, '', cG, h=0.42); ax.add_patch(Rectangle((x + b, rG), T + 38 - b, 0.42, fc=cG, ec='none', alpha=0.18)); ax.add_patch(Rectangle((x + b, rG), 645, 0.42, fc=cG, ec='none', alpha=0.55))
    ax.axvline(x, color='#cccccc', lw=0.8, zorder=0)
lab(ax, 2352, rG + 1.46, 'issue Q[m-1] 100', cG, ha='right'); lab(ax, 2402 + 245, rG + 1.46, 'landing 489', cG); lab(ax, 4700, rG + 1.46, 'window until the next wait: 4,020', cG)
lab(ax, 3800, rG + 0.46, 'barrier + issue dO[m-1] 367', cG, ha='right'); lab(ax, 3932 + 322, rG + 0.46, 'landing 645', cG); lab(ax, 5500, rG + 0.46, 'window 2,490', cG)
lab(ax, 100, rM + 0.95, 'read D\n256 B, 123', cM); lab(ax, 4897, rM + 0.95, 'read LSE 256 B\n83', cM)
lab(ax, 1455, rR + 0.95, 'P 8 KB\n68', cR); lab(ax, 2446, rR + 0.95, 'dS 8 KB\n89', cR)
lab(ax, 1318, rC - 0.05, 'exp2\n4,096 el', cC, va='top'); lab(ax, 2275, rC - 0.05, 'dS = P o (dP - D)\n54', cC, va='top'); lab(ax, 19, rC - 0.05, 'wait 38', cW, va='top'); lab(ax, 3625, rC - 0.05, 'barrier', cW, va='top'); lab(ax, 6346, rC - 0.05, '78', cC, va='top')
lab(ax, 3200, rS - 0.05, 'ldmatrix for every GEMM (dP: dO only, V stays in registers); hidden behind other warps\' mma, not separable', sub, va='top')
ax.set_xlim(-0.05 * T, 1.22 * T); ax.set_ylim(-0.8, rG + 1.75)
style(ax, [(rC + .45, 'CUDA core'), (rT + .45, 'TC, warp 0\n(mma.sync)'), (rS + .45, 'S2R\n(ldmatrix)'), (rR + .45, 'R2S\n(smem store)'), (rM + .45, 'gmem direct\n(ld / atomic)'), (rG + .7, 'G2S\n(cp.async)')], T,
      [0, 1000, 2000, 3000, 4000, 5000, 6000, T, 7000], 'cycles from the start of one query-block iteration (us at 1,845 MHz)',
      'BACKWARD  flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel: one iteration = 6,385 cycles, measured on warp 0 (TC busy 80 % of the SM: 1,280 mma x 4.0 cyc = 5,104)')
room(bx, [
    ('G2S  Q[m-1]\n16,384 B', cG, 489, 4020, 6385, 'lands in 489; window 4,020 now -> 6,385 by issuing at the loop top (the 2nd sQ buffer is already free; no extra memory)'),
    ('G2S  dO[m-1]\n16,384 B', cG, 645, 2490, 6385, 'lands in 645; window 2,490 now -> 6,385 with a 2nd dO buffer (+16 KB smem; 20 KB are free)'),
    ('gmem\natomicAdd dQ', cM, 575, 0, 1369, '575 in one burst (32,768 B read + write) -> can be spread over the dK GEMM that follows (1,369); dK does not depend on it'),
    ('R2S\nP, dS', cR, 157, 0, 0, '157; fixed position: P must be in smem before dV, dS before dV / dQ / dK'),
    ('CUDA core\nexp2, dS', cC, 260, 0, 0, '260 (exp2 206, dS 54); each sits between the GEMM that produces its input and the one that consumes it'),
    ('TC idle\nper iteration', '#999999', 1281, 0, 0, '1,281 = 20 % of the SM, already split into 5 gaps of 80-660 cycles'),
    ('TC\n5 GEMMs', cT, 5104, 0, 0, '5,104 = 1,280 mma x 4.0 cyc (SM saturated at 8 warps); warp 0 is inside GEMM code 4,605 cycles'),
], 12300, 'BACKWARD: cycles each step takes and the room it has')
fig.text(0.01, 0.006, 'S = 8192, B = 4, GPU locked at 1,850 MHz; clock64 timestamps from thread 0 of warp 0, steady iterations, normalised to the uninstrumented period (steps +-5-10 %). With 8 warps the warps drift apart between barriers,\n'
         'so one GEMM takes 540-1,850 cycles on a warp (mean shown) and the TC rows show warp 0 only. Landing = separate build that waits directly after the issue.', fontsize=8.3, color=sub)
fig.tight_layout(rect=(0, 0.035, 1, 1)); p = os.path.join(out, 'bwd_steps.png'); fig.savefig(p, dpi=130); print(p)
