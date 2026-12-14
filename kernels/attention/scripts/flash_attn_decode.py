#!/usr/bin/env python3
"""Decode step of flash_attn 2.7.4 (flash_attn_with_kvcache, 1 query token, K/V appended; kernel flash_fwd_splitkv_kernel
<128, 64 rows, 128 keys, 4 warps>): measured per-step cycles per key-block iteration for 4 cache lengths x 4 batch sizes.
Input: fa_trace/trd/dec_steps.json (fa_trace/an_dec.py). GPU at the default (unlocked) clock, about 2,300 MHz under this load."""
import sys, os, json, math
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
cG, cS, cT, cC, cW, ink, sub = '#257de0', '#00b894', '#f47230', '#8e5bd0', '#9aa0a6', '#222222', '#666666'
MHZ = 2300.0; out = sys.argv[1] if len(sys.argv) > 1 else '.'
R = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'fa_trace', 'trd', 'dec_steps.json')))
for r in R:
    for k in ('issK', 'smax'):
        if isinstance(r[k], float) and math.isnan(r[k]): r[k] = 0.0
    if r['smax'] == 0: r['smax'] = max(0.0, r['c414'] - r['waitV'] - r['PV'])          # single-iteration CTAs: no K issue, softmax from the 4->14 interval
    r['sum'] = sum(r[k] for k in ('waitK', 'issV', 'QK', 'waitV', 'issK', 'smax', 'PV'))
    r['mhz'] = r['ctas'] / 188 * r['kb'] * r['period'] / r['base'] if r['ctas'] >= 188 and r['kb'] >= 4 else float('nan')
def box(ax, x0, x1, y, txt, c, h=0.9, fs=8, tc='white', alpha=0.95):
    ax.add_patch(Rectangle((x0, y), x1 - x0, h, fc=c, ec='white', lw=0.6, alpha=alpha))
    if txt: ax.text((x0 + x1) / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs, color=tc, clip_on=True)
def lab(ax, x, y, txt, c=ink, ha='center', va='bottom', fs=7.8): ax.text(x, y, txt, ha=ha, va=va, fontsize=fs, color=c, clip_on=True)

# ------------------------------------------------------------------ figure 1: timeline of one iteration (memory-bound case) + room
r = next(x for x in R if x['B'] == 16 and x['S'] == 8192)
seq = [('waitK', cW), ('issV', cG), ('QK', cT), ('waitV', cW), ('issK', cG), ('smax', cC), ('PV', cT)]; pos = {}; p = 0.0
for k, _ in seq: pos[k] = (p, p + r[k]); p += r[k]
T = p
fig, (ax, bx) = plt.subplots(2, 1, figsize=(17, 11), gridspec_kw=dict(height_ratios=[1.3, 1.0]))
rW, rC, rT, rS, rG = 0.0, 1.3, 2.6, 3.9, 5.1
for it in (-1, 0, 1):
    x = it * T; main = it == 0
    box(ax, x + pos['waitK'][0], x + pos['waitK'][1], rW, f"wait for K\n{r['waitK']:,.0f}" if main else '', cW, fs=8.5); box(ax, x + pos['waitV'][0], x + pos['waitV'][1], rW, f"wait for V\n{r['waitV']:,.0f}" if main else '', cW, fs=8.5)
    box(ax, x + pos['QK'][0], x + pos['QK'][1], rT, f"Q.K^T\n512 mma\n{r['QK']:,.0f}" if main else '', cT, fs=8.5); box(ax, x + pos['PV'][0], x + pos['PV'][1], rT, f"P.V\n512 mma\n{r['PV']:,.0f}" if main else '', cT, fs=8.5)
    box(ax, x + pos['smax'][0], x + pos['smax'][1], rC, f"{r['smax']:,.0f}" if main else '', cC, fs=8)
    for j in range(8): ax.add_patch(Rectangle((x + pos['QK'][0] + j * r['QK'] / 8 + 3, rS), 40, 0.9, fc=cS, ec='none')); ax.add_patch(Rectangle((x + pos['PV'][0] + j * r['PV'] / 8 + 3, rS), 40, 0.9, fc=cS, ec='none'))
    box(ax, x + pos['issV'][0], x + pos['issV'][1], rG + 1.0, '', cG, h=0.42); ax.add_patch(Rectangle((x + pos['issV'][1], rG + 1.0), pos['waitV'][1] - pos['issV'][1], 0.42, fc=cG, ec='none', alpha=0.45))
    box(ax, x + pos['issK'][0], x + pos['issK'][1], rG, '', cG, h=0.42); ax.add_patch(Rectangle((x + pos['issK'][1], rG), T + pos['waitK'][1] - pos['issK'][1], 0.42, fc=cG, ec='none', alpha=0.45))
    ax.axvline(x, color='#cccccc', lw=0.8, zorder=0)
fv = pos['waitV'][1] - pos['issV'][1]; fk = T + pos['waitK'][1] - pos['issK'][1]
lab(ax, pos['issV'][0], rG + 1.46, f"issue V[n] 32,768 B: {r['issV']:,.0f}", cG, ha='left'); lab(ax, (pos['issV'][1] + pos['waitV'][1]) / 2 + 900, rG + 1.46, f"V in flight {fv:,.0f} cyc (alone, nothing else running: {r['landV']:,.0f})", cG)
lab(ax, pos['issK'][0], rG + 0.46, f"issue K[n-1] 32,768 B: {r['issK']:,.0f}", cG, ha='right'); lab(ax, pos['issK'][1] + 150, rG + 0.46, f"K in flight {fk:,.0f} cyc", cG, ha='left')
lab(ax, (pos['smax'][0] + pos['smax'][1]) / 2, rC - 0.05, 'softmax', cC, va='top')
lab(ax, pos['QK'][0] + r['QK'] / 2, rS - 0.05, 'ldmatrix Q, K', sub, va='top'); lab(ax, pos['PV'][0] + r['PV'] / 2, rS - 0.05, 'ldmatrix V', sub, va='top')
ax.set_xlim(-0.04 * T, 1.36 * T); ax.set_ylim(-0.5, rG + 1.8)
ax.set_yticks([rW + .45, rC + .45, rT + .45, rS + .45, rG + .7]); ax.set_yticklabels(['waiting\n(no compute)', 'CUDA core', 'TC\n(mma.sync)', 'S2R\n(ldmatrix)', 'G2S\n(cp.async)'], fontsize=9.5)
xt = [0, 4000, 8000, 12000, 16000, T, 20000, 24000]; ax.set_xticks(xt); ax.set_xticklabels([f"{v:,.0f}\n{v / MHZ:.2f} us" for v in xt], fontsize=8.5)
ax.set_xlabel('cycles from the start of one key-block iteration (us at about 2,300 MHz, default clock)', fontsize=9.5)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
ax.tick_params(axis='y', length=0)
ax.set_title(f"DECODE  flash_fwd_splitkv_kernel, memory-bound case (B = 16, cache length 8192): one iteration of 128 keys = {T:,.0f} cycles, measured.  TC {100 * 4122 / T:.0f} %, waiting {100 * (r['waitK'] + r['waitV']) / T:.0f} %", loc='left', fontsize=11.5)
items = [('TC\n2 GEMMs', cT, 4122, T, 'TC busy 4,122 of %s cycles; each burst starts together with a new 32 KB load. Kernel is memory-bound, so the 1,024 mma could be paced over the whole iteration without slowing it' % f'{T:,.0f}'),
         ('TC on padding', '#f9b48a', 4122 * 63 / 64, 0, '63 of the 64 query rows in the tile are padding (decode has 1 query token): about 98 % of these mma compute rows that are never used'),
         ('G2S  V / K\n32,768 B each', cG, r['landV'], fv, 'needs %s alone, takes %s in the kernel (DRAM-limited, 8.2 GB/s per SM); one load is in flight at every moment, so there is nothing left to spread' % (f"{r['landV']:,.0f}", f'{fv:,.0f}')),
         ('CUDA core\nsoftmax', cC, r['smax'], 0, '%s cycles, between Q.K^T and P.V' % f"{r['smax']:,.0f}"),
         ('waiting', cW, r['waitK'] + r['waitV'], 0, '%s cycles per iteration without any compute (cp_async_wait), in two blocks; loads are in flight meanwhile' % f"{r['waitK'] + r['waitV']:,.0f}")]
n = len(items)
for i, (l, c, used, win, note) in enumerate(items):
    y = n - 1 - i
    if win: bx.add_patch(Rectangle((0, y + 0.12), win, 0.66, fc='none', ec=c, lw=1.3, ls='--'))
    bx.add_patch(Rectangle((0, y + 0.12), used, 0.66, fc=c, ec='none', alpha=0.95)); bx.text(max(win, used) + 250, y + 0.45, note, ha='left', va='center', fontsize=8.6, color=ink)
bx.set_yticks([n - 1 - i + 0.45 for i in range(n)]); bx.set_yticklabels([it[0] for it in items], fontsize=9.5); bx.set_xlim(0, 60000); bx.set_ylim(-0.2, n + 0.1)
bx.set_xlabel('cycles   (solid = cycles the step takes now, dashed outline = window it could be spread over)', fontsize=9.5); bx.set_title('DECODE: cycles each step takes and the room it has (same case)', loc='left', fontsize=11.5)
for s in ('top', 'right', 'left'): bx.spines[s].set_visible(False)
bx.tick_params(axis='y', length=0)
fig.text(0.01, 0.006, 'flash_attn_with_kvcache as Megatron calls it for decoding (1 query token, new K/V appended, 16 heads, head dim 128, BF16). Tile 64 query rows x 128 keys, 4 warps, smem 81,920 B, 1 CTA per SM. clock64 timestamps from thread 0 of warp 0, medians over all iterations.\n'
         'Timestamps add little here because the iteration is dominated by waits. "in flight" = from the end of the issue to the end of the wait that needs it; "alone" = separate build that waits directly after the issue.', fontsize=8.3, color=sub)
fig.tight_layout(rect=(0, 0.04, 1, 1)); pth = os.path.join(out, 'decode_steps.png'); fig.savefig(pth, dpi=130); print(pth); plt.close(fig)

# ------------------------------------------------------------------ figure 2: all 16 sizes
fig, ax = plt.subplots(figsize=(17, 9.6)); n = len(R)
cols = [('waitK', cW, 'wait for K'), ('issV', cG, 'issue V'), ('QK', cT, 'Q.K^T (TC)'), ('waitV', '#c4c8cc', 'wait for V'), ('issK', '#7fb2ee', 'issue K'), ('smax', cC, 'softmax'), ('PV', '#f9a06a', 'P.V (TC)')]
for i, r in enumerate(R):
    y = n - 1 - i + (3 - i // 4) * 0.5; p = 0
    for k, c, _ in cols:
        ax.add_patch(Rectangle((p, y + 0.1), r[k], 0.75, fc=c, ec='white', lw=0.5))
        if r[k] > 1100: ax.text(p + r[k] / 2, y + 0.47, f"{r[k]:,.0f}", ha='center', va='center', fontsize=7.6, color='white' if c in (cT, cG, cC, cW) else ink)
        p += r[k]
    gb = 65536 / (r['sum'] / MHZ) / 1e3
    ax.text(p + 250, y + 0.47, f"iteration {r['sum']:,.0f} cyc | TC {100 * 4122 / r['sum']:.0f} % | waiting {100 * (r['waitK'] + r['waitV']) / r['sum']:.0f} % | kernel {r['base']:,.0f} us, {r['tbs']:.2f} TB/s, {r['ctas']} CTAs x {r['kb']} iter"
            + (' + combine %.0f us' % r['comb'] if r['comb'] else ''), ha='left', va='center', fontsize=8.4, color=ink)
    ax.text(-250, y + 0.47, f"S = {r['S']:,}   B = {r['B']}", ha='right', va='center', fontsize=9, color=ink)
ax.set_xlim(-3600, 38500); ax.set_ylim(-0.3, n + 1.9); ax.set_yticks([]); ax.set_xticks([0, 5000, 10000, 15000, 20000]); ax.set_xticklabels([f"{v:,}\n{v / MHZ:.1f} us" for v in (0, 5000, 10000, 15000, 20000)], fontsize=8.5)
ax.set_xlabel('cycles per key-block iteration (128 keys, 65,536 B of K + V), split by step', fontsize=9.5)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=c) for _, c, _ in cols], labels=[l for _, _, l in cols], ncol=7, loc='upper left', bbox_to_anchor=(0.09, 1.0), frameon=False, fontsize=9)
ax.set_title('DECODE  flash_fwd_splitkv_kernel: cycles per iteration by cache length S and batch size B (measured, default clock about 2,300 MHz)', loc='left', fontsize=11.5)
fig.text(0.01, 0.008, 'Rows with 1 iteration per CTA (S = 512 with B <= 16, S = 2048 with B <= 4): the bar is that single iteration. Rows with K + V <= 67 MB in total (B x S <= 8,192 tokens) are re-read from L2 by the benchmark; a real model with many layers would\n'
         'find them in DRAM, so their waits are a lower bound. TC % = 4,122 mma-cycles / iteration; the tensor-core work per iteration is the same in every row (1,024 mma), only the waiting changes.', fontsize=8.3, color=sub)
fig.tight_layout(rect=(0, 0.04, 1, 1)); pth = os.path.join(out, 'decode_sweep.png'); fig.savefig(pth, dpi=130); print(pth)
with open(os.path.join(out, 'decode_steps.txt'), 'w') as f:
    f.write('flash_attn 2.7.4 decode step (flash_attn_with_kvcache: 1 query token, K/V appended), 16 heads, head dim 128, BF16, 2026-12-10\n'
            'kernel flash_fwd_splitkv_kernel<128, 64 rows, 128 keys, 4 warps>, smem 81,920 B, 255 regs, 1 CTA per SM; GPU at the default (unlocked) clock.\n'
            'cycles per key-block iteration (median, thread 0 of warp 0); land = load time when waited for directly after the issue (separate build)\n\n'
            '     S   B splits CTAs it/CTA kernel_us comb_us  TB/s | waitK  issV    QK waitV  issK  smax    PV |   sum  TC% wait% | landV landK | MHz(est)\n')
    for r in R:
        f.write(f"{r['S']:6d} {r['B']:3d} {r['splits']:6d} {r['ctas']:4d} {r['kb']:6d} {r['base']:9.1f} {r['comb']:7.1f} {r['tbs']:5.2f} | {r['waitK']:5.0f} {r['issV']:5.0f} {r['QK']:5.0f} {r['waitV']:5.0f} {r['issK']:5.0f} {r['smax']:5.0f} {r['PV']:5.0f} | {r['sum']:5.0f} {100 * 4122 / r['sum']:4.0f} {100 * (r['waitK'] + r['waitV']) / r['sum']:5.0f} | {r['landV']:5.0f} {r['landK']:5.0f} | {r['mhz']:6.0f}\n")
