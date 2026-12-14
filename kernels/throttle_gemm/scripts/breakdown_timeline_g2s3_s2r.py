#!/usr/bin/env python3
"""Timeline schematic of the throttled kernel --stagger 82003 (G2S 3-way split over 1.0 k-block + S2R spread
over the whole MMA step), same layout as breakdown_timeline.py (baseline): G2S / S2R / TC rows.
Durations are measured (cycles); positions inside a step follow the code order (mma.sync index), schematic.
Sources (up+gate 8192x16384x2048, 2026-12-09): k-block period = phase trace --stagger 1082003;
G2S landing = bandwidth trace --stagger 182003 (scripts/bw_analyze.py); S2R / TC = scripts/breakdown_time.cu."""
import sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
KB = 2072.1; STEP = KB / 2; LD1 = 256.0 / 8  # k-block period, MMA step, one exposed ldmatrix.x4 (8 warps)
NMMA = 32                                    # mma.sync per step
PARTS = [  # issue position (mma.sync after the stock issue point P, of 64), landed 50 / 90 / 99 % after issue (k-blocks)
    (0, 0.34, 0.59, 1.16, 'A'), (21, 0.22, 0.65, 1.34, 'B lo'), (42, 0.37, 0.49, 1.37, 'B hi')]
cG, cS, cT, ink, sub = '#257de0', '#00b894', '#f47230', '#222222', '#666666'
fig, ax = plt.subplots(figsize=(17, 7.4)); NK = 4
rowT, rowS, rowG = 0.0, 1.6, 3.5
LANE, SUBH = 1.35, 0.38
for kb in range(-2, NK + 1):
    x0 = kb * KB; lab = f"i{kb:+d}" if kb else "i"; nxt = f"i{kb + 1:+d}" if kb + 1 else "i"
    for s in range(2):  # TC: two MMA steps
        ax.add_patch(Rectangle((x0 + s * STEP + 6, rowT), STEP - 12, 0.9, fc=cT, ec='none', alpha=0.9))
        ax.text(x0 + s * STEP + STEP / 2, rowT + 0.45, f"stage {lab}, step {s}\n32 mma, 1,036 cyc", ha='center', va='center', fontsize=8.5, color='white', clip_on=True)
        # S2R: one ldmatrix.x4 before every 4th mma.sync of the step, for the operands of the NEXT step
        tgt = f"{lab} s1" if s == 0 else f"{nxt} s0"
        for j in range(8):
            ax.add_patch(Rectangle((x0 + s * STEP + j * 4 / NMMA * STEP + 4, rowS), LD1, 0.9, fc=cS, ec='none'))
        ax.text(x0 + s * STEP + STEP / 2, rowS - 0.06, f"8 x ldmatrix for {tgt}", ha='center', va='top', fontsize=7.5, color=sub, clip_on=True)
    # G2S: stage kb+3 is opened at P(kb) (after MMA step 0) and issued in 3 parts
    p = x0 + STEP; lane = rowG + (kb % 2) * LANE; tgt = f"i{kb + 3:+d}"
    for n, (pos, l50, l90, l99, name) in enumerate(PARTS):
        xi = p + pos / 64 * KB; y = lane + (2 - n) * (SUBH + 0.03)
        ax.add_patch(Rectangle((xi, y), l99 * KB, SUBH, fc=cG, ec='none', alpha=0.22))
        ax.add_patch(Rectangle((xi, y), l90 * KB, SUBH, fc=cG, ec='none', alpha=0.45))
        ax.add_patch(Rectangle((xi, y), l50 * KB, SUBH, fc=cG, ec='none', alpha=0.95))
        ax.text(xi + 14, y + SUBH / 2, f"{tgt} p{n} ({name})", ha='left', va='center', fontsize=7.5, color='white', clip_on=True)
        ax.plot([xi, xi], [rowT + 0.9, y], color=sub, lw=0.6, ls=':')
    ax.text(p, rowT - 0.16, f"P({lab})", ha='center', va='top', fontsize=8, color=sub, clip_on=True)
    ax.axvline(x0, color='#cccccc', lw=0.8, zorder=0)
ya = rowG - 0.12
for n, (pos, *_ ) in enumerate(PARTS):
    xi = STEP + pos / 64 * KB
    ax.annotate('', xy=(STEP + 2 * KB, ya - 0.17 * n), xytext=(xi, ya - 0.17 * n), arrowprops=dict(arrowstyle='<->', color=ink, lw=0.9))
ax.text(STEP + 2 * KB + 30, ya - 0.17, 'until the first read after P(i+2): part 0 2.00, part 1 1.67, part 2 1.34 k-blocks.\nThe kernel waits earlier for part 0: it is committed at P(i) with parts 1-2 of the\nprevious stage and that group must be complete at P(i+1) (1.00 k-block).', ha='left', va='center', fontsize=8.5, color=ink)
ax.set_xlim(-0.55 * KB, (NK + 0.05) * KB); ax.set_ylim(-0.75, rowG + 2 * LANE + 0.25)
ax.set_yticks([rowT + 0.45, rowS + 0.45, rowG + LANE]); ax.set_yticklabels(['TC\n(mma.sync)', 'S2R\n(ldmatrix)', 'G2S\n(cp.async)'], fontsize=10)
xt = [k * KB for k in range(0, NK + 1)]
ax.set_xticks(xt); ax.set_xticklabels([f"{x:,.0f} cyc\n{x / 2298:.2f} us" for x in xt], fontsize=9)
ax.set_xlabel('time from the start of k-block i (cycles; us at 2,298 MHz).  One k-block = one stage = 2,072.1 cycles measured in the GEMM (baseline 2,064.5)', fontsize=9.5)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
ax.tick_params(axis='y', length=0)
ax.set_title('C0 kernel timeline per SM (--stagger 82003: G2S 3-way split + S2R spread; 128x256x32, 4 stages, 8 warps)', loc='left', fontsize=12)
fig.text(0.01, 0.01, 'TC: 64 mma x 32 cyc = 2,048 cyc per stage.   S2R: one ldmatrix.x4 (512 B per warp, 32 cyc if exposed) before every 4th mma.sync, reading the operands of the next step (+9 cyc per step in the micro-benchmark).\n'
         'G2S: 24,576 B per stage in 3 parts of 8,192 B (p0 = A, p1 / p2 = halves of B) issued at P, P + 21 mma and P + 42 mma (0.33 / 0.66 k-block). Per part: dark = until 50 % landed, medium = 90 %, light = 99 %.\n'
         'Busiest quarter of the k-block receives 31 % of a stage (baseline 70 %). Landing latencies are from the trace build, which runs 5 % slower.', fontsize=8.5, color=sub)
fig.tight_layout(rect=(0, 0.09, 1, 1)); out = sys.argv[1] if len(sys.argv) > 1 else 'timeline_g2s3_s2r.png'; fig.savefig(out, dpi=130); print(out)
