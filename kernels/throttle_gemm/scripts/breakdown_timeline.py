#!/usr/bin/env python3
"""Timeline schematic of the baseline kernel (tile 128x256x32, 4 stages, 8 warps): G2S / S2R / TC rows.
Durations are measured (cycles); positions of S2R inside a step follow the code order (schematic)."""
import sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
KB = 2064.5; STEP = KB / 2; LD = 256.0      # k-block period, MMA step, exposed S2R step (8 ldmatrix, 8 warps)
L50, L90, L99 = 0.53, 0.84, 1.2             # G2S arrival after issue, in k-blocks
cG, cS, cT, ink, sub = '#257de0', '#00b894', '#f47230', '#222222', '#666666'
fig, ax = plt.subplots(figsize=(17, 6.6)); NK = 4
rowT, rowS, rowG = 0.0, 1.5, 3.0
for kb in range(-1, NK + 1):
    x0 = kb * KB; lab = f"i{kb:+d}" if kb else "i"
    for s in range(2):  # TC: two MMA steps
        ax.add_patch(Rectangle((x0 + s * STEP + 6, rowT), STEP - 12, 0.9, fc=cT, ec='none', alpha=0.9))
        ax.text(x0 + s * STEP + STEP / 2, rowT + 0.45, f"stage {lab}, step {s}\n32 mma, 1,024 cyc", ha='center', va='center', fontsize=8.5, color='white', clip_on=True)
    # S2R: operands of step 0 of stage kb are read right after P(kb-1); operands of step 1 at the start of the k-block
    ax.add_patch(Rectangle((x0 - STEP + 40, rowS), LD, 0.9, fc=cS, ec='none')); ax.text(x0 - STEP + 40 + LD / 2, rowS + 0.45, f"{lab}\ns0", ha='center', va='center', fontsize=8, color='white', clip_on=True)
    ax.add_patch(Rectangle((x0, rowS), LD, 0.9, fc=cS, ec='none')); ax.text(x0 + LD / 2, rowS + 0.45, f"{lab}\ns1", ha='center', va='center', fontsize=8, color='white', clip_on=True)
    # G2S: issued at P(kb) (after MMA step 0) for stage kb+3
    p = x0 + STEP; lane = rowG + (kb % 2) * 1.05; tgt = f"i{kb + 3:+d}"
    ax.add_patch(Rectangle((p, lane), L99 * KB, 0.9, fc=cG, ec='none', alpha=0.25))
    ax.add_patch(Rectangle((p, lane), L90 * KB, 0.9, fc=cG, ec='none', alpha=0.45))
    ax.add_patch(Rectangle((p + 0.5 * KB, lane), 0.25 * KB, 0.9, fc=cG, ec='none', alpha=0.95))
    ax.text(p + 0.625 * KB, lane + 0.45, f"stage {tgt}", ha='center', va='center', fontsize=9, color='white', clip_on=True)
    ax.text(p + 20, lane + 0.45, f"issue for\nstage {tgt}", ha='left', va='center', fontsize=7.5, color=ink, clip_on=True)
    ax.plot([p, p], [rowT + 0.9, lane], color=sub, lw=0.7, ls=':')
    ax.text(p, rowT - 0.16, f"P({lab})", ha='center', va='top', fontsize=8, color=sub, clip_on=True)
    ax.axvline(x0, color='#cccccc', lw=0.8, zorder=0)
ax.annotate('', xy=(STEP + 2 * KB, rowG - 0.08), xytext=(STEP, rowG - 0.08), arrowprops=dict(arrowstyle='<->', color=ink, lw=1))
ax.text(STEP + KB, rowG - 0.3, 'window: issued at P(i), first read after P(i+2) = 2.0 k-blocks (4,129 cyc)', ha='center', va='top', fontsize=8.5, color=ink)
ax.set_xlim(-0.55 * KB, (NK + 0.05) * KB); ax.set_ylim(-0.75, 5.3)
ax.set_yticks([rowT + 0.45, rowS + 0.45, rowG + 1.0]); ax.set_yticklabels(['TC\n(mma.sync)', 'S2R\n(ldmatrix)', 'G2S\n(cp.async)'], fontsize=10)
xt = [k * KB for k in range(0, NK + 1)]
ax.set_xticks(xt); ax.set_xticklabels([f"{x:,.0f} cyc\n{x / 2298:.2f} us" for x in xt], fontsize=9)
ax.set_xlabel('time from the start of k-block i (cycles; us at 2,298 MHz).  One k-block = one stage = 2,064.5 cycles measured in the GEMM', fontsize=9.5)
for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
ax.tick_params(axis='y', length=0)
ax.set_title('Baseline kernel timeline per SM (128x256x32, 4 stages, 8 warps): which stage each lane is working on', loc='left', fontsize=12)
fig.text(0.01, 0.01, 'TC: 64 mma x 32 cyc = 2,048 cyc per stage (8 warps share 4 tensor-core slots).   S2R: 8 ldmatrix.x4 = 4,096 B per warp per step; 256 cyc if exposed, but it overlaps TC waiting (+8 cyc per step); position inside a step is schematic.\n'
         'G2S: 24,576 B per stage issued at P (after MMA step 0); medium = until 90 % landed (0.84 k-block), light = until 99 % (1.2 k-block), dark = busiest quarter (58-69 % of the stage lands there).', fontsize=8.5, color=sub)
fig.tight_layout(rect=(0, 0.07, 1, 1)); out = sys.argv[1] if len(sys.argv) > 1 else 'timeline.png'; fig.savefig(out, dpi=130); print(out)
