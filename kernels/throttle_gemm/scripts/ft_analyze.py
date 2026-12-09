#!/usr/bin/env python3
"""Frequency-trace analysis: representative run (medoid after outlier removal), window means, plots.
usage: ft_analyze.py <dir with ft_<op>_<cfg>.bin>"""
import sys, os, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = sys.argv[1] if len(sys.argv) > 1 else '.'
ops = [('oproj', 'O-proj 8192x2048x2048'), ('down', 'down 8192x2048x8192'), ('upgate', 'up+gate 8192x16384x2048'), ('lmhead', 'LM head 8192x128256x2048')]
cfgs = [('base', '1 baseline', '#257de0'), ('g2s3_s2r', '2 G2S 3-way + S2R', '#f47230'), ('base_sm', '3a baseline + SM stagger', '#00b894'), ('g2s3_s2r_sm', '3b G2S/S2R + SM stagger', '#ee7fac')]
grid = np.arange(-80, 1000.1, 2.0); W = 6
def load(f):
    d = np.fromfile(f, dtype=np.uint64); n = int(d[2]); rec = d.reshape(-1, 2 * n + 4); out = []
    for r in rec:
        s = r[4:].reshape(n, 2).astype(np.int64); g = s[:, 0] - int(r[0]); c = s[:, 1]
        fr = (c[W:] - c[:-W]) / (g[W:] - g[:-W]) * 1000.0; tm = (g[W:] + g[:-W]) / 2000.0
        out.append((int(r[1]) / 1000.0, np.interp(grid, tm, fr, left=np.nan, right=np.nan)))
    return out
rows = []; rep = {}
for op, _ in ops:
    for cf, lab, _c in cfgs:
        runs = load(f'{D}/ft_{op}_{cf}.bin'); kt = np.array([r[0] for r in runs]); C = np.array([r[1] for r in runs])
        ok = ~np.isnan(C).any(axis=1)
        idle = C[:, (grid >= -80) & (grid < -10)].mean(axis=1)
        if cf == 'base': state = np.median(idle[ok])  # idle clock has two states (about 2290 / 2430 MHz): compare within the baseline's
        nstate = int((np.abs(idle - state) < 40).sum()); ok &= np.abs(idle - state) < 40
        med = np.nanmedian(C[ok], axis=0); dist = np.sqrt(np.nanmean((C - med) ** 2, axis=1))
        def inl(x):
            m = np.median(x[ok]); mad = np.median(np.abs(x[ok] - m)) * 1.4826 + 1e-9; return np.abs(x - m) < 3 * mad
        keep = ok & inl(kt) & (dist < np.median(dist[ok]) + 3 * 1.4826 * np.median(np.abs(dist[ok] - np.median(dist[ok]))))
        i = int(np.argmin(np.where(keep, dist, 1e9))); c = C[i]; rep[(op, cf)] = (c, kt[i])
        w = lambda a, b: float(np.mean(c[(grid >= a) & (grid < b)]))
        post = (grid >= 0); j = int(np.argmin(np.where(post, c, 1e9)))
        K = C[keep]; wk = lambda a, b: K[:, (grid >= a) & (grid < b)].mean(axis=1)
        rows.append(f"{op:7s} {cf:12s} run#{i:3d} idle-state runs {nstate:3d}/100 kept {keep.sum():3d} kernel {kt[i]:8.1f} us | idle {w(-80,-10):6.0f} | 0-200 {w(0,200):6.0f} 0-500 {w(0,500):6.0f} 0-1000 {w(0,1000):6.0f} | min {c[j]:6.0f} @ {grid[j]:5.0f} us | drop {w(-80,-10)-c[j]:5.0f} | max slope {np.min(np.diff(c[post])) / 2:6.1f} MHz/us | kept-run mean±sd 0-200 {wk(0,200).mean():.0f}±{wk(0,200).std():.1f} min {K[:,post].min(axis=1).mean():.0f}±{K[:,post].min(axis=1).std():.1f}")
print("\n".join(rows)); open(f'{D}/summary.txt', 'w').write("\n".join(rows) + "\n")
np.savetxt(f'{D}/representative_mhz.csv', np.column_stack([grid] + [rep[(o, c)][0] for o, _ in ops for c, _, _ in cfgs]), delimiter=',', fmt='%.1f',
           header='t_us,' + ','.join(f'{o}_{c}' for o, _ in ops for c, _, _ in cfgs), comments='')
for op, title in ops:
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    for a, hi in zip(ax, (200, 500, 1000)):
        for cf, lab, col in cfgs:
            c, kt = rep[(op, cf)]; m = grid <= hi
            a.plot(grid[m], c[m], color=col, lw=1.6, label=lab)
        kt = rep[(op, 'base')][1]
        a.axvline(0, color='#9c9c9c', lw=0.8)
        if kt < hi: a.axvline(kt, color='#9c9c9c', lw=0.8, ls='--'); a.text(kt, a.get_ylim()[0], ' kernel end', fontsize=8, color='#555', va='bottom')
        a.set_xlim(-80, hi); a.set_title(f'0-{hi} us', fontsize=10, loc='left'); a.set_xlabel('time from GEMM start (us)')
        a.grid(color='#e6e6e6', lw=0.6); [s.set_visible(False) for s in (a.spines['top'], a.spines['right'])]
    ax[0].set_ylabel('SM clock (MHz)'); ax[2].legend(frameon=False, fontsize=9, loc='lower right')
    fig.suptitle(f'{title}: SM clock after launch (representative run of 100, 50 ms idle)', fontsize=12, x=0.01, ha='left')
    fig.tight_layout(); fig.savefig(f'{D}/freq_{op}.png', dpi=130); plt.close(fig)
