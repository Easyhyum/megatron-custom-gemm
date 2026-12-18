#!/usr/bin/env python3
"""Several captures (cases) laid over each other from the start of their load, one figure:
rows = CH1 voltage, CH2 current, power V x I, dI/dt;  columns = 0-200 us, 0-500 us, 0-1000 us after the start.

usage: scope_cases.py OUT.png [--title T] [--smooth-us 4] [--windows 200,500,1000] LABEL=PREFIX ...
PREFIX.npz is a capture of dsox_capture.py and PREFIX_analysis.json the result of scope_plot.py (start of the load).
The lines are moving averages over --smooth-us (the voltage has 1 bit = 25 mV steps at 5 V/div); the faint line behind
the voltage is the unsmoothed record. A table of the extremes of every case goes under the graphs and into OUT.md."""
import sys, os, json, argparse, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('items', nargs='+'); ap.add_argument('--title', default='')
ap.add_argument('--smooth-us', type=float, default=4.0); ap.add_argument('--windows', default='200,500,1000'); a = ap.parse_args()
W = [float(x) for x in a.windows.split(',')]; COL = ['#2a7de1', '#f07b2b', '#12b08f', '#e986b4', '#7b5bd6', '#8a8a8a']
C = []
for it in a.items:
    lab, pre = it.split('=', 1); z = np.load(pre + '.npz'); j = json.load(open(pre + '_analysis.json'))
    if j.get('t0_s') is None: print('no start of load in', pre, '- left out'); continue
    t = z['t'].astype(float); dt = t[1] - t[0]; v, c = z['ch1'].astype(float), z['ch2'].astype(float); n = max(1, int(round(a.smooth_us * 1e-6 / dt)))
    sm = lambda y: np.convolve(y, np.ones(n) / n, 'same'); i0 = int(round((j['t0_s'] - t[0]) / dt)); cs = sm(c); k = max(1, int(round(10e-6 / dt)))
    d = np.zeros_like(cs); d[k // 2:-(k - k // 2)] = (cs[k:] - cs[:-k]) / (k * dt) * 1e-6
    C.append(dict(lab=lab, x=(t - t[i0]) * 1e6, raw=v, v=sm(v), c=cs, p=sm(v * c), d=d, i0=i0, dt=dt, idle=float(v[max(0, i0 - int(5e-3 / dt)):i0 - int(0.2e-3 / dt)].mean())))
rows = [('v', 'CH1 voltage [V]', '.3f', 'V'), ('c', 'CH2 current [A]', '.1f', 'A'), ('p', 'power V x I [W]', '.0f', 'W'), ('d', 'dI/dt [A/us] (10 us slope)', '.3f', 'A/us')]
fig, axs = plt.subplots(len(rows), len(W), figsize=(7.2 * len(W), 3.9 * len(rows) + 2.2), squeeze=False)
for ci, w in enumerate(W):
    for ri, (key, yl, fm, un) in enumerate(rows):
        ax = axs[ri][ci]
        for n_, cz in enumerate(C):
            s = slice(max(0, cz['i0'] - int(0.4 * 200e-6 / cz['dt'])), cz['i0'] + int(w * 1e-6 / cz['dt']) + 1); x, y = cz['x'][s], cz[key][s]
            if key == 'v': ax.plot(x, cz['raw'][s], lw=0.3, color=COL[n_ % 6], alpha=0.18)
            ax.plot(x, y, lw=1.5, color=COL[n_ % 6], label=cz['lab'])
            m = x >= 0; kk = int(np.argmin(y[m])) if key == 'v' else int(np.argmax(y[m])); ax.plot(x[m][kk], y[m][kk], 'v' if key != 'v' else '^', color=COL[n_ % 6], ms=7, mfc='none', mew=1.4, zorder=5)
        ax.axvline(0, color='0.5', lw=0.8); ax.grid(alpha=0.25); ax.margins(x=0); [ax.spines[sp].set_visible(False) for sp in ('top', 'right')]
        if ri == 0: ax.set_title(f"0-{w:.0f} us", loc='left', fontsize=12)
        if ci == 0: ax.set_ylabel(yl)
        if ri == len(rows) - 1: ax.set_xlabel('time from the start of the GEMM launch [us]')
        if ri == 0 and ci == len(W) - 1: ax.legend(fontsize=10, frameon=False, loc='lower right')
H = ['case', 'idle V', 'V min', 'drop mV', 'at us', 'I max A', 'at us', 'P max W', 'at us', 'dI/dt max A/us', 'at us']; T = []
for cz in C:
    s = slice(cz['i0'], cz['i0'] + int(W[-1] * 1e-6 / cz['dt']) + 1); x = cz['x'][s]; kv, kc, kp, kd = int(np.argmin(cz['v'][s])), int(np.argmax(cz['c'][s])), int(np.argmax(cz['p'][s])), int(np.argmax(cz['d'][s]))
    T.append([cz['lab'], f"{cz['idle']:.3f}", f"{cz['v'][s][kv]:.3f}", f"{(cz['idle'] - cz['v'][s][kv]) * 1e3:.0f}", f"{x[kv]:.0f}", f"{cz['c'][s][kc]:.1f}", f"{x[kc]:.0f}", f"{cz['p'][s][kp]:.0f}", f"{x[kp]:.0f}", f"{cz['d'][s][kd]:.3f}", f"{x[kd]:.0f}"])
wd = [max(len(str(r[i])) for r in [H] + T) for i in range(len(H))]; txt = '\n'.join('  '.join(str(r[i]).rjust(wd[i]) for i in range(len(H))) for r in [H] + T)
note = f"0-{W[-1]:.0f} us after the start; lines = {a.smooth_us:g} us moving average; markers = lowest voltage / highest current, power, dI/dt of each case; one launch per case (single shot)"
fig.suptitle(a.title, fontsize=13); fig.tight_layout(rect=(0, 0.02 + 0.016 * (len(T) + 3), 1, 0.975)); fig.text(0.04, 0.012, note + '\n\n' + txt, family='monospace', fontsize=9.5, va='bottom')
fig.savefig(a.out, dpi=80)
open(os.path.splitext(a.out)[0] + '.md', 'w').write(f"{a.title}\n\n{note}\n\n| " + ' | '.join(H) + ' |\n|' + '---|' * len(H) + '\n' + '\n'.join('| ' + ' | '.join(r) + ' |' for r in T) + '\n')
print(txt); print('figure:', a.out)
