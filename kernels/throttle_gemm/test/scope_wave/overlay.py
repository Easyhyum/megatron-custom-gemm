#!/usr/bin/env python3
"""All sizes of a scope_wave result laid over each other from the start of the kernel: voltage, current and power
V x I against the time since the start, one line per number of waves (single isolated launch of every size).

usage: overlay.py OUT_DIR [--kernel base] [--ms 2.0] [--smooth-us 2] [--out FILE.png]
colour = waves (log scale); sizes with a whole number of waves: solid, others: thinner; exactly 1 wave: red.
The start (t = 0) is the start of the current rise found by scope_plot.py in every capture."""
import sys, os, glob, json, argparse, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
ap = argparse.ArgumentParser(); ap.add_argument('out_dir'); ap.add_argument('--kernel', default='base'); ap.add_argument('--ms', type=float, default=2.0)
ap.add_argument('--smooth-us', type=float, default=2.0); ap.add_argument('--out', default=''); ap.add_argument('--capture', default='single/scope'); a = ap.parse_args()
C = []
for d in sorted(glob.glob(os.path.join(a.out_dir, a.kernel, 'wave_*'))):
    pre = os.path.join(d, a.capture)
    if not (os.path.exists(pre + '.npz') and os.path.exists(pre + '_analysis.json')): continue
    j = json.load(open(pre + '_analysis.json'))
    if j.get('t0_s') is None: print('no start found:', d); continue
    f = open(os.path.join(d, 'size.txt')).read().split(); z = np.load(pre + '.npz'); t = z['t'].astype(float); dt = t[1] - t[0]; n = max(1, int(round(a.smooth_us * 1e-6 / dt)))
    sm = lambda y: np.convolve(y, np.ones(n) / n, 'same'); v, c = z['ch1'].astype(float), z['ch2'].astype(float); i0 = int(round((j['t0_s'] - t[0]) / dt))
    s = slice(max(0, i0 - int(0.1 * a.ms * 1e-3 / dt)), min(len(t), i0 + int(a.ms * 1e-3 / dt) + 1)); st = max(1, int(a.ms * 1e-3 / dt / 6000))
    C.append(dict(w=float(f[0]), ctas=int(f[1]), M=f[4], N=f[5], K=f[6], sms=int(f[8]), x=((t - t[i0]) * 1e3)[s][::st], v=sm(v)[s][::st], c=sm(c)[s][::st], p=sm(v * c)[s][::st], us=(j.get('launch_latency_us') or {}).get('min')))
if not C: sys.exit('no captures with a start in ' + a.out_dir)
norm = LogNorm(min(c['w'] for c in C), max(c['w'] for c in C)); cm = plt.cm.viridis
fig, axs = plt.subplots(3, 1, figsize=(19, 15.5), sharex=True)
for ax, (k, lab) in zip(axs, [('v', 'CH1 voltage [V]'), ('c', 'CH2 current [A]'), ('p', 'power P = V x I [W]')]):
    for c in C:
        one = abs(c['w'] - 1) < 1e-6; whole = abs(c['w'] - round(c['w'])) < 1e-6
        ax.plot(c['x'], c[k], color='red' if one else cm(norm(c['w'])), lw=1.8 if one else (1.0 if whole else 0.6), alpha=1 if (one or whole) else 0.8, zorder=5 if one else 2,
                label=f"{c['w']:.1f} waves ({c['ctas']} CTA, M={c['M']} N={c['N']}" + (f", {c['us']:.0f} us" if c['us'] else '') + ')' + ('  = exactly 1 wave' if one else ''))
        if k != 'v' and c['x'][-1] >= a.ms * 0.99 and not one and whole:
            kk = int(np.argmax(c[k])); 
    ax.axvline(0, color='k', lw=0.8, ls='--'); ax.grid(alpha=0.3); ax.margins(x=0); ax.set_ylabel(lab); ax.set_title(lab + '  (t = 0 at the start of the current rise)', fontsize=11)
    ax.xaxis.set_major_locator(plt.MultipleLocator(a.ms / 20)); ax.tick_params(labelbottom=True, labelsize=8)
    if k == 'p': tb = max(c['p'].max() for c in C); ax.text(0.995, 0.97, f"highest power of all sizes: {tb:.0f} W", transform=ax.transAxes, ha='right', va='top', fontsize=9)
    if k == 'c': tb = max(c['c'].max() for c in C); ax.text(0.995, 0.97, f"highest current of all sizes: {tb:.1f} A", transform=ax.transAxes, ha='right', va='top', fontsize=9)
    if k == 'v': tb = min(c['v'].min() for c in C); ax.text(0.995, 0.03, f"lowest voltage of all sizes: {tb:.3f} V", transform=ax.transAxes, ha='right', va='bottom', fontsize=9)
axs[-1].set_xlabel(f"time from the kernel start [ms]; lines = {a.smooth_us:g} us moving average of the 0.4 us samples")
h, l = axs[0].get_legend_handles_labels(); nl = -(-len(l) // 4)
fig.suptitle(f"{os.path.basename(os.path.abspath(a.out_dir))}  {a.kernel}  K={C[0]['K']}, {C[0]['sms']} SMs: {len(C)} sizes, single isolated launch each, first {a.ms:g} ms\ncolour = waves (CTAs / SMs); thick = whole number of waves, thin = partly filled last wave, red = exactly 1 wave", fontsize=13)
fig.tight_layout(rect=(0, 0.035 + 0.0125 * nl, 0.93, 0.955)); fig.legend(h, l, loc='lower left', bbox_to_anchor=(0.03, 0.005), ncol=4, fontsize=8)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cm), cax=fig.add_axes([0.945, 0.25, 0.012, 0.5])); cb.set_label('waves')
out = a.out or os.path.join(a.out_dir, f"wave_overlay_{a.kernel}_{a.ms:g}ms.png"); fig.savefig(out, dpi=80); print('figure:', out)
