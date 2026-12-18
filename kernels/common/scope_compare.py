#!/usr/bin/env python3
"""Several captures of the same operation in one figure (for example cuBLAS, CUTLASS baseline, C0).

usage: scope_compare.py OUT.png [--title TEXT] LABEL=PREFIX [LABEL=PREFIX ...]
  PREFIX.npz is a capture of dsox_capture.py and PREFIX_analysis.json the result of scope_plot.py on it (run that first).
  Every capture is shifted to its own start of the load (t = 0).
  rows   : CH1 voltage, CH2 current, power V x I, dI/dt (10 us slope)
  columns: 0-200 us, 0-1 ms, 0-10 ms after the start, and one kernel launch in steady state (mean of the launches
           after the sixth, laid over each other from their own start)
  below  : table with throughput, power, voltage drop and dI/dt of every capture; also written to OUT.md."""
import argparse, json, os, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--title', default=''); ap.add_argument('items', nargs='+'); a = ap.parse_args()
def mavg(x, n):
    n = max(1, int(n)); c = np.cumsum(np.insert(x, 0, 0.0)); m = (c[n:] - c[:-n]) / n
    return np.concatenate([np.full(n // 2, m[0]), m, np.full(len(x) - len(m) - n // 2, m[-1])]) if n > 1 else x
D = []
for it in a.items:
    lab, pre = it.split('=', 1); z = np.load(pre + '.npz'); j = json.load(open(pre + '_analysis.json'))
    t = z['t'].astype(float); v = z['ch1'].astype(float); c = z['ch2'].astype(float); dt = t[1] - t[0]
    K = max(1, int(round(10e-6 / dt / 2))); cs = mavg(c, 2 * K + 1); d = np.zeros(len(c)); d[K:-K] = (cs[2 * K:] - cs[:-2 * K]) / (2 * K * dt) * 1e-6
    D.append(dict(lab=lab, t=t, y=[v, c, v * c, d], dt=dt, j=j))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
NAMES = ['CH1 voltage [V]', 'CH2 current [A]', 'power V x I [W]', 'dI/dt [A/us]']; WINS = [(200e-6, '0-200 us'), (1e-3, '0-1 ms'), (10e-3, '0-10 ms')]
COL = ['tab:gray', 'tab:blue', 'tab:red', 'tab:green', 'tab:purple', 'tab:orange']
fig = plt.figure(figsize=(24, 19)); gs = fig.add_gridspec(5, 4, height_ratios=[1, 1, 1, 1, 0.75])
for ri in range(4):
    for ci, (w, name) in enumerate(WINS):
        ax = fig.add_subplot(gs[ri, ci]); u, ul = (1e6, 'us') if w <= 1e-3 else (1e3, 'ms')
        for n, e in enumerate(D):
            if e['j'].get('t0_s') is None: continue
            i0 = int(round((e['j']['t0_s'] - e['t'][0]) / e['dt'])); s = slice(max(0, i0 - int(0.2 * w / e['dt'])), min(len(e['t']), i0 + int(w / e['dt'])))
            ax.plot((e['t'][s] - e['j']['t0_s']) * u, e['y'][ri][s], lw=0.8, color=COL[n % 6], label=e['lab'], alpha=0.85)
        ax.axvline(0, color='k', lw=0.6, ls='--'); ax.grid(alpha=0.3); ax.margins(x=0)
        if ri == 0: ax.set_title(name + ' after the start of the load', fontsize=11); ax.legend(fontsize=9)
        if ci == 0: ax.set_ylabel(NAMES[ri])
        if ri == 3: ax.set_xlabel(f'time from the start of the load [{ul}]')
    ax = fig.add_subplot(gs[ri, 3])
    for n, e in enumerate(D):
        mk, t0 = e['j'].get('marks_s'), e['j'].get('t0_s')
        if not mk or t0 is None: continue
        L1 = e['j']['burst']['mean_launch_us'] * 1e-6; i0 = int(round((t0 - e['t'][0]) / e['dt'])); idx = i0 + np.round(np.array(mk) / e['dt']).astype(int)
        npre, npost = max(2, int(0.15 * L1 / e['dt'])), max(8, int(1.25 * L1 / e['dt'])); idx = idx[6:]; idx = idx[(idx - npre >= 0) & (idx + npost < len(e['t']))][:400]
        if len(idx) == 0: continue
        seg = np.stack([e['y'][ri][k - npre:k + npost] for k in idx]).mean(0); x = np.arange(-npre, npost) * e['dt'] / L1
        ax.plot(x, seg, lw=1.2, color=COL[n % 6], label=f"{e['lab']} ({L1 * 1e6:.0f} us, {len(idx)} launches)")
    ax.axvline(0, color='purple', lw=0.7); ax.axvline(1, color='purple', lw=0.7, ls='--'); ax.grid(alpha=0.3); ax.margins(x=0)
    if ri == 0: ax.set_title('one launch in steady state (mean), time in units of the launch', fontsize=11); ax.legend(fontsize=8)
    if ri == 3: ax.set_xlabel('time from the start of the launch / launch time')
H = ['capture', 'TFLOPS', 'launch us', 'P loaded W (scope)', 'P NVML W', 'idle V', 'V drop mV (0-1 ms)', 'at us', 'V drop mV (0-50 ms)', 'I max A', 'P max W', 'dI/dt max A/us (0-1 ms)', 'rise 10-90 % us']
R = []
for e in D:
    j = e['j']; w1 = j.get('windows', {}).get('0-1 ms', {}); w50 = j.get('windows', {}).get('0-50 ms', {}); tf = ''
    for s in j.get('info', []):
        if 'median=' in s: tf = s.split('median=')[1].split()[0]
    f = lambda x, n=1: '' if x is None else f'{x:.{n}f}'
    R.append([e['lab'], tf, f((j.get('burst') or {}).get('mean_launch_us')), f(j.get('scope_power_loaded_mean_W'), 0), f(j.get('nvml_power_in_burst_W'), 0), f(j.get('idle_V'), 3),
              f(w1.get('V_drop_mV'), 0), f(w1.get('t_Vmin_us')), f(w50.get('V_drop_mV'), 0), f(w50.get('I_max')), f(w50.get('P_max'), 0), f(w1.get('didt_max_A_per_us'), 3), f(j.get('rise_10_90_us'))])
ax = fig.add_subplot(gs[4, :]); ax.axis('off'); wd = [max(len(str(r[i])) for r in [H] + R) for i in range(len(H))]
txt = '\n'.join('  '.join(str(c).rjust(wd[i]) for i, c in enumerate(r)) for r in [H] + R); ax.text(0.0, 0.95, txt, family='monospace', fontsize=10.5, va='top', transform=ax.transAxes)
fig.suptitle(a.title, fontsize=13); fig.tight_layout(rect=(0, 0, 1, 0.975)); fig.savefig(a.out, dpi=80)
open(os.path.splitext(a.out)[0] + '.md', 'w').write('| ' + ' | '.join(H) + ' |\n|' + '---|' * len(H) + '\n' + '\n'.join('| ' + ' | '.join(map(str, r)) + ' |' for r in R) + '\n')
print(txt); print('figure:', a.out)
