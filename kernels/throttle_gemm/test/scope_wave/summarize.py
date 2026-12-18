#!/usr/bin/env python3
"""Summary of a scope_wave result folder: summary.md, summary.csv, summary.png, index.html.

usage: summarize.py OUT_DIR        (OUT_DIR/<kernel>/wave_<waves>/{single,burst}/ as written by run.sh)
Saturated values are taken over the last SAT_S seconds of the burst:
  TFLOPS     from the launch log (launches finished in that time x FLOP per launch / time)
  clock, NVML power, temperature   median of the nvidia-smi samples in that time
  current, voltage, power (scope)  mean / min / max of the scope record taken 2.5 s before the end of the burst
'level' compares the TFLOPS of the last SAT_S seconds with the SAT_S seconds before them (1.000 = no longer changing)."""
import sys, os, glob, json, csv, datetime, html, numpy as np
out = sys.argv[1]; SAT_S = 3.0
def nvml(path):
    rows = []
    if os.path.exists(path):
        for r in csv.reader(open(path)):
            try: rows.append((datetime.datetime.strptime(r[0].strip(), '%Y/%m/%d %H:%M:%S.%f').timestamp(), float(r[1]), float(r[2]), float(r[4])))
            except Exception: pass
    return np.array(rows) if rows else np.zeros((0, 4))
def J(p): return json.load(open(p)) if os.path.exists(p) else {}
R = []
for d in sorted(glob.glob(os.path.join(out, '*', 'wave_*'))):
    cfg = os.path.basename(os.path.dirname(d)); f = open(os.path.join(d, 'size.txt')).read().split(); W, ctas, M, N, K, flops = float(f[0]), int(f[1]), int(f[4]), int(f[5]), int(f[6]), float(f[7])
    r = dict(kernel=cfg, waves=W, ctas=ctas, M=M, N=N, K=K, gflop=flops / 1e9, dir=os.path.relpath(d, out))
    js = J(os.path.join(d, 'single', 'scope_analysis.json')); w = js.get('windows', {}).get('0-50 ms', {}); lat = js.get('launch_latency_us', {})
    r.update(single_us=lat.get('min'), single_tflops=flops / lat['min'] / 1e6 if lat.get('min') else None, s_vdrop=w.get('V_drop_mV'), s_vdrop_at=w.get('t_Vmin_us'), s_imax=w.get('I_max'), s_pmax=w.get('P_max'),
             s_didt=w.get('didt_max_A_per_us'), s_didt_min=w.get('didt_min_A_per_us'), s_vover=w.get('V_over_mV'), idle_v=js.get('idle_V'), idle_a=js.get('idle_A'), single_edge=js.get('edge_found'))
    lg = os.path.join(d, 'burst', 'launches.log'); B, G = None, []
    if os.path.exists(lg):
        for l in open(lg):
            x = l.split()
            if x and x[0] == 'B' and x[1] == '0': B = float(x[2])
            elif x and x[0] == 'G' and x[1] == '0': G.append((float(x[2]) * 1e-6, int(x[3])))
    if B is not None and G:
        e = np.array([g[0] for g in G]); q = np.array([g[1] for g in G]); T = e[-1]
        tf = lambda a, b: flops * q[(e > a) & (e <= b)].sum() / (b - a) / 1e12
        r.update(burst_s=T, sat_tflops=tf(T - SAT_S, T), level=tf(T - SAT_S, T) / tf(T - 2 * SAT_S, T - SAT_S) if T > 2 * SAT_S + 0.5 else None, first_s_tflops=tf(0, 1.0), sat_launch_us=SAT_S * 1e6 / q[(e > T - SAT_S)].sum(),
                 tflops_per_s=[tf(s, s + 1.0) for s in range(int(T))])
        nv = nvml(os.path.join(d, 'burst', 'nvml.csv')); m = (nv[:, 0] > B + T - SAT_S) & (nv[:, 0] <= B + T)
        if m.any(): r.update(sat_clock=float(np.median(nv[m, 1])), sat_nvml_w=float(np.median(nv[m, 2])), sat_temp=float(nv[m, 3].max()))
        r['clock_per_s'] = [float(np.median(nv[(nv[:, 0] > B + s) & (nv[:, 0] <= B + s + 1), 1])) if ((nv[:, 0] > B + s) & (nv[:, 0] <= B + s + 1)).any() else None for s in range(int(T))]
        r['nvml_w_per_s'] = [float(np.median(nv[(nv[:, 0] > B + s) & (nv[:, 0] <= B + s + 1), 2])) if ((nv[:, 0] > B + s) & (nv[:, 0] <= B + s + 1)).any() else None for s in range(int(T))]
    sp = os.path.join(d, 'burst', 'scope_sat.npz')
    if os.path.exists(sp):
        z = np.load(sp); v, c = z['ch1'].astype(float), z['ch2'].astype(float); p = v * c
        r.update(sat_a=c.mean(), sat_a_min=c.min(), sat_a_max=c.max(), sat_v=v.mean(), sat_v_min=v.min(), sat_v_max=v.max(), sat_w=p.mean(), sat_w_max=p.max(), sat_w_min=p.min())
    jf = J(os.path.join(d, 'burst', 'scope_first_analysis.json')); w = jf.get('windows', {}).get('0-50 ms', {})
    r.update(b_vdrop=w.get('V_drop_mV'), b_didt=w.get('didt_max_A_per_us'), b_imax=w.get('I_max'), b_pmax=w.get('P_max'))
    R.append(r)
json.dump(R, open(os.path.join(out, 'summary.json'), 'w'), indent=1, default=float)
f = lambda x, n=1: '' if x is None else f'{x:.{n}f}'
H1 = ['kernel', 'waves', 'CTAs', 'M,N,K', 'GFLOP', 'launch us', 'TFLOPS', 'idle V', 'V drop mV', 'at us', 'V over mV', 'I max A', 'P max W', 'dI/dt max A/us', 'dI/dt min A/us']
T1 = [[r['kernel'], f(r['waves'], 1), r['ctas'], f"{r['M']},{r['N']},{r['K']}", f(r['gflop']), f(r.get('single_us')), f(r.get('single_tflops')), f(r.get('idle_v'), 3), f(r.get('s_vdrop'), 0), f(r.get('s_vdrop_at')), f(r.get('s_vover'), 0),
       f(r.get('s_imax')), f(r.get('s_pmax'), 0), f(r.get('s_didt'), 3), f(r.get('s_didt_min'), 3)] for r in R]
H2 = ['kernel', 'waves', 'launch us', 'TFLOPS sat', 'TFLOPS 1st s', 'level', 'clock MHz', 'NVML W', 'temp C', 'scope W mean', 'scope W max', 'I mean A', 'I min A', 'I max A', 'V mean', 'V min', 'V max', 'start V drop mV', 'start dI/dt A/us']
T2 = [[r['kernel'], f(r['waves'], 1), f(r.get('sat_launch_us')), f(r.get('sat_tflops')), f(r.get('first_s_tflops')), f(r.get('level'), 3), f(r.get('sat_clock'), 0), f(r.get('sat_nvml_w'), 0), f(r.get('sat_temp'), 0), f(r.get('sat_w'), 0), f(r.get('sat_w_max'), 0),
       f(r.get('sat_a')), f(r.get('sat_a_min')), f(r.get('sat_a_max')), f(r.get('sat_v'), 3), f(r.get('sat_v_min'), 3), f(r.get('sat_v_max'), 3), f(r.get('b_vdrop'), 0), f(r.get('b_didt'), 3)] for r in R]
md = lambda H, T: '| ' + ' | '.join(H) + ' |\n|' + '---|' * len(H) + '\n' + '\n'.join('| ' + ' | '.join(map(str, t)) + ' |' for t in T) + '\n'
open(os.path.join(out, 'summary.md'), 'w').write(f"# scope_wave summary\n\n## single isolated launch (first launch after 3 s idle; values within 50 ms of the start)\n\n{md(H1, T1)}\n## burst, saturated (last {SAT_S:.0f} s of the burst)\n\n{md(H2, T2)}")
with open(os.path.join(out, 'summary.csv'), 'w') as fh:
    keys = [k for k in R[0] if not k.endswith('_per_s')] if R else []; cw = csv.writer(fh); cw.writerow(keys); [cw.writerow([r.get(k) for k in keys]) for r in R]
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ks = sorted({r['kernel'] for r in R}); col = dict(zip(ks, ['tab:blue', 'tab:red', 'tab:green', 'tab:gray']))
P = [('single_us', 'single launch: time [us]', True), ('single_tflops', 'single launch: TFLOPS', False), ('s_vdrop', 'single launch: voltage drop [mV]', False), ('s_didt', 'single launch: max dI/dt [A/us]', False),
     ('s_imax', 'single launch: max current [A]', False), ('s_pmax', 'single launch: max power V x I [W]', False), ('sat_tflops', 'burst, saturated: TFLOPS', False), ('sat_clock', 'burst, saturated: clock [MHz]', False),
     ('sat_nvml_w', 'burst, saturated: NVML power [W]', False), ('sat_w', 'burst, saturated: scope power, mean [W]', False), ('sat_a', 'burst, saturated: current, mean [A]', False), ('sat_a_max', 'burst, saturated: current, max [A]', False)]
fig, axs = plt.subplots(4, 4, figsize=(26, 19)); axs = axs.ravel()
for ax, (k, lab, logy) in zip(axs, P):
    for kn in ks:
        rr = [r for r in R if r['kernel'] == kn and r.get(k) is not None]
        ax.plot([r['waves'] for r in rr], [r[k] for r in rr], 'o-', ms=3.5, lw=0.9, color=col[kn], label=kn)
    ax.set_xscale('log', base=2); ax.set_xlabel('waves (CTAs / SMs)'); ax.set_title(lab, fontsize=10); ax.grid(alpha=0.3, which='both'); ax.legend(fontsize=8)
    if logy: ax.set_yscale('log')
for ax, (k, lab) in zip(axs[12:], [('tflops_per_s', 'burst: TFLOPS, second by second'), ('clock_per_s', 'burst: clock [MHz], second by second'), ('nvml_w_per_s', 'burst: NVML power [W], second by second'), (None, '')]):
    if k is None: ax.axis('off'); continue
    for r in R:
        y = r.get(k)
        if y: ax.plot(np.arange(len(y)) + 0.5, [np.nan if v is None else v for v in y], lw=0.7, color=plt.cm.viridis(np.log2(max(r['waves'], 0.5) * 2) / 7.1), ls='-' if r['kernel'] == ks[0] else '--')
    ax.set_xlabel('time in the burst [s]  (colour: dark = few waves, yellow = many)'); ax.set_title(lab, fontsize=10); ax.grid(alpha=0.3)
fig.suptitle(f"scope_wave: {os.path.basename(os.path.abspath(out))}   kernels: {', '.join(ks)}", fontsize=13); fig.tight_layout(rect=(0, 0, 1, 0.975)); fig.savefig(os.path.join(out, 'summary.png'), dpi=80)
L = ['<html><head><meta charset="utf-8"><title>scope_wave</title><style>body{font-family:sans-serif}td,th{border:1px solid #ccc;padding:3px 8px;font-size:13px}table{border-collapse:collapse}</style></head><body>',
     f'<h2>scope_wave {html.escape(os.path.basename(os.path.abspath(out)))}</h2><p><a href="summary.png">summary.png</a> · <a href="summary.md">summary.md</a></p><table><tr><th>kernel</th><th>waves</th><th>M,N,K</th><th>single launch</th><th>burst: start</th><th>burst: saturated</th></tr>']
for r in R:
    d = r['dir']; lk = lambda sub, nm: ' · '.join(f'<a href="{d}/{sub}/{nm}{sfx}.png">{lab}</a>' for sfx, lab in (('_analysis', 'all'), ('_power', 'power')) if os.path.exists(os.path.join(out, d, sub, nm + sfx + '.png')))
    L.append(f"<tr><td>{r['kernel']}</td><td>{r['waves']:.1f}</td><td>{r['M']},{r['N']},{r['K']}</td><td>{lk('single', 'scope')}</td><td>{lk('burst', 'scope_first')}</td><td>{lk('burst', 'scope_sat')}</td></tr>")
open(os.path.join(out, 'index.html'), 'w').write('\n'.join(L) + '</table></body></html>')
print(open(os.path.join(out, 'summary.md')).read())
