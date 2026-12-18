#!/usr/bin/env python3
"""One PNG per oscilloscope capture: scope graphs, NVML graph, scope against NVML, and the start of the load zoomed in.

usage: scope_plot.py PREFIX [--nvml nvml.csv] [--out PNG] [--title TEXT] [--info TEXT]... [--kernel-us T] [--didt-us D]
       scope_plot.py PREFIX --check-edge       (no figure: exit status 0 when the record holds an idle -> load edge)
  --info       a line of text for the figure (throughput in TFLOPS, kernel time, sizes ...); may be given several times
  --kernel-us  length of one kernel launch in us: drawn as a dotted line in the zooms it falls into
  --size       what one kernel launch computes (shown under the title), --flops its floating-point operations: with the
               launch log they give the line under the title: size, latency of one launch (mean, min, max) and TFLOPS
  --power-png  also write PREFIX_power.png: the power V x I alone, in the same zooms
  --waves N    the kernel runs N waves of CTAs (one CTA per SM and wave): dotted green lines at launch time x k / N in the
               first launch (an estimate: the waves are taken to be equally long)
  --launch-log launch log of the load generator (B / G / E lines, see spike.cu): every kernel launch of the burst in the
               record is marked by a thin vertical line (zooms with up to 150 launches), a row of graphs shows the
               first launches and the mean of the later ones laid over each other from their own start, and the
               NVML power is read where the burst has been running for at least 1.5 s (NVML needs that long to level)
  PREFIX.npz is a capture of dsox_capture.py (CH1 = voltage, CH2 = current). --nvml defaults to nvml.csv next to it
  (nvidia-smi --query-gpu=timestamp,clocks.gr,power.draw,utilization.gpu,temperature.gpu --format=csv,nounits -lms 100).
  Output: PREFIX_analysis.png and PREFIX_analysis.json (the numbers of the table in the figure).

Time zero is the start of the load: the first idle -> load rising edge of the current found in the record
(mean of the 5 ms before it at the idle level). The figure has
  rows   : CH1 voltage, CH2 current, power = V x I, dI/dt
  columns: 0-50 us, 0-200 us, 0-500 us, 0-1 ms, 0-50 ms after the start, and the whole record
  below  : NVML over the whole run (power, clock), NVML against the scope power on the wall-clock axis, and a table with
           the voltage drop and dI/dt of the start.
dI/dt is the slope of the current over --didt-us (10 us), taken on the current averaged over the same time; what it can show is limited by the sample interval, the acquisition
mode (HRES averages) and the bandwidth of the current probe. The scope record is placed on the NVML time axis with
the host clock around the acquisition, good to about 0.1 s."""
import argparse, os, json, csv, datetime, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('prefix'); ap.add_argument('--nvml'); ap.add_argument('--out'); ap.add_argument('--title', default='')
ap.add_argument('--info', action='append', default=[]); ap.add_argument('--kernel-us', type=float); ap.add_argument('--check-edge', action='store_true'); ap.add_argument('--launch-log'); ap.add_argument('--size', default=''); ap.add_argument('--power-png', action='store_true'); ap.add_argument('--waves', type=int, default=0); ap.add_argument('--flops', type=float)
ap.add_argument('--didt-us', type=float, default=10.0, help='time span of the dI/dt slope in us')
a = ap.parse_args()
z = np.load(a.prefix + '.npz'); meta = json.loads(str(z['meta']))
t = z['t'].astype(np.float64); v = z['ch1'].astype(np.float64); cur = z['ch2'].astype(np.float64); N = len(t); dt = float(t[1] - t[0]); p = v * cur
def mavg(x, n):                                   # centred moving average, same length
    n = max(1, min(int(n), len(x)));  k = np.ones(n) / n
    if n == 1: return x.copy()
    c = np.cumsum(np.insert(x, 0, 0.0)); m = (c[n:] - c[:-n]) / n
    return np.concatenate([np.full(n // 2, m[0]), m, np.full(len(x) - len(m) - n // 2, m[-1])])
# dI/dt in A/us: slope over DIDT_US of the current smoothed over the same time (the raw samples are quantised too coarsely to differentiate)
K = max(1, int(round(a.didt_us * 1e-6 / dt / 2))); cs = mavg(cur, 2 * K + 1); didt = np.zeros(N); didt[K:-K] = (cs[2 * K:] - cs[:-2 * K]) / (2 * K * dt) * 1e-6

# ---- start of the load: idle -> load edge of the current
n5, n02 = int(5e-3 / dt), max(1, int(0.2e-3 / dt)); Is = mavg(cur, round(20e-6 / dt)); lo, hi = np.percentile(Is, [1, 99.8]); rng = hi - lo
i0 = None
if rng > 2.0 and N > 2 * n5:
    mid = lo + 0.5 * rng; cross = np.flatnonzero((Is[1:] >= mid) & (Is[:-1] < mid)) + 1
    c1 = np.cumsum(np.insert(cur, 0, 0.0)); cand = [c for c in cross if c >= n5 + n02 and (c1[c - n02] - c1[c - n5]) / (n5 - n02) < lo + 0.15 * rng]
    if cand:
        need = int(50e-3 / dt); ok = [c for c in cand if N - c >= need]; c = ok[0] if ok else cand[0]
        s3 = mavg(cur, 5); pre = s3[c - n5:c - n02]; thr = pre.mean() + max(4 * pre.std(), 0.01 * rng); j = c
        while j > c - n02 and s3[j - 1] > thr: j -= 1
        i0 = j
if a.check_edge: raise SystemExit(0 if i0 is not None else 1)
res = {'info': a.info, 'kernel_us': a.kernel_us, 'file': os.path.basename(a.prefix) + '.npz', 'dt_ns': dt * 1e9, 'points': N, 'edge_found': i0 is not None}
WINS = [(50e-6, '0-50 us'), (200e-6, '0-200 us'), (500e-6, '0-500 us'), (1e-3, '0-1 ms'), (50e-3, '0-50 ms')]
if i0 is not None:
    pre = slice(max(0, i0 - n5), i0 - n02); V0, I0, P0 = v[pre].mean(), cur[pre].mean(), p[pre].mean()
    n1 = int(1e-3 / dt); top = np.percentile(cur[i0:i0 + n1], 90); d = top - I0; s3 = mavg(cur, 3)
    i10 = i0 + int(np.argmax(s3[i0:i0 + n1] >= I0 + 0.1 * d)); i90 = i0 + int(np.argmax(s3[i0:i0 + n1] >= I0 + 0.9 * d)); rise = max((i90 - i10) * dt, dt)
    res.update(idle_V=V0, idle_A=I0, idle_W=P0, idle_V_pp=float(np.ptp(v[pre])), load_A_p90_first_ms=top, step_A=d, rise_10_90_us=rise * 1e6, mean_didt_10_90_A_per_us=0.8 * d / rise * 1e-6, windows={})
    for w, name in WINS:
        s = slice(i0, min(N, i0 + int(round(w / dt)) + 1)); kv, kd = int(np.argmin(v[s])), int(np.argmax(didt[s]))
        res['windows'][name] = dict(V_min=v[s].min(), V_drop_mV=(V0 - v[s].min()) * 1e3, t_Vmin_us=kv * dt * 1e6, V_max=v[s].max(), V_over_mV=(v[s].max() - V0) * 1e3,
                                    I_max=cur[s].max(), P_max=p[s].max(), didt_max_A_per_us=didt[s].max(), t_didt_max_us=kd * dt * 1e6, didt_min_A_per_us=didt[s].min())

# ---- NVML log
NVML_SETTLE_S = 1.5      # measured on the RTX 5090: after a load step power.draw climbs for about 1.4 s before it is level
nv = None; path = a.nvml or os.path.join(os.path.dirname(os.path.abspath(a.prefix)), 'nvml.csv')
if os.path.exists(path):
    rows = []
    for r in csv.reader(open(path)):
        try: rows.append((datetime.datetime.strptime(r[0].strip(), '%Y/%m/%d %H:%M:%S.%f').timestamp(), float(r[1]), float(r[2]), float(r[3]), float(r[4])))
        except Exception: pass
    if rows: nv = np.array(rows)
t_end = meta.get('host_dig_end') or (os.path.getmtime(a.prefix + '.npz') - 0.5)      # host time of the last sample (older captures: file time)
wall = t_end - (t[-1] - t)                                                           # host time of every sample

# ---- kernel launches of the burst in the record (launch log of the load generator)
marks = None; burst = None; sub = a.size
if a.launch_log and os.path.exists(a.launch_log):
    # latency of one launch over all bursts of the run: time of each synchronised group / launches in it
    lat, prev, cur_b = [], 0.0, None
    for l in open(a.launch_log):
        f = l.split()
        if len(f) == 4 and f[0] == 'G':
            if f[1] != cur_b: cur_b, prev = f[1], 0.0
            lat += [(float(f[2]) - prev) / int(f[3])] * int(f[3]); prev = float(f[2])
    if lat:
        lat = np.array(lat); res['launch_latency_us'] = dict(mean=float(lat.mean()), min=float(lat.min()), max=float(lat.max()), median=float(np.median(lat)), launches=int(len(lat)))
        sub += f"{'   |   ' if sub else ''}latency of one launch: mean {lat.mean():.1f} us, min {lat.min():.1f}, max {lat.max():.1f}  ({len(lat)} launches)"
        if a.flops:
            res['tflops'] = dict(mean=a.flops / lat.mean() / 1e6, max=a.flops / lat.min() / 1e6, min=a.flops / lat.max() / 1e6)
            sub += f"   |   {a.flops / 1e9:.1f} GFLOP per launch: mean {res['tflops']['mean']:.1f} TFLOPS, max {res['tflops']['max']:.1f}, min {res['tflops']['min']:.1f}"
if a.launch_log and os.path.exists(a.launch_log) and i0 is not None:
    Bs, Gs, Es = {}, {}, {}
    for l in open(a.launch_log):
        f = l.split()
        if len(f) == 3 and f[0] == 'B': Bs[int(f[1])] = float(f[2])
        elif len(f) == 4 and f[0] == 'G': Gs.setdefault(int(f[1]), []).append((float(f[2]), int(f[3])))
        elif len(f) == 3 and f[0] == 'E': Es[int(f[1])] = float(f[2])
    ref = meta.get('sync_expected_start') or wall[i0]
    ks = [k for k in Bs if k in Gs]
    if ks:
        k = min(ks, key=lambda k: abs(Bs[k] - ref)); st, prev = [], 0.0
        for e, q in Gs[k]: st += [prev + j * (e - prev) / q for j in range(q)]; prev = e
        marks = np.array(st) * 1e-6; burst = dict(index=k, start_unix=Bs[k], on_ms=Es.get(k), launches=len(st), end_s=prev * 1e-6, mean_launch_us=prev / len(st))
        res['burst'] = burst
# ---- figure
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
SIG = [(v, 'CH1 voltage [V]', 'tab:blue'), (cur, 'CH2 current [A]', 'tab:orange'), (p, 'power V x I [W]', 'tab:red'), (didt, f'dI/dt [A/us] ({a.didt_us:g} us slope)', 'tab:green')]
cols = (WINS if i0 is not None else []) + [(None, 'whole record')]
fig = plt.figure(figsize=(5.0 * max(len(cols), 4), 25 if marks is not None else 21)); gs = fig.add_gridspec(8, max(len(cols), 4), height_ratios=[1, 1, 1, 1, 1.15 if marks is not None else 0.01, 0.12, 1.25, 1.15])
tz = t[i0] if i0 is not None else t[0]
for ci, (w, name) in enumerate(cols):
    if w is None: s = slice(0, N); u, ul = 1e3, 'ms'
    else: s = slice(max(0, i0 - int(0.2 * w / dt)), min(N, i0 + int(round(w / dt)) + 1)); u, ul = (1e6, 'us') if w <= 1e-3 else (1e3, 'ms')
    for ri, (y, lab, col) in enumerate(SIG):
        ax = fig.add_subplot(gs[ri, ci]); ax.plot((t[s] - tz) * u, y[s], lw=0.5 if w and w <= 1e-3 else 0.3, color=col, marker='.' if w and w <= 200e-6 else None, ms=2)
        ax.grid(alpha=0.3); ax.margins(x=0)
        # extremes of what the graph shows: value and time above the graph, the point marked in it (voltage and dI/dt: also the minimum)
        xs, ys = (t[s] - tz) * u, y[s]; kmx, kmn = int(np.argmax(ys)), int(np.argmin(ys)); un = ['V', 'A', 'W', 'A/us'][ri]; fm = ['.3f', '.1f', '.0f', '.3f'][ri]
        ax.plot(xs[kmx], ys[kmx], 'v', color='k', ms=7, mfc='none', mew=1.3, zorder=5); note = f"max {ys[kmx]:{fm}} {un} at {xs[kmx]:.1f} {ul}"
        if ri in (0, 3): ax.plot(xs[kmn], ys[kmn], '^', color='k', ms=7, mfc='none', mew=1.3, zorder=5); note = f"min {ys[kmn]:{fm}} {un} at {xs[kmn]:.1f} {ul}   " + note
        ax.text(1.0, 1.01, note, transform=ax.transAxes, ha='right', va='bottom', fontsize=8.5, color='k')
        if i0 is not None: ax.axvline(0, color='k', lw=0.6, ls='--')
        if i0 is not None and ri == 0: ax.axhline(V0, color='gray', lw=0.6, ls=':')
        if w and a.kernel_us and a.kernel_us * 1e-6 <= w and marks is None: ax.axvline(a.kernel_us * 1e-6 * u, color='purple', lw=0.9, ls=':')
        if marks is not None:
            mk = marks[(marks >= t[s][0] - tz) & (marks <= t[s][-1] - tz)]
            if 0 < len(mk) <= 150:
                for x in mk: ax.axvline(x * u, color='purple', lw=0.5, alpha=0.55, ls='-' if len(mk) <= 40 else ':')
            en = burst['end_s']
            if t[s][0] - tz <= en <= t[s][-1] - tz: ax.axvline(en * u, color='purple', lw=1.0, ls='--')
            if a.waves and 1 < a.waves <= 80 and len(marks) and w and burst['mean_launch_us'] * 1e-6 <= 1.2 * w:
                for kk in range(1, a.waves): ax.axvline((marks[0] + kk * burst['mean_launch_us'] * 1e-6 / a.waves) * u, color='green', lw=0.5, ls=':', alpha=0.8)
            if ri == 0: ax.set_title(name + (' after the start' if w else '') + f"   [{len(mk)} launches" + ('' if len(mk) <= 150 else ', not drawn') + ']', fontsize=10, pad=16)
        if ci == 0: ax.set_ylabel(lab)
        if ri == 0 and marks is None: ax.set_title(name + (' after the start' if w else ''), fontsize=11, pad=16)
        if ri == 3: ax.set_xlabel(f"time from the start of the load [{ul}]" if i0 is not None else f"time [{ul}]")
half = max(len(cols), 4) // 2
if marks is not None:
    # launches laid over each other from their own start: the first ones one by one, the later ones as mean and range
    L1 = burst['mean_launch_us'] * 1e-6; npre, npost = max(2, int(0.15 * L1 / dt)), max(8, int(1.25 * L1 / dt)); idx = i0 + np.round(marks / dt).astype(int)
    idx = idx[(idx - npre >= 0) & (idx + npost < N)]; x = (np.arange(-npre, npost)) * dt * (1e6 if L1 < 5e-3 else 1e3); xu = 'us' if L1 < 5e-3 else 'ms'
    first = idx[:6]; later = idx[6:]; later = later[::max(1, len(later) // 400)]; nc = max(len(cols), 4); w3 = nc // 3
    res['fold'] = dict(launches_in_record=int(len(idx)), launch_us=L1 * 1e6)
    for pi, (y, lab, col) in enumerate(SIG[:3]):
        ax = fig.add_subplot(gs[4, pi * w3:(pi + 1) * w3 if pi < 2 else nc])
        if len(later):
            seg = np.stack([y[j - npre:j + npost] for j in later]); ax.fill_between(x, seg.min(0), seg.max(0), color='gray', alpha=0.3, label=f'launches 6.. ({len(later)} of them): range'); ax.plot(x, seg.mean(0), color='k', lw=1.4, label='launches 6..: mean')
            res['fold'][lab.split(' [')[0] + '_later_mean_min_max'] = [float(seg.mean(0).min()), float(seg.mean(0).max())]
            sm = seg.mean(0); k1, k0 = int(np.argmax(sm)), int(np.argmin(sm)); ax.plot(x[k1], sm[k1], 'v', color='k', ms=7, mfc='none', mew=1.3, zorder=5); ax.plot(x[k0], sm[k0], '^', color='k', ms=7, mfc='none', mew=1.3, zorder=5)
            ax.text(1.0, 1.01, f"mean of the later launches: min {sm[k0]:.3g} at {x[k0]:.0f} {xu}, max {sm[k1]:.4g} at {x[k1]:.0f} {xu}", transform=ax.transAxes, ha='right', va='bottom', fontsize=8.5)
        for n, j in enumerate(first): ax.plot(x, y[j - npre:j + npost], lw=0.9, color=plt.cm.plasma(n / 6), label=f'launch {n}')
        ax.axvline(0, color='purple', lw=0.8); ax.axvline(L1 * (1e6 if L1 < 5e-3 else 1e3), color='purple', lw=0.8, ls='--'); ax.grid(alpha=0.3); ax.margins(x=0)
        ax.set_title(f"{lab}: launches laid over each other from their own start (solid line), next launch at the dashed line ({L1 * 1e6:.1f} us)", fontsize=10, pad=16)
        ax.set_xlabel(f"time from the start of the launch [{xu}]"); ax.legend(fontsize=7, ncol=4, loc='lower right' if pi else 'upper right')
ax = fig.add_subplot(gs[6, :half]); ax.set_title('NVML over the whole run (nvidia-smi, 100 ms)', fontsize=11)
if nv is not None:
    x0 = nv[0, 0]; ax.step(nv[:, 0] - x0, nv[:, 2], where='post', color='tab:purple', label='NVML power [W]'); ax.set_ylabel('NVML power [W]'); ax.set_xlabel('time from the first NVML sample [s]'); ax.grid(alpha=0.3)
    ax.axvspan(wall[0] - x0, wall[-1] - x0, color='tab:red', alpha=0.25, label='scope record'); a2 = ax.twinx(); a2.plot(nv[:, 0] - x0, nv[:, 1], color='gray', lw=0.8, label='clock [MHz]'); a2.set_ylabel('clock [MHz]')
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, loc='lower center', fontsize=8, ncol=3)
else: ax.text(0.5, 0.5, 'no nvml.csv', ha='center', transform=ax.transAxes)
ax = fig.add_subplot(gs[6, half:]); ax.set_title('scope power (V x I) against NVML power, wall-clock axis (alignment about 0.1 s)', fontsize=11)
x0 = nv[0, 0] if nv is not None else wall[0]; step = max(1, N // 20000)
ax.plot(wall[::step] - x0, p[::step], lw=0.3, color='tab:red', alpha=0.45, label='scope V x I')
ax.plot(wall[::step] - x0, mavg(p, round(25e-3 / dt))[::step], lw=1.5, color='darkred', label='scope, 25 ms moving average')
ax.axhline(p.mean(), color='k', lw=0.8, ls=':', label=f'scope mean of the record {p.mean():.0f} W')
if nv is not None:
    m = (nv[:, 0] > wall[0] - 1.5) & (nv[:, 0] < wall[-1] + 3.0); ax.step(nv[m, 0] - x0, nv[m, 2], where='post', color='tab:purple', lw=1.5, marker='o', ms=4, label='NVML power')
    near = nv[(nv[:, 0] > wall[0] - 0.3) & (nv[:, 0] < wall[-1] + 0.3), 2]; res['nvml_power_near_record_W'] = float(near.mean()) if len(near) else None
if i0 is not None:
    e0 = N if burst is None else min(N, i0 + int(burst['end_s'] / dt)); res['scope_power_loaded_mean_W'] = float(p[i0 + int(1e-3 / dt):e0].mean()); res['scope_loaded_ms_in_record'] = (e0 - i0) * dt * 1e3
if burst is not None and nv is not None:
    b0w = wall[i0]; m = (nv[:, 0] >= b0w + NVML_SETTLE_S) & (nv[:, 0] <= b0w + burst['end_s']); res['nvml_power_in_burst_W'] = float(np.median(nv[m, 2])) if m.any() else None; res['nvml_samples_in_burst'] = int(m.sum())
    res['nvml_clock_in_burst_MHz'] = float(np.median(nv[m, 1])) if m.any() else None
    ax.axvspan(b0w - x0, b0w + burst['end_s'] - x0, color='gold', alpha=0.15, label=f"burst {burst['index']} of the launch log ({burst['end_s'] * 1e3:.0f} ms)")
    if m.any(): ax.axhline(res['nvml_power_in_burst_W'], color='tab:purple', lw=0.8, ls='--', label=f"NVML median, burst running > {NVML_SETTLE_S} s: {res['nvml_power_in_burst_W']:.0f} W")
    ax.axhline(res['scope_power_loaded_mean_W'], color='darkred', lw=0.8, ls='--', label=f"scope mean while loaded: {res['scope_power_loaded_mean_W']:.0f} W")
res['scope_power_mean_W'] = float(p.mean()); res['scope_power_max_W'] = float(p.max()); res['scope_power_min_W'] = float(p.min())
ax.set_xlim(wall[0] - x0 - 1.0, max(wall[-1], wall[i0] + burst['end_s'] if burst else 0) - x0 + 1.0); ax.set_xlabel('time from the first NVML sample [s]'); ax.set_ylabel('power [W]'); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc='upper right')
ax = fig.add_subplot(gs[7, :]); ax.axis('off')
if i0 is not None:
    L = [f"start of the load (t = 0): idle {V0:.3f} V (ripple {res['idle_V_pp'] * 1e3:.0f} mV p-p), {I0:.2f} A, {P0:.0f} W   ->   load {top:.1f} A (90th percentile of the first 1 ms), step {d:.1f} A",
         f"current rise 10-90 %: {rise * 1e6:.1f} us, mean slope {res['mean_didt_10_90_A_per_us']:.3f} A/us" + (f"      scope mean {p.mean():.0f} W, NVML near the record {res['nvml_power_near_record_W']:.0f} W" if res.get('nvml_power_near_record_W') else ''), '',
         f"{'window':>10s} {'V min':>8s} {'drop mV':>8s} {'at us':>9s} {'V max':>8s} {'over mV':>8s} {'I max A':>8s} {'P max W':>8s} {'dI/dt max A/us':>15s} {'at us':>9s} {'dI/dt min':>10s}"]
    for name, r in res['windows'].items():
        L.append(f"{name:>10s} {r['V_min']:8.3f} {r['V_drop_mV']:8.0f} {r['t_Vmin_us']:9.1f} {r['V_max']:8.3f} {r['V_over_mV']:8.0f} {r['I_max']:8.1f} {r['P_max']:8.0f} {r['didt_max_A_per_us']:15.3f} {r['t_didt_max_us']:9.1f} {r['didt_min_A_per_us']:10.3f}")
else: L = ['no idle -> load edge of the current in this record (continuous load, or the record is too short): only the whole record is drawn']
if burst is not None:
    if a.waves: a.info.append(f"{a.waves} waves per launch: green dotted lines = estimated wave boundaries in the first launch (launch time / {a.waves}); purple dashed line = end of the burst")
    a.info.append(f"burst {burst['index']} of the launch log: {burst['launches']} launches back to back in {burst['end_s'] * 1e3:.1f} ms = {burst['mean_launch_us']:.1f} us per launch; purple lines = launch starts (host time of each synchronisation, launches inside one group spaced evenly)")
    a.info.append(f"power while loaded: scope mean {res['scope_power_loaded_mean_W']:.0f} W over the {res['scope_loaded_ms_in_record']:.0f} ms of the burst in the record" + (f";  NVML median {res['nvml_power_in_burst_W']:.0f} W, clock {res['nvml_clock_in_burst_MHz']:.0f} MHz ({res['nvml_samples_in_burst']} samples, burst running for more than {NVML_SETTLE_S} s)" if res.get('nvml_power_in_burst_W') else f';  NVML: the burst is too short for a level reading (needs more than {NVML_SETTLE_S} s)'))
L = a.info + ([f"purple dotted line: end of one kernel launch, {a.kernel_us:.1f} us after the start"] if a.kernel_us and marks is None else []) + ([''] if a.info or a.kernel_us else []) + L
ax.text(0.01, 0.98, '\n'.join(L), family='monospace', fontsize=11, va='top', transform=ax.transAxes)
fig.suptitle((a.title + '   ' if a.title else '') + f"{os.path.basename(os.path.dirname(os.path.abspath(a.prefix)))}   sample interval {dt * 1e9:.0f} ns, {N} points, {meta.get('acq_type', '')}" + ('\n' + sub if sub else ''), fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.975)); out = a.out or a.prefix + '_analysis.png'; fig.savefig(out, dpi=80)
res['t0_s'] = float(t[i0]) if i0 is not None else None; res['marks_s'] = [float(x) for x in marks[:4000]] if marks is not None else None
json.dump(res, open(os.path.splitext(out)[0] + '.json', 'w'), indent=1, default=float)
if a.power_png:
    # the power alone: one graph per zoom, launches / waves / extremes marked as in the main figure
    nc = len(cols); f2, axs = plt.subplots(2, (nc + 1) // 2, figsize=(7.5 * ((nc + 1) // 2), 9), squeeze=False); axs = axs.ravel()
    for ci, (w, name) in enumerate(cols):
        ax = axs[ci]
        if w is None: s = slice(0, N); u, ul = 1e3, 'ms'
        else: s = slice(max(0, i0 - int(0.2 * w / dt)), min(N, i0 + int(round(w / dt)) + 1)); u, ul = (1e6, 'us') if w <= 1e-3 else (1e3, 'ms')
        xs, ys = (t[s] - tz) * u, p[s]; ax.plot(xs, ys, lw=0.6 if w and w <= 1e-3 else 0.35, color='tab:red'); ax.grid(alpha=0.3); ax.margins(x=0)
        k = int(np.argmax(ys)); ax.plot(xs[k], ys[k], 'v', color='k', ms=8, mfc='none', mew=1.4, zorder=5)
        ax.set_title(f"{name}{' after the start' if w else ''}:  max {ys[k]:.0f} W at {xs[k]:.1f} {ul},  mean {ys.mean():.0f} W,  min {ys.min():.0f} W", fontsize=10)
        if i0 is not None: ax.axvline(0, color='k', lw=0.6, ls='--')
        if marks is not None:
            mk = marks[(marks >= t[s][0] - tz) & (marks <= t[s][-1] - tz)]
            if 0 < len(mk) <= 150:
                for x in mk: ax.axvline(x * u, color='purple', lw=0.5, alpha=0.55)
            en = burst['end_s']
            if t[s][0] - tz <= en <= t[s][-1] - tz: ax.axvline(en * u, color='purple', lw=1.0, ls='--')
            if a.waves and 1 < a.waves <= 80 and len(marks) and w and burst['mean_launch_us'] * 1e-6 <= 1.2 * w:
                for kk in range(1, a.waves): ax.axvline((marks[0] + kk * burst['mean_launch_us'] * 1e-6 / a.waves) * u, color='green', lw=0.5, ls=':', alpha=0.8)
        ax.set_xlabel(f"time from the start of the load [{ul}]" if i0 is not None else f"time [{ul}]"); ax.set_ylabel('power V x I [W]')
    for ax in axs[nc:]: ax.axis('off')
    f2.suptitle((a.title + '   ' if a.title else '') + 'power = CH1 voltage x CH2 current' + ('\n' + sub if sub else ''), fontsize=12); f2.tight_layout(rect=(0, 0, 1, 0.95)); f2.savefig(a.prefix + '_power.png', dpi=80)
    print('power figure:', a.prefix + '_power.png')
print('\n'.join(L)); print('figure:', out)
