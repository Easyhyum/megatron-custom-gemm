#!/usr/bin/env python3
"""Compare the test configurations against the baseline.
usage: summarize.py [test dir]            newest log directory of every configuration
       summarize.py cfg=logdir ...        explicit log directories (e.g. base=base/logs/20261209_101500)
Prints one row per operation and configuration; rel = value / baseline value of the same operation.
single: TFLOPS of the isolated launches (max / mean / median / min), clock before the launch, power, temperature
burst:  TFLOPS averaged over the whole burst and over its last quarter (saturated), clock, power, temperature"""
import glob, os, re, sys
OPS = ['oproj', 'down', 'upgate', 'lmhead']
CFGS = ['base', 'g2s3_s2r', 'base_sm', 'g2s3_s2r_sm']
here = os.path.dirname(os.path.abspath(__file__))
dirs = {}
args = sys.argv[1:]
if args and '=' in args[0]:
    for a in args: c, d = a.split('=', 1); dirs[c] = d
else:
    root = args[0] if args else here
    for c in sorted(os.listdir(root)):
        runs = sorted(glob.glob(os.path.join(root, c, 'logs', '*')))
        # newest directory that holds logs; a later partial run only replaces the operations it has
        if runs: dirs[c] = runs
cfgs = [c for c in CFGS if c in dirs] + [c for c in dirs if c not in CFGS]
def find(cfg, name):
    d = dirs[cfg]
    for r in reversed(d if isinstance(d, list) else [d]):
        f = os.path.join(r, name)
        if os.path.exists(f): return f
    return None
def single(f):
    t = open(f).read(); m = re.search(r'SINGLE_SUMMARY runs=(\d+) idle_ms=\d+ max=([\d.]+) mean=([\d.]+) median=([\d.]+) min=([\d.]+) TFLOPS\s+clock_before=(\d+).*?power=([\d.]+) W\s+temp=([\d.]+)', t)
    if not m: return None
    k = ['runs', 'max', 'mean', 'median', 'min', 'clk', 'P', 'T']; r = dict(zip(k, map(float, m.groups())))
    r['check'] = (re.search(r'check: ([A-Z]+)', t) or [None, '?'])[1]; return r
def burst(f):
    t = open(f).read(); rows = [l.split(',') for l in t.splitlines() if re.match(r'SUST,\d', l)]
    if not rows: return None
    sec = [float(r[1]) for r in rows]; lim = 0.75 * max(sec)
    sat = [r for r in rows if float(r[1]) > lim]; av = lambda rs, i: sum(float(r[i]) for r in rs) / len(rs)
    return dict(secs=max(sec), avg=av(rows, 2), sat=av(sat, 2), clk=av(rows, 3), clk_sat=av(sat, 3), P=av(sat, 6), T=av(sat, 8),
                first=float(rows[0][2]), thr=sorted({r[9] for r in rows}), check=(re.search(r'check: ([A-Z]+)', t) or [None, '?'])[1])
out = []
for kind, parse in (('single', single), ('burst', burst)):
    lines = []
    for op in OPS:
        base = None
        for c in cfgs:
            f = find(c, f'{op}_{kind}.log'); r = parse(f) if f else None
            if r is None: continue
            if c == 'base': base = r
            rel = lambda k: f"{r[k] / base[k]:.3f}" if base else '  -  '
            if kind == 'single':
                lines.append(f"{op:6s} {c:12s} {r['check']:4s} max={r['max']:.1f} mean={r['mean']:.1f} median={r['median']:.1f} min={r['min']:.1f}  "
                             f"rel(median)={rel('median')} rel(mean)={rel('mean')}  clk={r['clk']:.0f} P={r['P']:.0f} T={r['T']:.0f}  runs={r['runs']:.0f}")
            else:
                lines.append(f"{op:6s} {c:12s} {r['check']:4s} avg={r['avg']:.1f} sat={r['sat']:.1f}  rel(avg)={rel('avg')} rel(sat)={rel('sat')}  "
                             f"clk avg={r['clk']:.0f} sat={r['clk_sat']:.0f}  P_sat={r['P']:.1f} T_sat={r['T']:.0f}  1st s: {r['first']:.1f}  thr={','.join(r['thr'])}  ({r['secs']:.0f} s)")
    if lines:
        out.append({'single': 'SINGLE (isolated launches): TFLOPS max/mean/median/min, clock before launch (MHz), power (W), temp (C)',
                    'burst': 'BURST (continuous): TFLOPS over the whole burst / its last quarter (saturated), clock (MHz), power (W), temp (C)'}[kind])
        out += lines
print("\n".join(out) if out else "no logs found")
