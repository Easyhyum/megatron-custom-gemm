import numpy as np, re, json
def load(fn):
    h = np.fromfile(fn, dtype=np.int32, count=4); a = np.fromfile(fn, dtype=np.uint64, offset=16).reshape(h[0], h[1], h[2]).astype(np.int64); return a
def iv(a, p, q, shift=0):
    x = a[:, :, p]; y = a[:, :, q]
    if shift: x = x[:, 1:]; y = y[:, :-1]       # q of slot n-1 (next iteration in time) minus p of slot n
    m = (x > 0) & (y > 0); d = (y - x)[m]; return d
times = {}; cur = None
for l in open('trd/run.log'):
    m = re.match(r'B=(\d+) S=(\d+) splits=(\d+) grid=\[1,(\d+),(\d+)\] CTAs=(\d+) key-blocks/CTA=(\d+) \| splitkv ([\d.]+) us combine ([\d.]+)', l)
    if m: cur = (int(m[1]), int(m[2])); times[cur] = dict(splits=int(m[3]), ctas=int(m[6]), kb=int(m[7]), base=float(m[8]), comb=float(m[9]))
    m = re.match(r'\s+(\w+): splitkv ([\d.]+)', l)
    if m: times[cur][m[1]] = float(m[2])
def med(d): return float(np.median(d)) if len(d) else float('nan')
rows = []
print(' B     S  spl CTAs kb/CTA  kernel us  TB/s | MHz  | period | waitK issV   QK  waitV issK  smax   PV  | landV landK | TC%  wait%')
for S in (512, 2048, 8192, 32768):
    for B in (1, 4, 16, 64):
        t = times[(B, S)]; A = {v: load(f'trd/{v}_{B}_{S}.bin') for v in ('t0', 't1', 't2', 't3', 'e0', 'e1')}
        a3 = A['t3']; ts = a3[a3 > 0]; mhz = (ts.max() - ts.min()) / t['t3'] if len(ts) else float('nan')
        r = dict(B=B, S=S, **{k: t[k] for k in ('splits', 'ctas', 'kb', 'base', 'comb')}, mhz=mhz, tbs=B * S * 16 * 128 * 4 / t['base'] / 1e6)
        r['waitK'] = med(iv(A['t0'], 0, 1)); r['issV'] = med(iv(A['t0'], 1, 2)); r['QK'] = med(iv(A['t0'], 2, 4))
        r['waitV'] = med(iv(A['t1'], 4, 6)); r['issK'] = med(iv(A['t1'], 6, 7)); r['smax'] = med(iv(A['t2'], 7, 13)); r['PV'] = med(iv(A['t2'], 13, 14))
        r['c04'] = med(iv(A['t3'], 0, 4)); r['c414'] = med(iv(A['t3'], 4, 14)); per = iv(A['t3'], 0, 0, shift=1); r['period'] = med(per) if len(per) else r['c04'] + r['c414']
        r['landV'] = med(iv(A['e0'], 2, 3)); r['landK'] = med(iv(A['e1'], 7, 8)); r['landV90'] = float(np.percentile(iv(A['e0'], 2, 3), 90)); lk = iv(A['e1'], 7, 8); r['landK90'] = float(np.percentile(lk, 90)) if len(lk) else float('nan')
        r['wK10'], r['wK90'] = [float(np.percentile(iv(A['t0'], 0, 1), q)) for q in (10, 90)]; wv = iv(A['t1'], 4, 6); r['wV10'], r['wV90'] = [float(np.percentile(wv, q)) for q in (10, 90)]
        r['tc'] = 100 * 4122 / r['period']; r['waitpct'] = 100 * (r['waitK'] + r['waitV']) / r['period']; rows.append(r)
        print(f"{B:2d} {S:6d} {r['splits']:3d} {r['ctas']:5d} {r['kb']:4d} {r['base']:10.1f} {r['tbs']:5.2f} | {mhz:5.0f}| {r['period']:6.0f} | {r['waitK']:5.0f} {r['issV']:4.0f} {r['QK']:5.0f} {r['waitV']:5.0f} {r['issK']:4.0f} {r['smax']:5.0f} {r['PV']:5.0f} | {r['landV']:5.0f} {r['landK']:5.0f} | {r['tc']:4.0f} {r['waitpct']:5.0f}")
json.dump(rows, open('trd/dec_steps.json', 'w'), indent=1)
