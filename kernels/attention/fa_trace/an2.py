import numpy as np
from an import stats
F = ["0,2", "2,4", "4,7", "7,13", "13,14", "7,10", "10,12", "12,13", "4,6", "6,7"]; B = ["0,2", "2,3", "3,6", "6,7", "7,12", "12,13", "13,15", "15,17", "17,20", "20,21"]
for kind, L in (('fwd', F), ('bwd', B)):
    print(kind)
    for i, m in enumerate(L):
        a, b = [int(v) for v in m.split(',')]; r = stats(f'tr/p{i}.{kind}.bin', kind, [a, b], verbose=False); d = r[(a, b)]
        print(f'  {a:2d}->{b:2d}: median {np.median(d):6.0f} mean {d.mean():7.1f} p10 {np.percentile(d,10):6.0f} p90 {np.percentile(d,90):6.0f} | period median {np.median(r["period"]):6.0f} mean {r["period"].mean():7.1f}')
E = [('fwd', 0, 2, 3), ('fwd', 1, 7, 8), ('bwd', 0, 10, 11), ('bwd', 1, 15, 16)]
for kind, i, a, b in E:
    r = stats(f'tr/e{i}.{kind}.bin', kind, [a, b], verbose=False); d = r[(a, b)]
    print(f'eager {kind} {a}->{b}: median {np.median(d):6.0f} mean {d.mean():7.1f} p10 {np.percentile(d,10):6.0f} p50 {np.percentile(d,50):6.0f} p90 {np.percentile(d,90):6.0f} p99 {np.percentile(d,99):6.0f}')
