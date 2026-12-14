import numpy as np
from an import stats
F = ["0,4", "0,7", "0,10", "0,12", "0,13", "0,2", "0,14", "0,6", "0,1", "0,4"]; B = ["0,2", "0,3", "0,6", "0,7", "0,12", "0,13", "0,15", "0,17", "0,20", "0,21"]
for kind, L in (('fwd', F), ('bwd', B)):
    print(kind)
    for i, m in enumerate(L):
        a, b = [int(v) for v in m.split(',')]; r = stats(f'tr/c{i}.{kind}.bin', kind, [a, b], verbose=False); d = r[(a, b)]; per = np.median(r['period'])
        print(f'  0->{b:2d}: median {np.median(d):6.0f} mean {d.mean():7.1f} | period median {per:6.0f} mean {r["period"].mean():7.1f}')
