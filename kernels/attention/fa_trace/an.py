import numpy as np, sys
def load(fn):
    h = np.fromfile(fn, dtype=np.int32, count=4); ncta, nit, nph, gx = h
    return np.fromfile(fn, dtype=np.uint64, offset=16).reshape(ncta, nit, nph).astype(np.int64), gx
def stats(fn, kind, marks, verbose=True):
    a, gx = load(fn); ncta, nit, nph = a.shape; x = np.arange(ncta) % gx   # x = m_block (fwd, 128 rows) or n_block (bwd, 64 keys)
    res = {}
    # time order = descending slot index. fwd: CTA x runs n_block 2x+1 .. 0 ; bwd: CTA x runs m_block nit-1 .. x
    if kind == 'fwd': sel = [(c, np.arange(2 * x[c] - 3, 3, -1)) for c in range(ncta) if x[c] >= gx // 2]
    else:             sel = [(c, np.arange(nit - 4, x[c] + 4, -1)) for c in range(ncta) if x[c] <= gx // 2]
    def col(ph, shift=0):
        return np.concatenate([a[c, its - shift, ph] for c, its in sel if len(its) > 4])
    for i in range(len(marks) - 1):
        d = col(marks[i + 1]) - col(marks[i]); res[(marks[i], marks[i + 1])] = d
    d = col(marks[0], 1) - col(marks[-1]); res[(marks[-1], 'next ' + str(marks[0]))] = d   # wrap to the next iteration (slot - 1)
    per = col(marks[0], 1) - col(marks[0]); res['period'] = per
    if verbose:
        print(f'{fn}: n={len(per)}  period median {np.median(per):.0f}')
        for k, v in res.items():
            if k != 'period': print(f'   {str(k):22s} median {np.median(v):7.0f}  p10 {np.percentile(v,10):7.0f}  p90 {np.percentile(v,90):7.0f}')
    return res
if __name__ == '__main__':
    F = ["0,1,2,4", "4,6,7,9", "9,10,11,12", "12,13,14", "0,4,14"]; B = ["0,1,2,3", "3,5,6,7", "7,9,10,12", "12,13,15,17", "17,19,20,21"]
    for i in range(5):
        stats(f'tr/m{i}.fwd.bin', 'fwd', [int(v) for v in F[i].split(',')])
    for i in range(5):
        stats(f'tr/m{i}.bwd.bin', 'bwd', [int(v) for v in B[i].split(',')])
