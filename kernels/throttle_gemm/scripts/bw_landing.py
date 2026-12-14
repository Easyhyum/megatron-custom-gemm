#!/usr/bin/env python3
"""Landing-time distribution of each G2S part from bandwidth-trace runs (bw_<stagger>.bin).

usage: bw_landing.py label file [file ...]      (several files of one setting are averaged)
Prints, per part, the share of the part's bytes that has landed t k-blocks after the part was issued,
the 50 / 90 / 99 % landing times and the share still in flight at the part's deadline.
Record layout and time base as in bw_analyze.py (16 polls per k-block, so times are +-1/32 k-block).
"""
import sys, numpy as np
NPOS, TOTAL, FIRST, NB = 16, 64, 32, 16

def load(fn, parts):
    d = np.fromfile(fn, dtype=np.uint64).reshape(-1, 8, 128)
    rec = d[:, :, :64]; r = rec[(rec >> np.uint64(31)) & np.uint64(1) == 1]
    dt = (r >> np.uint64(32)).astype(float)
    s = ((r >> np.uint64(18)) & np.uint64(63)).astype(int)
    a = ((r >> np.uint64(8)) & np.uint64(3)).astype(int)
    p = ((r >> np.uint64(4)) & np.uint64(15)).astype(int)
    ok = (r & np.uint64(1)).astype(float)
    step = TOTAL // NPOS
    T = np.array([dt[s == (FIRST + i * step) % TOTAL].mean() for i in range(NPOS)])
    per = T[-1] + (T[-1] - T[-2])
    t = (dt + np.where(s >= FIRST, a, a - 1) * per) / per          # k-blocks since the stage was opened
    nb = 3 * NB
    k = np.clip(np.floor((t + 0.5) * NB).astype(int), 0, nb - 1)
    F = np.zeros((parts, nb)); N = np.zeros((parts, nb))
    np.add.at(F, (p, k), ok); np.add.at(N, (p, k), 1)
    F = np.where(N > 0, F / np.maximum(N, 1), np.nan)
    for f in F:
        for i in range(nb):
            if np.isnan(f[i]): f[i] = f[i - 1] if i else 0.0
        f[:] = np.maximum.accumulate(f)
    ti = []
    for pp in range(parts):                                           # issue time of each part, k-blocks
        o = pp * TOTAL // parts; x = FIRST + o; pos = x % TOTAL
        i = ((pos - FIRST) % TOTAL) / step
        tt = np.interp(i, np.arange(NPOS + 1), np.append(T, per)) / per
        ti.append(0.0 if o == 0 else tt + (x // TOTAL if pos >= FIRST else x // TOTAL - 1))
    return F, np.array(ti), per

def main():
    label, files = sys.argv[1], sys.argv[2:]
    parts = int(files[0].split('bw_')[-1].split('.')[0]) % 100
    commit_first = (int(files[0].split('bw_')[-1].split('.')[0]) // 10000000) % 10 >= 4
    R = [load(f, parts) for f in files]
    F = np.mean([r[0] for r in R], axis=0); ti = np.mean([r[1] for r in R], axis=0); per = np.mean([r[2] for r in R])
    tc = (np.arange(3 * NB) + 0.5) / NB - 0.5                         # stage time of each bin centre
    at = lambda pp, ts: float(np.interp(ts, tc, F[pp]))
    grid = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.25, 1.5]
    print(f"{label}  ({len(files)} runs, trace-build k-block {per:.0f} ticks)")
    print("  part issued  deadline | landed share at +t k-block after issue" + " " * 37 + "| 50%    90%    99%   | in flight at deadline")
    print("       (k-blk) (+k-blk) | " + " ".join(f"{g:5.3f}" for g in grid) + " |")
    for pp in range(parts):
        dl_stage = 1.0 if (pp == 0 and not commit_first) else 2.0     # stage time at which the wait asks for the part
        q = [(tc[int(np.argmax(F[pp] >= x))] - ti[pp]) if F[pp].max() >= x else float('nan') for x in (0.5, 0.9, 0.99)]   # nan: not reached in the 2.5 k-block window
        print(f"  {pp}    {ti[pp]:5.2f}    {dl_stage - ti[pp]:5.2f}   | " + " ".join(f"{at(pp, ti[pp] + g):5.2f}" for g in grid)
              + f" | +{q[0]:.2f}  +{q[1]:.2f}  +{q[2]:.2f} | {100 * (1 - at(pp, dl_stage)):5.2f} %")
if __name__ == '__main__':
    main()
