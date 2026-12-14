#!/usr/bin/env python3
"""Arrival-bandwidth profile from a bandwidth-trace run (--stagger 100000+mode writes bw_<stagger>.bin).

Record layout: see tg_bw_poll in include/throttled/mma_multistage_throttled.h.
Output: for 16 phase bins of the k-block, the share of one stage's bytes that is issued and that
lands in the bin, and the relative bandwidth (share / time share; 1.0 = perfectly even).
"""
import sys, numpy as np

NPOS, TOTAL, FIRST, ACC = 16, 64, 32, 6

def schedule(mode):
    """issue offsets (mma.sync positions after the stock issue point) of each (phase, part)"""
    n = mode % 100
    parts = min(n, ACC); phases = n // ACC if n > ACC else 1
    span = 8
    if 3000 <= mode < 4000: span = (mode // 100) % 10
    if 5000 <= mode < 6000: span = 8 + (mode // 100) % 10
    off = np.zeros((phases, parts), dtype=int)
    for w in range(phases):
        for p in range(parts):
            off[w, p] = (p * phases + w) * TOTAL * span // (parts * phases * 8)
    return parts, phases, off

def main(fn):
    stagger = int(fn.split('bw_')[-1].split('.')[0]); mode = stagger % 10000
    parts, phases, off = schedule(mode)
    d = np.fromfile(fn, dtype=np.uint64).reshape(-1, 8, 128)
    rec = d[:, :, :64]; period = d[:, :, 64].astype(float)
    valid = (rec >> np.uint64(31)) & np.uint64(1) == 1
    ph = np.broadcast_to((np.arange(8) % phases)[None, :, None], rec.shape)[valid]
    r = rec[valid]
    dt = (r >> np.uint64(32)).astype(float)
    s = ((r >> np.uint64(18)) & np.uint64(63)).astype(int)
    a = ((r >> np.uint64(8)) & np.uint64(3)).astype(int)
    p = ((r >> np.uint64(4)) & np.uint64(15)).astype(int)
    ok = (r & np.uint64(1)).astype(float)
    # mean time of each polled position since the last stock issue point; the period is the
    # time of position FIRST-1 plus one step
    step = TOTAL // NPOS
    order = [(FIRST + i * step) % TOTAL for i in range(NPOS)]
    T = np.array([dt[s == o].mean() for o in order])
    per = T[-1] + (T[-1] - T[-2])
    # time since the stage was opened (its part 0 issue point), in periods
    t = (dt + np.where(s >= FIRST, a, a - 1) * per) / per
    NB = 16; nb = 3 * NB
    k = np.clip(np.floor((t + 0.5) * NB).astype(int), 0, nb - 1)
    F = np.zeros((phases, parts, nb)); N = np.zeros((phases, parts, nb))
    np.add.at(F, (ph, p, k), ok); np.add.at(N, (ph, p, k), 1)
    F = np.where(N > 0, F / np.maximum(N, 1), np.nan)
    for f in F.reshape(-1, nb):
        for i in range(nb):
            if np.isnan(f[i]): f[i] = f[i - 1] if i else 0.0
        f[:] = np.maximum.accumulate(f)
    Fx = np.concatenate([F, np.ones((phases, parts, 1))], axis=2)
    arr = np.diff(Fx, axis=2)           # share landing in bin i .. i+1 (bin value = state at bin centre)
    land = np.zeros(NB); issue = np.zeros(NB)
    def t_issue(o):                      # time (periods) of an issue point, o positions after FIRST
        x = (FIRST + o); n = x // TOTAL; pos = x % TOTAL
        i = ((pos - FIRST) % TOTAL) / step
        tt = np.interp(i, np.arange(NPOS + 1), np.append(T, per)) / per
        return tt + (n if pos >= FIRST else n - 1)
    lat = []
    for w in range(phases):
        for pp in range(parts):
            ti = t_issue(off[w, pp]) if off[w, pp] > 0 else 0.0   # part 0 goes out at the issue point itself
            issue[int(np.floor(ti * NB)) % NB] += 1.0 / (phases * parts)
            for i in range(nb):
                land[(i + 1 - NB // 2) % NB] += arr[w, pp, i] / (phases * parts)
            # latency quantiles: first bin centre where the landed share reaches q
            tc = (np.arange(nb) + 0.5) / NB - 0.5
            lat.append([tc[int(np.argmax(F[w, pp] >= q))] - ti for q in (0.5, 0.9, 0.99)])
    lat_parts = np.array(lat).reshape(phases, parts, 3).mean(axis=0)
    lat = np.mean(lat, axis=0)
    print(f"mode {mode}: {len(r)} samples, period {per:.0f} ticks; issue point to first mma.sync after it: {T[0]/per:.3f}")
    polled = np.zeros(NB); np.add.at(polled, np.floor((dt / per) % 1.0 * NB).astype(int) % NB, 1)
    print("bin(1/16 k-block)  issued  landed   (share of one stage; even = 0.0625; '-' = no poll in this bin,")
    print("                                     arrivals there are counted in the next polled bin)")
    for i in range(NB):
        mark = '-' if polled[i] < 0.01 * polled.max() else ' '
        print(f"{i:3d}{mark} {issue[i]:6.3f}  {land[i]:6.3f}  {'#' * int(round(land[i] * 160))}")
    quarter = land.reshape(4, 4).sum(axis=1); qi = issue.reshape(4, 4).sum(axis=1)
    for pp in range(parts):
        print(f"part {pp}: issued at {(t_issue(off[0, pp]) if off[0, pp] > 0 else 0.0):.2f}, landed 50% +{lat_parts[pp,0]:.2f}  90% +{lat_parts[pp,1]:.2f}  99% +{lat_parts[pp,2]:.2f} k-block")
    print("quarters issued " + " ".join(f"{x:.2f}" for x in qi) + "   landed " + " ".join(f"{x:.2f}" for x in quarter))
    print(f"SUMMARY mode={mode} peak_issue={issue.max()*NB:.2f} peak_land={land.max()*NB:.2f} "
          f"max_quarter_issue={qi.max():.2f} max_quarter_land={quarter.max():.2f} "
          f"lat50={lat[0]:.2f} lat90={lat[1]:.2f} lat99={lat[2]:.2f} k-block")

if __name__ == '__main__':
    for f in sys.argv[1:]: main(f)
