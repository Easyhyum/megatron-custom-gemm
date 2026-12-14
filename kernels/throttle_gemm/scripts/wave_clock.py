#!/usr/bin/env python3
"""SM clock during the kernel, from a --freq-trace file of n1_bench (one SM measures clock64 against %globaltimer).
usage: wave_clock.py ft.bin [--grid-us G --block N]

Always: mean clock (MHz) in windows after the kernel start (start transient).
With --grid-us (kernels on the wave grid, --stagger 6000000 / 9000000): mean clock in the compute part of every wave,
and per block of N waves. For the A/B kernel (9000000) even blocks are aligned and odd blocks scattered; block 0
holds the start transient and is left out of the comparison. Runs whose idle clock is in the other of the two idle
states (more than 40 MHz from the median) and runs whose first grid instant is ambiguous are dropped."""
import argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('file'); ap.add_argument('--grid-us', type=float, default=0)
ap.add_argument('--block', type=int, default=4); a = ap.parse_args()
d = np.fromfile(a.file, dtype=np.uint64); n = int(d[2]); rec = d.reshape(-1, 2 * n + 4)
WIN = [(-80, -10), (0, 10), (10, 20), (20, 40), (40, 80), (80, 160), (160, 400), (400, 1200)]
G = int(a.grid_us * 1000)
def mhz(g, c, lo, hi):
    m = (g >= lo) & (g <= hi)
    return (c[m][-1] - c[m][0]) / (g[m][-1] - g[m][0]) * 1000.0 if m.sum() > 3 else np.nan
S, Wv = [], []
for r in rec:
    t0 = int(r[0]); x = r[4:].reshape(n, 2).astype(np.int64); g = x[:, 0] - t0; c = x[:, 1]
    S.append([mhz(g, c, lo * 1000, hi * 1000) for lo, hi in WIN])
    if G:
        first = (t0 // G + 1) * G - t0 if t0 % G < G - 8000 else None   # ns from t0 to the first release
        nw = int((int(r[1]) - (first or 0)) // G)   # whole waves inside the kernel time
        Wv.append([mhz(g, c, first + w * G + 5000, first + w * G + G - 21000) for w in range(nw)] if first is not None else [])
S = np.array(S); ok = np.abs(S[:, 0] - np.nanmedian(S[:, 0])) < 40
se = lambda v: np.nanstd(v, axis=0) / np.sqrt(len(v))
print(f"{a.file}: {ok.sum()} of {len(rec)} launches used, idle {np.nanmean(S[ok, 0]):.0f} MHz")
print("  after start (us): " + "  ".join(f"{lo}-{hi}: {m:.0f}" for (lo, hi), m in zip(WIN[1:], np.nanmean(S[ok, 1:], axis=0)))
      + f"   (se up to {np.nanmax(se(S[ok, 1:])):.1f})")
if G:
    L = min(len(w) for w, o in zip(Wv, ok) if o and w); Wm = np.array([w[:L] for w, o in zip(Wv, ok) if o and w])
    L = (L // a.block) * a.block; Wm = Wm[:, :L]; B = Wm.reshape(len(Wm), -1, a.block).mean(axis=2)
    print(f"  {len(Wm)} launches on the grid; clock per wave: " + " ".join(f"{v:.0f}" for v in np.nanmean(Wm, axis=0)))
    print(f"  clock per block of {a.block} waves: " + "  ".join(f"[{i}] {v:.1f}" for i, v in enumerate(np.nanmean(B, axis=0))))
    if B.shape[1] >= 5:
        # each inner block against the mean of its two neighbours (removes the slow drift of the clock through the
        # kernel); block 1 is left out because its neighbour block 0 holds the start transient
        dd = np.mean([(B[:, i] - (B[:, i - 1] + B[:, i + 1]) / 2) * (1 if i & 1 else -1) for i in range(2, B.shape[1] - 1)], axis=0)
        print(f"  odd blocks (scattered in the A/B kernel) - even blocks (aligned), against neighbouring blocks: {np.nanmean(dd):+.2f} +- {se(dd):.2f} MHz")
