#!/usr/bin/env python3
"""Alignment of the SMs in every wave, from a ph_<stagger>.bin of n1_bench (phase codes 4, 6, 7, 8).
Record per CTA: start (ns, %globaltimer), clock64 at the end of k-blocks 16 and 48, end (ns).

usage: wave_align.py ph.bin --sms N [--mhz F | --kblock-ns P] [--grid-us G [--block N]]
--sms is the SM count of the GPU that produced the file (the SMs= value in the bench log; 188 on RTX PRO 6000 Blackwell, 170 on RTX 5090).

R = | mean over the CTAs of a wave of exp(2 pi i * start / k-block period) |
    1 = every SM is at the same point of its k-block at the same time, about 0.886 / sqrt(n) for n random SMs (0.065 for 188).
The k-block period in ns comes from --kblock-ns, or from the measured cycles per k-block and --mhz (the SM clock).
Without either only the start spread is printed. At the default clock the clock moves during the kernel,
so R of the later waves is most trustworthy with the clock locked.
Waves: CTAs sorted by start time, --sms per wave; with --grid-us (the sync_all kernel) by grid instant instead,
and a CTA that missed its instant shows up as a wave with fewer than --sms CTAs ("late")."""
import argparse, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('file'); ap.add_argument('--mhz', type=float); ap.add_argument('--kblock-ns', type=float)
ap.add_argument('--grid-us', type=float, default=0); ap.add_argument('--sms', type=int, required=True)
ap.add_argument('--block', type=int, default=0, help='with --grid-us: also print the mean R of the even and odd blocks of N waves'); a = ap.parse_args()
d = np.fromfile(a.file, dtype=np.uint64).reshape(-1, 4).astype(np.int64)
d = d[d[:, 3] > 0]; d = d[np.argsort(d[:, 0], kind='stable')]
start, end = d[:, 0] - d[:, 0].min(), d[:, 3] - d[:, 0].min()
cyc = float(np.median(d[:, 2] - d[:, 1])) / 32.0
P = a.kblock_ns or (cyc * 1000.0 / a.mhz if a.mhz else None)
print(f"{a.file}: {len(d)} CTAs, kernel {end.max() / 1000:.1f} us, CTA time median {np.median(end - start) / 1000:.2f} us "
      f"(max {(end - start).max() / 1000:.2f}), {cyc:.1f} cycles per k-block" + (f", k-block {P:.1f} ns" if P else ", no clock given: R not computed"))
if a.grid_us:
    wave = np.round(start / (a.grid_us * 1000.0)).astype(int)
else:
    wave = np.arange(len(d)) // a.sms
ids = np.unique(wave); full = len(d) // a.sms; late = 0
print(" wave    n   first start (us)  spread (ns)      R")
for j, w in enumerate(ids):
    s = start[wave == w]; n = len(s)
    r = f"{abs(np.exp(2j * np.pi * s / P).mean()):6.3f}" if P else "     -"
    if a.grid_us and j < full and n < a.sms: late += a.sms - n
    if j < 6 or j % 5 == 0 or j == len(ids) - 1 or (a.grid_us and n < a.sms):
        print(f"{j:5d} {n:4d} {s.min() / 1000:17.2f} {s.max() - s.min():12d} {r}")
if a.grid_us:
    need = -(-len(d) // a.sms); used = int(ids.max()) + 1   # grid instants needed / spanned
    if used > need: late = max(late, 1)
    print(f"late: {late} CTAs missed their grid instant, {used} grid instants used for {need} waves" + (" (raise GRID_US)" if late else " (grid period is long enough)"))
if P:
    R = [abs(np.exp(2j * np.pi * start[wave == w] / P).mean()) for w in ids if (wave == w).sum() >= a.sms // 2]
    print(f"R: wave 0 {R[0]:.3f}, later waves mean {np.mean(R[1:]) if len(R) > 1 else float('nan'):.3f} "
          f"(min {min(R[1:], default=float('nan')):.3f}, max {max(R[1:], default=float('nan')):.3f}); random about {0.886 / np.sqrt(a.sms):.3f}")
    if a.grid_us and a.block:
        Ra = np.array([abs(np.exp(2j * np.pi * start[wave == w] / P).mean()) for w in ids]); b = (np.arange(len(ids)) // a.block) & 1
        print(f"R by block of {a.block} waves: even blocks {Ra[b == 0].mean():.3f}, odd blocks {Ra[b == 1].mean():.3f}"
              f"   cycles per k-block: even {np.mean(((d[:, 2] - d[:, 1]) / 32.0)[np.isin(wave, ids[b == 0])]):.1f}, odd {np.mean(((d[:, 2] - d[:, 1]) / 32.0)[np.isin(wave, ids[b == 1])]):.1f}")
