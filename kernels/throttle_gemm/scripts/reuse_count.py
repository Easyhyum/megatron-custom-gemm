#!/usr/bin/env python3
"""How often is each A / B tile read, and when? From a phase-trace run (ph_<stagger>.bin, one record per CTA:
kernel start and main-loop end in %globaltimer ns (N0 phase code 4, e.g. --stagger 4082003), the two middle values unused; record index = bx + by * grid_x).

usage: reuse_count.py M,N,K ph.bin [TM TN TK]
CTA (bx, by) computes C tile (bx, by): it reads A rows [bx*TM, +TM) x all K and B columns [by*TN, +TN) x all K.
A tile = one TM-row strip of A (TM x K), read by every CTA of row bx.  B tile = one TN-column strip (TN x K),
read by every CTA of column by.
"""
import sys, numpy as np
M, N, K = map(int, sys.argv[1].split(',')); TM, TN, TK = (list(map(int, sys.argv[3:6])) + [128, 256, 32])[:3] if len(sys.argv) > 3 else (128, 256, 32)
gx, gy = -(-M // TM), -(-N // TN); kb = K // TK
d = np.fromfile(sys.argv[2], dtype=np.uint64).reshape(-1, 4).astype(np.int64)[:gx * gy]
t0 = d[:, 0].min(); st = (d[:, 0] - t0).reshape(gy, gx); en = (d[:, 3] - t0).reshape(gy, gx)   # [by, bx]
dur = np.median(en - st); per = dur / (kb + 1.0)   # start / end are globaltimer ns (stagger 4xxxxxx); k-block = CTA time / (k-blocks + prologue and epilogue)
MB = 1 / 2**20
print(f"M,N,K = {M},{N},{K}: grid {gx} x {gy} = {gx*gy} CTAs, {kb} k-blocks per CTA, k-block {per:.0f} ns, CTA main loop {dur/per:.1f} k-blocks, kernel {en.max()/per:.0f} k-blocks")
# launch order: which CTAs start together
order = np.argsort(st.ravel(), kind='stable'); wave = np.zeros(gx * gy, int); w = 0; ws = st.ravel()[order[0]]
for i in order:
    if st.ravel()[i] - ws > 0.5 * dur: w += 1; ws = st.ravel()[i]
    wave[i] = w
wave = wave.reshape(gy, gx)
first = wave == 0
print(f"  first wave: {first.sum()} CTAs start within {(st[first].max())/per:.2f} k-blocks; they cover B columns by = {np.unique(np.nonzero(first)[0]).min()}..{np.unique(np.nonzero(first)[0]).max()} "
      f"and {len(np.unique(np.nonzero(first)[1]))} of {gx} A rows; start-time waves in the kernel: {wave.max()+1}")
def stats(name, starts, ends, tile_bytes, n_tiles):
    # starts[tile, reader]
    s = np.sort(starts, axis=1); reads = s.shape[1]
    gaps = np.diff(s, axis=1) / per                      # k-blocks between consecutive readers of one tile
    # readers running at the same time as an earlier reader of the same tile (start before the earlier one ended)
    o = np.argsort(starts, axis=1); e = np.take_along_axis(ends, o, axis=1)
    overlap = (s[:, 1:] < np.maximum.accumulate(e, axis=1)[:, :-1])
    lock = (gaps < 1.0)                                 # next reader is less than one k-block behind
    life = (ends.max(axis=1) - starts.min(axis=1)) / per
    print(f"  {name}: {n_tiles} tiles x {tile_bytes*MB:.3f} MB = {n_tiles*tile_bytes*MB:.1f} MB; each tile read {reads} times (reused {reads-1} times); "
          f"bytes loaded {n_tiles*tile_bytes*reads*MB:.0f} MB = {reads} x unique")
    if reads > 1:
        g = gaps.ravel()
        print(f"     gap between consecutive reads of one tile, k-blocks: median {np.median(g):.2f}, p90 {np.percentile(g,90):.2f}, max {g.max():.1f}"
              f" | re-reads less than 1 k-block behind the previous reader: {100*lock.mean():.1f} %"
              f" | re-reads while an earlier reader is still running: {100*overlap.mean():.1f} %")
        per_tile_groups = 1 + (gaps > 0.5 * dur / per).sum(axis=1)
        print(f"     readers of one tile come in {np.median(per_tile_groups):.0f} separate time groups (median; min {per_tile_groups.min()}, max {per_tile_groups.max()}); "
              f"tile is in use for {np.median(life):.0f} k-blocks (median) of the kernel's {en.max()/per:.0f}")
    return gaps
ga = stats("A (input,  row strip TM x K)", st.T, en.T, TM * K * 2, gx)       # A tile bx: readers = all by
gb = stats("B (weight, col strip TN x K)", st, en, TN * K * 2, gy)           # B tile by: readers = all bx
# bytes of other data loaded between two consecutive reads of one A tile's k-block chunk
if gy > 1:
    g = np.median(ga); rate = (st.size * kb * (TM + TN) * TK * 2) / (en.max() / per)    # bytes loaded per k-block, whole GPU
    print(f"  between two reads of the same A chunk (median gap {g:.1f} k-blocks) the GPU loads about {g*rate*MB:.0f} MB of A+B and stores {g*(st.size*TM*TN*2)/(en.max()/per)*MB:.0f} MB of C")
