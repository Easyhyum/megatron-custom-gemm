#!/usr/bin/env python3
"""Thread permutations for `throttle_bench --mode gemm --g2s-perm-file`.

Separates two things that the plain --k1 permutations change together:
  W = chunks per bank slot in one cp.async instruction (bank-conflict wavefronts)
  G = size of the contiguous global-memory piece a warp reads per matrix row
      (64 B = whole 64 B K-row of the tile, 32 B = half, 16 B = one chunk)

usage: gen_perm.py THREADS_DUMP G W OUT   (THREADS_DUMP from --dump-threads)
Prints: W_max W_min rows_per_instr source_warps_per_instr
"""
import random
import sys


def load(path):
    th = []
    for line in open(path):
        v = [int(x) for x in line.split()]
        # first A access: strided = tile row, contiguous = K element (8 elements per chunk)
        th.append(dict(t=v[0], slot=v[1], warp=v[0] // 32, row=v[3], col=v[4] // 8))
    return th


def demands(g, w, warps=8):
    """Per executing warp: {slot: count}. Slots 0-3 live in even rows, 4-7 in odd rows."""
    def d(pairs):
        return {s: c for s, c in pairs if c}
    out = []
    if g == 64:      # whole rows: (w even rows, 8 - w odd rows)
        assert 4 <= w <= 8
        for i in range(warps):
            e = w if i % 2 == 0 else 8 - w
            out.append(d([(s, e) for s in range(4)] + [(s, 8 - e) for s in range(4, 8)]))
    elif g == 32:    # half rows: slot pairs (0,1) (2,3) (4,5) (6,7)
        assert 4 <= w <= 16
        for i in range(warps):
            if w <= 8:   # pairs 01,23 get w, pairs 45,67 get 8 - w (or the reverse)
                a = w if i % 2 == 0 else 8 - w
                out.append(d([(s, a) for s in range(4)] + [(s, 8 - a) for s in range(4, 8)]))
            else:        # one even pair gets w, one odd pair gets 16 - w
                k = i % 4
                ev, od = (0, 4) if k % 2 == 0 else (2, 6)
                a = w if k < 2 else 16 - w
                out.append(d([(ev, a), (ev + 1, a), (od, 16 - a), (od + 1, 16 - a)]))
    elif g == 16:    # single chunks
        assert 4 <= w <= 32
        for i in range(warps):
            if w <= 8:
                a = w if i % 2 == 0 else 8 - w
                out.append(d([(s, a) for s in range(4)] + [(s, 8 - a) for s in range(4, 8)]))
            elif w <= 16:
                k = i % 4
                ev, od = (0, 4) if k % 2 == 0 else (2, 6)
                a = w if k < 2 else 16 - w
                out.append(d([(ev, a), (ev + 1, a), (od, 16 - a), (od + 1, 16 - a)]))
            else:        # slot s gets w, slot s+4 gets 32 - w
                s = i % 4
                a = w if i < 4 else 32 - w
                out.append(d([(s, a), (s + 4, 32 - a)]))
    return out


def solve(th, dem, g, seed):
    """Greedy: every warp takes pieces of g bytes, at most one piece per global row."""
    rnd = random.Random(seed)
    per = g // 16
    warps = len(dem)
    free = {x['t'] for x in th}
    pieces = {}   # (warp, row, col // per) -> threads
    for x in th:
        pieces.setdefault((x['warp'], x['row'], x['col'] // per), []).append(x)
    perm = []
    for w in range(warps):
        need = dict(dem[w])
        rows, chosen = set(), []
        keys = list(pieces)
        rnd.shuffle(keys)
        keys.sort(key=lambda k: bin(k[0] ^ w).count('1') * 8 + (k[0] ^ w))   # near warps first
        for strict in (True, False):
            for k in keys:
                p = pieces[k]
                if any(x['t'] not in free for x in p):
                    continue
                if strict and (k[0], k[1]) in rows:
                    continue
                cnt = {}
                for x in p:
                    cnt[x['slot']] = cnt.get(x['slot'], 0) + 1
                if any(need.get(s, 0) < c for s, c in cnt.items()):
                    continue
                for x in p:
                    free.discard(x['t'])
                    chosen.append(x['t'])
                    need[x['slot']] -= 1
                rows.add((k[0], k[1]))
        if any(need.values()):
            return None
        perm += chosen
    return perm


def stats(th, perm):
    wf, rows, srcw = [], [], []
    for w in range(len(perm) // 32):
        ts = [th[t] for t in perm[w * 32:(w + 1) * 32]]
        c = {}
        for x in ts:
            c[x['slot']] = c.get(x['slot'], 0) + 1
        wf.append(max(c.values()))
        rows.append(len({(x['warp'], x['row']) for x in ts}))
        srcw.append(len({x['warp'] for x in ts}))
    return max(wf), min(wf), sum(rows) / len(rows), sum(srcw) / len(srcw)


def main():
    path, g, w, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    th = load(path)
    dem = demands(g, w)
    for s in range(8):   # every slot must be used exactly 32 times
        assert sum(d.get(s, 0) for d in dem) == 32, (s, dem)
    best = None
    for seed in range(400):
        p = solve(th, dem, g, seed)
        if p is None:
            continue
        st = stats(th, p)
        key = (abs(st[2] - 512 / g), st[3])
        if best is None or key < best[0]:
            best = (key, p, st)
        if key[0] == 0:
            break
    if best is None:
        sys.exit('no permutation found')
    open(out, 'w').write('\n'.join(map(str, best[1])) + '\n')
    print(*best[2])


if __name__ == '__main__':
    main()
