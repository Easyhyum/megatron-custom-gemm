#!/usr/bin/env python3
"""Summarises a run_ab.sh result folder (raw.txt) into report.md."""
import sys, re, collections, statistics as st
d = sys.argv[1]; R = collections.defaultdict(lambda: collections.defaultdict(list)); cs = collections.defaultdict(set); nan = 0
for l in open(d + '/raw.txt'):
    m = dict(re.findall(r'(\w+)=(\S+)', l))
    if 'med_us' not in m: continue
    k = (m['kind'], int(m['B']), int(m['S'])); R[k][m['build']].append((float(m['med_us']), float(m['min_us']))); cs[k].add(m['checksum']); nan += int(m['naninf'])
L = ['# C0a, C0b 대 원본: 실행 결과', '', f'- 폴더: `{d}`', f'- 출력 일치: {"모든 크기에서 원본과 bit 단위로 같음" if all(len(v) == 1 for v in cs.values()) else "**다른 크기가 있음**"} (NaN/Inf {nan}개)',
     '- 시간은 launch 1회(동기화 포함)의 중앙값을 round별로 구한 뒤 그 중앙값. "round 범위"는 round 간 최소~최대.', '']
names = {'fwd': '학습 forward', 'dec': 'decode'}
for kind in ('fwd', 'dec'):
    L += [f'## {names[kind]}', '', '| B | S | 원본 µs | C0a µs | C0a 차이 | C0b µs | C0b 차이 | 원본 round 범위 | 출력 |', '|---|---|---|---|---|---|---|---|---|']
    for k in R:
        if k[0] != kind or not R[k]['base'] or not R[k]['c0a'] or not R[k]['c0b']: continue
        b = [x[0] for x in R[k]['base']]; mb = st.median(b); ma = st.median([x[0] for x in R[k]['c0a']]); mc = st.median([x[0] for x in R[k]['c0b']])
        L.append(f"| {k[1]} | {k[2]:,} | {mb:,.1f} | {ma:,.1f} | {100 * (ma / mb - 1):+.1f}% | {mc:,.1f} | {100 * (mc / mb - 1):+.1f}% | {min(b):,.1f} ~ {max(b):,.1f} | {'같음' if len(cs[k]) == 1 else '다름'} |")
    L.append('')
L.append('차이가 +이면 원본보다 느린 것입니다. 시간 측정의 눈금은 약 0.24 µs입니다.'); open(d + '/report.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
