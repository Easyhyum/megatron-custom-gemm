#!/usr/bin/env python3
"""Re-pad markdown pipe tables so that columns line up in a plain-text view (display width, CJK = 2)."""
import sys, unicodedata
def w(s): return sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in s)
def cells(l): return [c.strip() for c in l.strip().strip('|').split('|')]
def fmt(rows):
    hdr, body = rows[0], rows[2:]
    n = len(hdr); allr = [hdr] + body
    for r in allr: r += [''] * (n - len(r))
    wd = [max(w(r[i]) for r in allr) for i in range(n)]
    num = [all(c == '' or c.replace(',', '').replace('.', '').replace('-', '').replace('+', '').replace('%', '').replace(' ', '').isdigit() for c in (r[i] for r in body)) for i in range(n)]
    def line(r): return '| ' + ' | '.join((' ' * (wd[i] - w(c)) + c) if num[i] and r is not hdr else c + ' ' * (wd[i] - w(c)) for i, c in enumerate(r)) + ' |'
    sep = '|' + '|'.join(('-' * (wd[i] + 1) + ':') if num[i] else '-' * (wd[i] + 2) for i in range(n)) + '|'
    return [line(hdr), sep] + [line(r) for r in body]
for fn in sys.argv[1:]:
    out, tab = [], []
    for l in open(fn).read().split('\n') + ['']:
        if l.lstrip().startswith('|'): tab.append(cells(l)); continue
        if tab: out += fmt(tab); tab = []
        out.append(l)
    open(fn, 'w').write('\n'.join(out[:-1]) + ('\n' if out[-2:] != [''] else ''))
