#!/usr/bin/env python3
"""Builds ONE self-contained analysis/index.html (python3 build_html.py): the index README, every revision README and every
spike_check test report, with all figures embedded, so the single file can be downloaded and opened anywhere. Needs 'markdown'."""
import os, re, glob, base64, markdown
root = os.path.dirname(os.path.abspath(__file__))
CSS = """
body{font-family:-apple-system,'Segoe UI','Noto Sans KR','Malgun Gothic',sans-serif;line-height:1.65;color:#1f2328;background:#fff;margin:0}
main{max-width:1180px;margin:0 auto;padding:24px 28px 80px}
nav{background:#f6f8fa;border-bottom:1px solid #d0d7de;padding:10px 28px;font-size:14px;position:sticky;top:0;z-index:5}
section{scroll-margin-top:52px;border-top:6px solid #d0d7de;margin-top:56px;padding-top:6px} section:first-of-type{border-top:none;margin-top:0}
details{border:1px solid #c5ccd3;border-radius:6px;margin:8px 0;padding:6px 14px} summary{cursor:pointer;font-weight:600} details h1{font-size:18px;border:none} details h2{font-size:16px;margin-top:18px}
nav a{margin-right:14px;text-decoration:none;color:#0969da;white-space:nowrap} nav a.cur{font-weight:700;color:#1f2328}
h1{font-size:26px;border-bottom:2px solid #d0d7de;padding-bottom:8px} h2{font-size:20px;border-bottom:1px solid #d8dee4;padding-bottom:5px;margin-top:34px} h3{font-size:16px;margin-top:24px}
table{border-collapse:collapse;margin:12px 0 18px;font-size:14px;display:block;overflow-x:auto;max-width:100%}
th,td{border:1px solid #c5ccd3;padding:6px 12px;text-align:left;vertical-align:top} th{background:#eef1f4;white-space:nowrap} tr:nth-child(even) td{background:#fafbfc}
td{font-variant-numeric:tabular-nums}
code{background:#eff1f3;padding:1px 5px;border-radius:4px;font-size:90%;font-family:ui-monospace,Menlo,Consolas,monospace} pre{background:#f6f8fa;padding:12px 14px;border-radius:6px;overflow-x:auto} pre code{background:none;padding:0}
img{max-width:100%;border:1px solid #d0d7de;border-radius:4px;margin:8px 0} a{color:#0969da}
@media (prefers-color-scheme:dark){body{background:#0d1117;color:#e6edf3} nav{background:#161b22;border-color:#30363d} nav a.cur{color:#e6edf3} h1,h2{border-color:#30363d}
 th{background:#1c2128} th,td{border-color:#3d444d} tr:nth-child(even) td{background:#12171e} code{background:#262c36} pre{background:#161b22} img{background:#fff;border-color:#30363d} a,nav a{color:#4493f8}}
"""
revs = sorted(d for d in os.listdir(root) if re.match(r'r\d\d_', d) and os.path.isfile(os.path.join(root, d, 'README.md')))
def render(md_path, inline_img=True):
    base = os.path.dirname(md_path)
    html = markdown.markdown(open(md_path, encoding='utf-8').read(), extensions=['tables', 'fenced_code'])
    html = re.sub(r'href="(?:\.\./)?(r\d\d)_[^"/]*/README\.md"', r'href="#\1"', html)          # links between revisions -> anchors in this file
    def img(m):
        p = os.path.join(base, m.group(1))
        return 'src="data:image/png;base64,' + base64.b64encode(open(p, 'rb').read()).decode() + '"' if os.path.isfile(p) else m.group(0)
    return re.sub(r'src="([^":]+\.png)"', img, html)
parts = ['<section id="top">' + render(os.path.join(root, 'README.md')) + '</section>']
for r in revs: parts.append(f'<section id="{r[:3]}">' + render(os.path.join(root, r, 'README.md')) + '</section>')
tests = sorted(glob.glob(os.path.join(root, '..', 'spike_check', 'results', '*', 'report.md')))
if tests:
    t = ['<section id="tests"><h1>부록 — spike_check 실험별 report</h1><p>실험 폴더 하나가 항목 하나입니다 (<code>spike_check/results/&lt;날짜_시각&gt;_&lt;종류&gt;_B&lt;배치&gt;_S&lt;길이&gt;/report.md</code>). 눌러서 펼칩니다.</p>']
    for p in tests:
        name = os.path.basename(os.path.dirname(p)); t.append(f'<details id="{name}"><summary>{name}</summary>{render(p)}</details>')
    parts.append(''.join(t) + '</section>')
nav = '<a href="#top">목차</a>' + ''.join(f'<a href="#{r[:3]}">{r[:3]}</a>' for r in revs) + ('<a href="#tests">실험별 report</a>' if tests else '')
out = f'<!DOCTYPE html>\n<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>attention 전력 spike 분석 기록</title><style>{CSS}</style></head>\n<body><nav>{nav}</nav><main>\n' + '\n'.join(parts) + '\n</main></body></html>\n'
dst = os.path.join(root, 'index.html'); open(dst, 'w', encoding='utf-8').write(out)
print(f'{dst}: {len(revs)} revisions, {len(tests)} test reports, {len(out) / 1e6:.1f} MB, external references: {len(re.findall(r"(?:src|href)=.(?!#|data:)", out))}')
