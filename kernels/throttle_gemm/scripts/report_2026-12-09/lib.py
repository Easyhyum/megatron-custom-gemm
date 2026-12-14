import html, os
OUT='/workspace/kernels/throttle_gemm/results/report_2026-12-09'
os.makedirs(OUT, exist_ok=True)
PAGES=[('index.html','개요와 결론'),('setup.html','1. 커널과 실험 도구'),('cycles.html','2. cycle 수와 시간 축'),('landing.html','2-1. 설정별 load 도착 분포'),
       ('reuse_evict.html','3. 재사용 횟수와 L2 우선순위'),('order_commit.html','4. load 순서와 stage commit'),
       ('clock_lock.html','5. 클럭 고정 실험'),('upgate_loss.html','6. up+gate 손실 분석'),
       ('wave_cause.html','7. 초반 wave 지연의 원인'),('power.html','8. 전력 spike 관점'),
       ('scope_plan.html','9. 오실로스코프 실험 계획'),('raw.html','10. 원자료')]
CSS='''
:root{--bg:#fbfbfa;--fg:#1c1c1c;--mut:#666;--line:#d9d9d6;--head:#efefec;--acc:#1f5fbf;--navbg:#f3f3f0;--warn:#fff6dc;--code:#f0f0ed}
@media (prefers-color-scheme:dark){:root{--bg:#17181a;--fg:#e6e6e3;--mut:#9a9a96;--line:#3a3b3e;--head:#24262a;--acc:#7fb0ff;--navbg:#1e2023;--warn:#3a3214;--code:#24262a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.65 -apple-system,"Segoe UI","Noto Sans KR","Malgun Gothic",sans-serif}
.wrap{display:flex;min-height:100vh}nav{width:250px;flex:none;background:var(--navbg);border-right:1px solid var(--line);padding:20px 14px;position:sticky;top:0;height:100vh;overflow:auto}
nav h1{font-size:15px;margin:0 0 4px}nav p{font-size:12px;color:var(--mut);margin:0 0 14px}
nav a{display:block;padding:6px 10px;border-radius:6px;color:var(--fg);text-decoration:none;font-size:14px}nav a:hover{background:var(--head)}nav a.cur{background:var(--acc);color:#fff}
main{flex:1;min-width:0;padding:28px 40px 80px;max-width:1180px}
h1.t{font-size:24px;margin:0 0 6px}h2{font-size:19px;margin:34px 0 10px;padding-bottom:5px;border-bottom:1px solid var(--line)}h3{font-size:16px;margin:24px 0 8px}
p.lead{font-size:16px;margin:8px 0 18px}.mut{color:var(--mut);font-size:13px}
.tw{overflow-x:auto;margin:10px 0 16px}table{border-collapse:collapse;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{border:1px solid var(--line);padding:5px 10px;text-align:right;white-space:nowrap}th{background:var(--head);font-weight:600;text-align:center}
td:first-child,th:first-child{text-align:left}td.l{text-align:left;white-space:normal}
code{background:var(--code);padding:1px 5px;border-radius:4px;font-size:13px}pre{background:var(--code);padding:12px;border-radius:6px;overflow-x:auto;font-size:12px;line-height:1.45}
.note{background:var(--warn);border-left:4px solid #d9a400;padding:10px 14px;margin:14px 0;border-radius:4px}
.box{border:1px solid var(--line);border-radius:8px;padding:12px 16px;margin:14px 0}
details{border:1px solid var(--line);border-radius:6px;margin:8px 0;padding:6px 12px}summary{cursor:pointer;font-weight:600}
.pn{display:flex;justify-content:space-between;margin-top:40px;border-top:1px solid var(--line);padding-top:14px}.pn a{color:var(--acc);text-decoration:none}
ul{padding-left:22px}li{margin:3px 0}
@media (max-width:820px){.wrap{display:block}nav{width:auto;height:auto;position:static}main{padding:18px}}
'''
def T(head, rows, left=()):
    h=''.join(f'<th>{c.strip()}</th>' for c in head.split('|'))
    b=''
    for r in rows.strip().split('\n'):
        cs=[c.strip() for c in r.split('|')]
        b+='<tr>'+''.join(f'<td class="l">{c}</td>' if i in left else f'<td>{c}</td>' for i,c in enumerate(cs))+'</tr>'
    return f'<div class="tw"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'
def page(fn, body):
    i=[p[0] for p in PAGES].index(fn); title=PAGES[i][1]
    nav=''.join(f'<a href="{f}"{" class=cur" if f==fn else ""}>{t}</a>' for f,t in PAGES)
    prev=f'<a href="{PAGES[i-1][0]}">← {PAGES[i-1][1]}</a>' if i>0 else '<span></span>'
    nxt=f'<a href="{PAGES[i+1][0]}">{PAGES[i+1][1]} →</a>' if i+1<len(PAGES) else '<span></span>'
    doc=f'''<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · throttle_gemm 실험 보고서</title><style>{CSS}</style></head><body><div class="wrap"><nav><h1>throttle_gemm 실험 보고서</h1>
<p>2026-12-09 · RTX PRO 6000 Blackwell Server Edition, GPU 0</p>{nav}</nav><main><h1 class="t">{title}</h1>{body}<div class="pn">{prev}{nxt}</div></main></div></body></html>'''
    open(os.path.join(OUT,fn),'w').write(doc)
def raw(path):
    return html.escape(open(path).read())
