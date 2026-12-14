# 장별 HTML 11개를 파일 하나로 합친다. 한 번에 한 장만 보이고 왼쪽 메뉴로 전환한다.
import re, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from lib import OUT, PAGES, CSS
secs=''
for fn,title in PAGES:
    d=open(os.path.join(OUT,fn)).read()
    m=re.search(r'<main>(.*)</main>', d, re.S).group(1)
    m=re.sub(r'href="(\w+)\.html"', r'href="#\1"', m)
    secs+=f'<section id="{fn[:-5]}" hidden>{m}</section>\n'
nav=''.join(f'<a href="#{f[:-5]}">{t}</a>' for f,t in PAGES)
JS='''
function show(){var id=location.hash.slice(1);var s=document.getElementById(id);
if(!s||s.tagName!='SECTION'){id='index';}
document.querySelectorAll('main>section').forEach(function(e){e.hidden=e.id!=id});
document.querySelectorAll('nav a').forEach(function(a){a.classList.toggle('cur',a.getAttribute('href')=='#'+id)});
window.scrollTo(0,0);}
window.addEventListener('hashchange',show);show();
'''
doc=f'''<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>throttle_gemm 실험 보고서 2026-12-09</title><style>{CSS}</style></head><body><div class="wrap"><nav><h1>throttle_gemm 실험 보고서</h1>
<p>2026-12-09 · RTX PRO 6000 Blackwell Server Edition, GPU 0</p>{nav}</nav><main>{secs}</main></div><script>{JS}</script></body></html>'''
p=os.path.join(OUT,'throttle_gemm_report_2026-12-09.html')
open(p,'w').write(doc); print(p, len(doc))
