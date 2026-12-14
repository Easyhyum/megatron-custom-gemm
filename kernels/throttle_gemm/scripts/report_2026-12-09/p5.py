# 2-1장: 설정별 G2S 착지(도착) 분포. 자료: 2026-12-10 재측정 (land/<clock>/<mnk>/<stagger>_<c-evict>/<run>/bw_*.npz)
import os, glob, numpy as np
from lib import *
import fig_cycles as FC
D=os.environ.get('LAND','/workspace/kernels/throttle_gemm/results/landing_2026-12-10/data')
NB=16; tc=(np.arange(3*NB)+0.5)/NB-0.5
CLK=(('cdef','default'),('c2000','2000 MHz 고정'),('c1850','1850 MHz 고정'))
SH=(('8192,16384,2048','up+gate'),('8192,128256,2048','LM head'),('8192,2048,2048','O-proj'),('8192,2048,8192','down'))
AB=('A','B','B'); BA=('B','B','A')
SET=(('102001','off','baseline','기존. hint 없음',('A+B',)),
 ('102001','first','baseline + C evict_first','',('A+B',)),
 ('102001','last','baseline + C evict_last','',('A+B',)),
 ('102001','normal','baseline + C evict_normal','',('A+B',)),
 ('182003','off','C0','--stagger 82003',AB),
 ('182003','first','C0 + C evict_first','',AB),
 ('182003','last','C0 + C evict_last','',AB),
 ('182003','normal','C0 + C evict_normal','',AB),
 ('10182003','off','BBBBAA','10082003',BA),
 ('20182003','off','A prefetch (evict_last)','20082003',AB),
 ('30182003','off','BBBBAA + A prefetch','30082003',BA),
 ('30182003','first','BBBBAA + A prefetch + C first','30082003',BA),
 ('40182003','off','AABBBB + stage commit','40082003',AB),
 ('50182003','off','BBBBAA + stage commit','50082003',BA),
 ('600182003','first','① B evict_last + C first','600082003',AB),
 ('100182003','first','② A evict_first + C first','100082003',AB),
 ('700182003','first','A evict_first + B evict_last + C first','700082003',AB))
COL=('#c9482b','#3b6fb6','#2f9e77')
def get(clk,mnk,st,ce):
    fs=sorted(glob.glob(f'{D}/{clk}/{mnk}/{st}_{ce}/*/bw_{st}.npz'))
    if not fs: return None
    R=[np.load(f) for f in fs]
    return np.mean([r['F'] for r in R],0), np.mean([r['ti'] for r in R],0), float(np.mean([r['per'] for r in R])), len(fs)
def deadline(st,pp,parts):
    if parts==1: return 2.0
    return 1.0 if (pp==0 and (int(st)//10000000)%10<4) else 2.0
def stats(F,ti,st):
    parts=len(F); out=[]
    rate=np.zeros(3*NB)
    for pp in range(parts):
        dl=deadline(st,pp,parts)
        q=[(tc[int(np.argmax(F[pp]>=x))]-ti[pp]) if F[pp].max()>=x else float('nan') for x in (0.5,0.9,0.99)]
        fl=100*(1-float(np.interp(dl,tc,F[pp])))
        out.append((ti[pp],q,dl,fl))
        rate+=np.diff(np.concatenate(([0],F[pp])))/parts
    fold=rate.reshape(3,NB).sum(0)          # 정상 상태에서 k-block 안 1/16 구간별 착지량 (stage 대비)
    f4=fold.reshape(4,4).sum(1)
    return out, rate, (fold.max()/max(fold.mean(),1e-9), f4.max()/max(f4.mean(),1e-9))
def panel(x,y,F,ti,st,title):
    W,Hc,Hr=250,84,44; X=lambda t:x+30+(t/2.5)*(W-40); o=''
    parts=len(F); o+=FC.Tx(x+30,y+10,title,'m')
    y0=y+16
    for t in (0,1,2):
        o+=FC.L(X(t),y0,X(t),y0+Hc+8+Hr,'bd')+FC.Tx(X(t),y0+Hc+8+Hr+12,str(t),'m','middle')
    for v in (0,0.5,1): o+=FC.L(X(0),y0+Hc*(1-v),X(2.5),y0+Hc*(1-v),'ax')+FC.Tx(x+26,y0+Hc*(1-v)+4,f'{v:g}','m','end')
    sel=tc>=0; rate_tot=np.zeros(3*NB)
    for pp in range(parts):
        c=COL[pp if parts>1 else 1]
        pts=' '.join(f'{X(t):.1f},{y0+Hc*(1-f):.1f}' for t,f in zip(tc[sel],F[pp][sel]) if t<=2.5)
        o+=f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="1.8"/>'
        o+=f'<circle cx="{X(ti[pp]):.1f}" cy="{y0+Hc}" r="3" fill="{c}"/>'
        dl=deadline(st,pp,parts)
        o+=f'<line x1="{X(dl)+pp*2-2:.1f}" y1="{y0}" x2="{X(dl)+pp*2-2:.1f}" y2="{y0+Hc}" stroke="{c}" stroke-width="1.5" stroke-dasharray="2 2"/>'
    # 도착률 막대 (조각별 누적 막대)
    yb=y0+Hc+8+Hr; base=np.zeros(3*NB); bw=(W-40)/2.5/NB
    rates=[np.diff(np.concatenate(([0],F[pp])))/parts for pp in range(parts)]
    mx=0.6
    for pp in range(parts):
        c=COL[pp if parts>1 else 1]
        for i in range(3*NB):
            if tc[i]<0 or tc[i]>2.5 or rates[pp][i]<=0.002: continue
            h=min(rates[pp][i],mx)/mx*Hr; b=min(base[i],mx)/mx*Hr
            o+=f'<rect x="{X(tc[i])-bw/2+0.5:.1f}" y="{yb-b-h:.1f}" width="{bw-1:.1f}" height="{h:.1f}" fill="{c}"/>'
        base+=rates[pp]
    o+=FC.L(X(0),yb,X(2.5),yb,'ax')
    return o
def row(mnk,st,ce,name,sub,ops):
    data=[get(c,mnk,st,ce) for c,_ in CLK]
    if all(d is None for d in data): return '',None
    H=190; o=FC.Tx(4,30,name,'b')
    if sub: o+=FC.Tx(4,46,sub,'m')
    yy=64
    for pp,op in enumerate(ops):
        c=COL[pp if len(ops)>1 else 1]
        o+=f'<rect x="4" y="{yy-9}" width="12" height="4" fill="{c}"/>'+FC.Tx(22,yy,(f'조각 {pp} = {op}' if len(ops)>1 else '전체 (A + B)'),'m'); yy+=15
    cells=[]
    for i,(d,(ck,cn)) in enumerate(zip(data,CLK)):
        if d is None: cells.append(None); continue
        F,ti,per,n=d; s,rate,pk=stats(F,ti,st)
        o+=panel(230+i*272,6,F,ti,st,f'{cn} · 봉우리 ÷ 평균 {pk[0]:.2f}')
        cells.append((s,pk,n))
    return FC.svg(1060,H,o),cells
def fmt(cells,k):
    r=[]
    for c in cells:
        if c is None: r.append('–'); continue
        s,pk,n=c
        if k=='q': r.append(' / '.join((f'{x[0]+x[1][2]:.2f}' if x[1][2]==x[1][2] else '2.5 초과') for x in s))
        elif k=='f': r.append(' / '.join(f'{x[3]:.2f}' for x in s))
        else: r.append(f'{pk[0]:.2f} ({pk[1]:.2f})')
    return r
body='''<p class="lead">LEADTEXT</p>
'''+FC.FCSS+'''
<h2>요약 (up+gate, default 클럭 기준)</h2>
<ul>
<li><b>baseline:</b> 한 stage의 도착이 1/16 k-block 구간 한두 개에 몰립니다. 봉우리 ÷ 평균은 1/16 구간 기준 8.2 ~ 8.9, 1/4 구간 기준 2.5 ~ 2.6이고 클럭을 바꿔도 거의 같습니다(다른 shape는 7.4 ~ 9.0).</li>
<li><b>세 조각 설정:</b> 봉우리 ÷ 평균이 1/16 구간 기준 2.6 ~ 4.0, 1/4 구간 기준 1.2 ~ 1.7로 내려갑니다. 1/4 구간 기준으로는 ① B evict_last + C first(1.18)와 C0 계열(1.19 ~ 1.25)이 가장 고르고, 1/16 구간 기준으로는 A prefetch(2.89)와 ①(2.97)이 가장 낮습니다.</li>
<li><b>C store hint (first / last / normal):</b> baseline의 도착 분포는 바뀌지 않습니다. C0의 조각 0 미도착 비율은 off 3.17%, first 4.43%, last 1.69%, normal 4.12%로 흩어져 있고 일관된 방향이 없습니다. down에서는 C evict_last가 세 클럭 모두에서 조각 0의 미도착을 늘립니다(default 2.04 → 6.89%).</li>
<li><b>stage commit:</b> 조각 0의 미도착이 0.00 ~ 0.07%로 사라집니다. 조각 1, 2의 미도착(default 0.5 ~ 2.2%)은 그대로 남습니다.</li>
<li><b>A prefetch:</b> BBBBAA와 함께 쓰면 조각 0(B)의 미도착이 9.2 ~ 9.5%로 늘어납니다.</li>
<li><b>② A evict_first + C first:</b> 꼬리가 가장 깁니다. 조각 0(A)의 미도착이 11.5%이고, 조각 1과 2는 2.5 k-block 안에 99%에 닿지 못합니다. LM head에서도 같습니다(9.7%).</li>
<li><b>클럭:</b> 클럭을 낮추면 미도착 비율은 줄지만(C0 조각 0: 3.17 → 0.84 → 0.12%) 봉우리 ÷ 평균은 거의 변하지 않습니다.</li>
<li><b>O-proj:</b> A evict_first + B evict_last + C first를 빼면 모든 설정에서 기한 전에 전부 도착합니다.</li>
</ul>
<div class="note">미도착 비율은 3회 평균이고 default 클럭에서는 실행 간 편차를 따로 내지 않았습니다. C store hint처럼 차이가 1 ~ 2%p인 비교는 방향을 단정할 수 없습니다. 이번 측정에서 baseline의 기한은 2 k-block으로 계산했으므로, 5장과 3장의 baseline 미도착 값(1 k-block 기준 2.37%, 1.34%)과는 기준이 다릅니다.</div>
<h2>측정 방법과 그림 읽는 법</h2>
<ul>
<li><b>측정:</b> 2026-12-10에 landing trace 빌드(<code>--stagger</code>에 100000을 더한 것)로 설정마다 3회씩 다시 재서 평균했습니다. 클럭은 default, 2000 MHz 고정, 1850 MHz 고정입니다.</li>
<li><b>GPU 점유 확인:</b> 실행마다 시작 전에 GPU 0에 다른 프로세스가 없는지 확인하고, 실행 중에 다른 프로세스가 보이면 그 실행을 버리고 다시 쟀습니다.</li>
<li><b>가로축:</b> stage 경계 P(i)부터의 시간(k-block)입니다. 0 ~ 2.5 k-block을 그렸습니다. 시간 해상도는 1/16 k-block입니다.</li>
<li><b>위쪽 선:</b> 그 조각의 load 중 SMEM에 도착한 비율(0 ~ 1)입니다. 바닥의 점은 발행 시점, 같은 색 점선은 착지 기한입니다.</li>
<li><b>아래쪽 막대:</b> 1/16 k-block 구간마다 새로 도착한 양(stage 전체 대비)입니다. 막대가 한 곳에 몰릴수록 load가 한꺼번에 도착합니다. 0.6에서 잘랐습니다.</li>
<li><b>봉우리 ÷ 평균:</b> 정상 상태에서는 연속한 stage의 도착이 겹치므로, 막대를 1 k-block 주기로 접어 더한 뒤 가장 큰 구간을 평균으로 나눈 값입니다. 1.0이면 완전히 고르고, 16이면 한 구간에 전부 몰린 것입니다. 표의 괄호 값은 같은 계산을 1/4 k-block 구간으로 한 것입니다(1.0 ~ 4). 구간이 좁을수록 값이 커지므로, 이전 장의 값(baseline 약 4.2는 1/8 구간, C0 약 1.24는 1/4 구간)과는 같은 구간 폭끼리만 비교할 수 있습니다.</li>
<li><b>기한:</b> baseline은 코드 기준(<code>cp_async_wait&lt;kStages − 2&gt;</code>) 2 k-block입니다. 세 조각 설정에서 조각 0은 stage commit이 없으면 1 k-block, 있으면 2 k-block이고 조각 1, 2는 P(i+2)입니다. 기한은 A인지 B인지가 아니라 조각 번호(발행 위치)로 정해집니다.</li>
<li><b>trace 빌드의 한계:</b> trace 빌드는 일반 빌드보다 k-block이 5 ~ 8% 깁니다. 분포의 모양을 보는 용도입니다.</li>
</ul>
'''
summ={}
for si,(mnk,sn) in enumerate(SH):
    figs=''; rows_q=[]; rows_f=[]; rows_p=[]
    for st,ce,name,sub,ops in SET:
        f,cells=row(mnk,st,ce,name,sub,ops)
        if cells is None: continue
        figs+=f
        rows_q.append(name+'|'+'|'.join(fmt(cells,'q'))); rows_f.append(name+'|'+'|'.join(fmt(cells,'f'))); rows_p.append(name+'|'+'|'.join(fmt(cells,'p')))
        summ[(mnk,name)]=cells
    hd='설정|default|2000 고정|1850 고정'
    body+=f'<h2>{sn} ({mnk})</h2><details{" open" if si==0 else ""}><summary>설정별 도착 분포 그림 ({len(rows_q)}개 설정 × 3개 클럭)</summary>{figs}</details>'
    body+='<h3>봉우리 ÷ 평균: 1/16 k-block 구간 기준 (괄호는 1/4 k-block 구간 기준)</h3>'+T(hd,'\n'.join(rows_p))
    body+='<h3>99% 도착 시점 (stage 경계부터, k-block; 조각 0 / 1 / 2)</h3>'+T(hd,'\n'.join(rows_q))
    body+='<h3>기한 시점에 아직 도착하지 않은 비율 (%; 조각 0 / 1 / 2)</h3>'+T(hd,'\n'.join(rows_f))
import pickle; pickle.dump(summ,open('/tmp/claude-0/s/270175593507/scratchpad/land/summ.pkl','wb'))
lead=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'landing_lead.txt')).read().strip() if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)),'landing_lead.txt')) else ''
page('landing.html', body.replace('LEADTEXT',lead))
