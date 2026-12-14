# cycles 장의 그림 (inline SVG). 수치: stage_counts.md, clock_lock_2000 결과 파일 (up+gate, 2000 MHz 고정).
KB=2064.5
FCSS='''<style>
.fg text{font:12px -apple-system,"Segoe UI","Noto Sans KR","Malgun Gothic",sans-serif;fill:var(--fg)}
.fg .m{fill:var(--mut);font-size:11px}.fg .b{font-weight:600}.fg .w{fill:#fff}
.fg .ax{stroke:var(--line);stroke-width:1}.fg .bd{stroke:var(--mut);stroke-width:1;stroke-dasharray:4 3}
.fg .mma{fill:#3b6fb6}.fg .s2r{fill:#2f9e77}.fg .iss{fill:#c9482b}.fg .fly{fill:#e0a030;opacity:.55}.fg .fly2{fill:#e0a030}
.fg .dl{stroke:#c9482b;stroke-width:2}.fg .use{fill:#3b6fb6;opacity:.35}.fg .idle{fill:var(--head);stroke:var(--line)}
.fg .dram{fill:#8a5fbf}.fg .l2{fill:#e0a030}
</style>'''
def svg(w,h,body): return f'<div class="tw"><svg class="fg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">{body}</svg></div>'
def R(x,y,w,h,c,rx=3): return f'<rect x="{x:.1f}" y="{y}" width="{max(w,1):.1f}" height="{h}" rx="{rx}" class="{c}"/>'
def Tx(x,y,s,c='',a='start'): return f'<text x="{x:.1f}" y="{y}" class="{c}" text-anchor="{a}">{s}</text>'
def L(x1,y1,x2,y2,c): return f'<line x1="{x1:.1f}" y1="{y1}" x2="{x2:.1f}" y2="{y2}" class="{c}"/>'

# (이름, 부제, 발행 시점, 착지 50/90/99 (발행 후 k-block), 기한 절대 시점, 기한 글자)
CFG={
 'base':dict(kb=2064.5, s2r='front', s2rsub='step 앞에 ld 8개, 약 +21 / step', peak='착지 봉우리 ÷ 평균: 약 4.2 (k-block의 1/8 구간에 53%가 착지)',
   loads=[('G2S 전체 (A 2 + B 4)','6개 전부 경계에서 발행',0,(0.59,0.78,1.16),2.0,'기한 +2.00')]),
 'c0':dict(kb=2072.2, s2r='spread', s2rsub='mma 사이에 분산, 약 +9 / step', peak='착지 봉우리 ÷ 평균: 약 1.24 (4등분 구간별 0.21 / 0.28 / 0.31 / 0.20)',
   loads=[('조각 0 (A 2개)','경계에서 발행',0,(0.34,0.53,0.84),1.0,'기한 +1.00'),
          ('조각 1 (B 2개)','+0.45 k-block (약 930 cycle)',0.45,(0.15,0.40,0.77),2.0,'기한 +1.55'),
          ('조각 2 (B 2개)','+0.72 k-block (약 1,490 cycle)',0.72,(0.19,0.38,0.63),2.0,'기한 +1.28')]),
 'commit':dict(kb=2071.7, s2r='spread', s2rsub='mma 사이에 분산, 약 +9 / step', peak='착지 봉우리 ÷ 평균: 약 1.4 (4등분 구간별 0.34 / 0.16 / 0.36 / 0.14)',
   loads=[('조각 0 (B 2개)','경계에서 발행',0,(0.53,0.66,1.09),2.0,'기한 +2.00'),
          ('조각 1 (B 2개)','+0.44 k-block (약 910 cycle)',0.44,(0.26,0.51,0.76),2.0,'기한 +1.56'),
          ('조각 2 (A 2개)','+0.71 k-block (약 1,470 cycle)',0.71,(0.35,0.35,0.60),2.0,'기한 +1.29')]),
}
def fig1(key):
    c=CFG[key]; kbc=c['kb']; n=len(c['loads'])
    W=1060; H=236+56*n; x0=200; S=380.0
    X=lambda k: x0+k*S
    o=''
    for k in (0,0.5,1,1.5,2):
        o+=L(X(k),44,X(k),H-66,'bd' if k in (0,1,2) else 'ax')
        o+=Tx(X(k),30,f'{k:g} k-block','b' if k in(0,1,2) else 'm','middle')
        o+=Tx(X(k),H-50,f'{k*kbc:,.0f} cycle','m','middle')
    for k,nm in ((0,'P(i)'),(1,'P(i+1)'),(2,'P(i+2)')): o+=Tx(X(k),14,nm+' stage 경계','m','middle')
    y=58
    def lab(t,sub=''):
        nonlocal o; o+=Tx(8,y+16,t,'b')+ (Tx(8,y+31,sub,'m') if sub else '')
    lab('Tensor core (mma)','8 warp, mma 1개 32 cycle')
    for kb in (0,1):
        for st in (0,1):
            o+=R(X(kb+st*0.5)+1,y,S*0.5-2,26,'mma')+Tx(X(kb+st*0.5+0.25),y+17,'MMA step · mma 32개 · 1,025','w','middle')
    y+=46
    lab('S2R (ldmatrix)',c['s2rsub'])
    for kb in (0,1):
        for st in (0,1):
            if c['s2r']=='front': o+=R(X(kb+st*0.5)+1,y,S*256.6/kbc,26,'s2r')
            else:
                for j in range(8): o+=R(X(kb+st*0.5)+3+j*S*0.5/8,y,6,26,'s2r',1)
    y+=52
    o+=L(8,y-10,W-8,y-10,'ax')
    o+=Tx(8,y+2,'G2S (cp.async) — stage i+3의 24,576 B: 발행 → 착지 → 기한','b'); y+=14
    for name,sub,issue,q,deadline,dtxt in c['loads']:
        lab(name,sub)
        for v in (q[2],q[1],q[0]): o+=R(X(issue),y+5,X(issue+v)-X(issue),16,'fly')
        o+=R(X(issue),y,S*0.07,26,'iss')
        last=-99
        for v,t in zip(q,('50','90','99')):
            o+=L(X(issue+v),y+3,X(issue+v),y+23,'ax')
            if X(issue+v)-last>24: o+=Tx(X(issue+v),y+38,t+'%','m','middle'); last=X(issue+v)
        o+=L(X(deadline),y-3,X(deadline),y+29,'dl')+Tx(X(deadline)+5,y+17,dtxt,'m')
        y+=56
    o+=Tx(x0,H-30,c['peak'],'m')
    ly=H-10; lx=x0
    for cl,t,wd in (('mma','연산',60),('s2r','S2R',60),('iss','cp.async 발행 (약 150 cycle)',200),('fly','착지 진행 (50 / 90 / 99%)',190)):
        o+=R(lx,ly-11,14,12,cl,2)+Tx(lx+19,ly,t,'m'); lx+=wd
    o+=L(lx,ly-12,lx,ly+1,'dl')+Tx(lx+7,ly,'착지 기한 (wait_group)','m')
    return svg(W,H,o)

def fig2(key):
    W,H=1060,250; x0=200; S=140.0; X=lambda k:x0+k*S
    o=''
    for k in range(7):
        o+=L(X(k),30,X(k),H-34,'bd')
        if k<6: o+=Tx(X(k)+S/2,20,f'k-block {"i" if k==0 else "i+"+str(k)}','m','middle')
    y=40
    for r in range(4):
        o+=Tx(8,y+17,f'stage i+{r+3} (SMEM 칸 {(r+3)%4})','b')
        if key=='base':
            o+=R(X(r),y,S*2,26,'fly2')+Tx(X(r)+S,y+17,'load 중: 발행 → 기한까지 2 k-block','','middle')
            o+=R(X(r),y,10,26,'iss')+L(X(r+2),y-3,X(r+2),y+29,'dl')
        else:
            parts=((0,1.0,'조각 0'),(0.45,2.0,'조각 1'),(0.72,2.0,'조각 2')) if key=='c0' else ((0,2.0,'조각 0'),(0.44,2.0,'조각 1'),(0.71,2.0,'조각 2'))
            for pi,(st,dl,nm) in enumerate(parts):
                yy=y+pi*9
                o+=R(X(r+st),yy,S*(dl-st),8,'fly2',2)+R(X(r+st),yy,6,8,'iss',1)
                o+=L(X(r+dl),yy-1,X(r+dl),yy+9,'dl')
            if key=='c0': o+=R(X(r+1)+2,y,S-4,8,'idle',2)
        o+=R(X(r+2)+2,y,S-4,26,'idle')+Tx(X(r+2)+S/2,y+17,'착지 완료, 대기','m','middle')
        if r+3<6: o+=R(X(r+3)+1,y,S-2,26,'mma')+Tx(X(r+3)+S/2,y+17,'S2R → mma','w','middle')
        y+=40
    t={'base':'한 stage가 한 번에 발행되어 2 k-block 동안 load됩니다. 같은 시점에 load 중인 stage는 2개입니다.',
       'c0':'줄마다 위에서부터 조각 0, 1, 2입니다. 조각 0은 1 k-block 안에, 조각 1과 2는 P(i+2)까지 착지해야 합니다.',
       'commit':'줄마다 위에서부터 조각 0, 1, 2입니다. 세 조각 모두 P(i+2)까지 착지하면 됩니다.'}[key]
    o+=Tx(x0,H-10,t,'m')
    return svg(W,H,o)

def fig3():
    W,H=1060,250; x0=200; S=230.0; X=lambda k:x0+k*S
    o=''
    for k in range(4):
        o+=L(X(k),24,X(k),H-30,'bd' if k==1 else 'ax')+Tx(X(k),16,f'{k} k-block = {k*KB:,.0f} cycle','b' if k==1 else 'm','middle')
    rows=(('k-block window','연산이 정하는 주기',2064.5,'mma','2,064.5'),
          ('필요한 평균 load','window 안에 24,576 B',2064.5,'idle','27.0 / 23.8 / 22.0 GB/s (default / 2000 / 1850)'),
          ('L2에서 1 stage','188 SM 동시',1395,'l2','1,389 ~ 1,425 cycle = 0.67 ~ 0.69 k-block (클럭과 무관)'),
          ('DRAM에서, 1850','188 SM 동시, 3.0 µs',5540,'dram','5,540 cycle = 2.68 k-block'),
          ('DRAM에서, 2000','',5990,'dram','5,990 cycle = 2.90 k-block'),
          ('DRAM에서, default','',6890,'dram','6,890 cycle = 3.34 k-block'))
    y=32
    for n,s,c,cl,t in rows:
        o+=Tx(8,y+14,n,'b')+(Tx(8,y+27,s,'m') if s else '')
        w=S*c/KB
        o+=R(x0,y+2,w,20,cl)
        o+=Tx(x0+w+6 if w<560 else x0+8,y+17,t,'m' if w<560 else 'w')
        y+=31
    return svg(W,H,o)
