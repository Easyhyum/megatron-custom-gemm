from lib import *
import glob, os
page('power.html', '''
<p class="lead">최종 목표는 default 클럭에서 전력 spike를 최대한 줄이는 것입니다. 지금까지의 데이터로는 load 분할이 spike를 줄인다는 근거가 없고, 정상 구간에서는 더 평탄하게 만들 여지 자체가 작습니다.</p>
<div class="note">NVML 전력은 100 ms마다 갱신되고 약 25 ms 구간의 평균이라 spike 판단에 쓸 수 없습니다. 이 장에서 spike 관련 근거로 쓰는 것은 SM 클럭의 실측(clock64 대 globaltimer)과 착지 분포, SM 위상입니다. k-block 주기(약 1 MHz)의 전력 변동은 직접 재지 못했습니다.</div>
<h2>걱정한 상황: 모든 SM이 같은 순간에 load하는가</h2>
<p>CTA 시작 시각을 k-block 주기로 나눈 위상이 188개 SM 사이에 얼마나 모여 있는지 쟀습니다(up+gate C0, 2000 MHz 고정, 1 = 완전 정렬, 무작위면 약 0.06, 2회 측정).</p>
'''+T('wave|0|1|2|3|5|10|20', '''
정렬도|0.97 / 0.97|0.19 / 0.17|0.04 / 0.20|0.07 / 0.18|0.09 / 0.19|0.13 / 0.05|0.17 / 0.09
''')+'''
<ul>
<li>wave 0(첫 약 73 µs)에서는 모든 SM이 같은 위상입니다. 이 구간에서는 k-block마다 188개 SM의 load가 겹칩니다.</li>
<li>wave 1부터는 무작위에 가깝습니다. CTA 시작 시각이 1.5 µs 이상 벌어지는데 k-block 주기가 약 1 µs라서 위상이 섞입니다.</li>
<li>따라서 커널 대부분의 구간에서 SM 전체의 load 합은 이미 시간적으로 평탄합니다. SM 안에서 load를 나눠도 전체 합의 봉우리는 더 낮아질 것이 거의 없습니다.</li>
</ul>
<h2>시작 직후 클럭 하락: 설정별 비교 (up+gate)</h2>
<p>커널 시작 기준 시각 구간별 실측 클럭(MHz, 12회 평균)입니다.</p>
'''+T('조건|설정|시작 전|0 ~ 10 µs|10 ~ 20|20 ~ 40|40 ~ 80|80 ~ 160|160 ~ 400', '''
default|baseline|2,430.0|2,381|2,399|2,287|2,177|2,304|2,346
default|C0|2,430.0|2,380|2,396|2,293|2,173|2,299|2,346
default|BBBBAA + stage commit|2,430.1|2,382|2,398|2,286|2,169|2,298|2,341
default|baseline + 시작 흩뜨림|2,430.1|2,417|2,417|2,377|2,200|2,283|2,325
default|C0 + 시작 흩뜨림|2,430.0|2,417|2,416|2,375|2,198|2,282|2,321
2000|baseline|2,002.5|1,914|1,942|1,886|1,785|1,982|2,001
2000|C0|2,002.3|1,920|1,935|1,886|1,778|1,981|2,001
2000|BBBBAA + stage commit|2,002.4|1,916|1,935|1,890|1,780|1,983|2,002
2000|baseline + 시작 흩뜨림|2,002.4|1,993|1,993|1,976|1,831|1,973|2,002
2000|C0 + 시작 흩뜨림|2,002.5|1,993|1,995|1,979|1,830|1,982|2,002
1850|baseline|1,852.3|1,805|1,818|1,764|1,714|1,846|1,852
1850|C0|1,852.5|1,808|1,817|1,766|1,707|1,843|1,850
1850|BBBBAA + stage commit|1,852.4|1,791|1,794|1,757|1,728|1,839|1,849
1850|baseline + 시작 흩뜨림|1,852.5|1,836|1,837|1,809|1,755|1,834|1,851
1850|C0 + 시작 흩뜨림|1,852.0|1,837|1,836|1,809|1,755|1,833|1,852
''')+'''
<ul>
<li><b>C0와 baseline은 같습니다.</b> 하락의 깊이와 모양이 세 조건 모두 ±10 MHz 안입니다. BBBBAA + stage commit도 같습니다.</li>
<li><b>시작 흩뜨림만 차이를 만듭니다.</b> 처음 40 µs의 하락이 거의 없어지고 가장 깊은 지점도 얕아집니다(2000에서 1,785 → 1,831 MHz, default에서 2,177 → 2,200 MHz).</li>
<li><b>클럭 고정 자체의 효과가 가장 큽니다.</b> 하락폭이 default에서 약 250 MHz, 2000에서 약 220 MHz, 1850에서 약 140 MHz, 1590에서 약 60 MHz입니다.</li>
<li>default에서는 정상 구간에서도 클럭이 2,300 ~ 2,410 MHz 사이를 움직입니다(전력 한계 동작).</li>
</ul>
<h3>NVML 전력 (참고용, spike 근거 아님)</h3>
'''+T('조건|baseline 평균 / 최대|C0 평균 / 최대|baseline + 시작 흩뜨림', '''
default|498 / 612 W|521 / 614 W|527 / 617 W
2000|393 / 466 W|408 / 468 W|411 / 478 W
1850|353 / 424 W|353 / 407 W|360 / 415 W
''')+'''
<h2>평탄화 window의 한계</h2>
<h3>SM 내부 arithmetic intensity는 고정</h3>
<ul>
<li>k-block 하나에서 연산은 2 x 128 x 256 x 32 = 2.10 MFLOP, load는 (128 + 256) x 32 x 2 = 24,576 B입니다.</li>
<li>비율은 m·n / (m + n) = 85.3 FLOP/B이고, M, N, K(sequence length, batch size)가 들어가지 않습니다. tile 모양만으로 정해집니다.</li>
<li>CTA가 188개 이상이면(M·N이 약 616만 원소 이상, 예: 8192 x 752) 모든 SM이 이 고정 속도로 돕니다. 더 키워도 SM 하나가 보는 상황은 같고 길이만 늘어납니다.</li>
</ul>
<h3>미리 올릴 수 있는 양은 SMEM이 정함</h3>
<ul>
<li>SMEM은 SM당 102,400 B(CTA당 최대 101,376 B)이고 stage 하나가 24,576 B라서 4 stage(98,304 B)가 한계입니다. 5번째는 들어가지 않습니다.</li>
<li>한 stage의 load가 떠 있을 수 있는 시간은 최대 3 k-block입니다(자리가 비는 시점부터 그 데이터가 쓰이기 전까지).</li>
<li>이 여유는 load의 지연과 흔들림을 흡수할 뿐 평균 속도를 낮추지 못합니다. k-block마다 24,576 B는 반드시 들어와야 합니다.</li>
</ul>
<h3>얼마나 느리게 할 수 있는가</h3>
'''+T('조건|k-block|SM당 필요한 평균 load 속도|L2가 줄 수 있는 속도 (188 SM 동시)|느리게 할 수 있는 배수', '''
default (약 2270 MHz)|0.91 µs|27.0 GB/s|39.4 GB/s|1.46
2000 고정|1.03 µs|23.8 GB/s|35.0 GB/s|1.47
1850 고정|1.12 µs|22.0 GB/s|32.5 GB/s|1.48
''')+'''
<ul>
<li>배수는 클럭과 무관하게 약 1.46입니다. L2 load가 1 stage에 약 1,425 cycle, k-block이 2,064.5 cycle이라 load는 이미 k-block의 69%를 쓰고 있습니다.</li>
<li>이 배수를 넘겨 느리게 하면(예: G2S를 2배로 늦추는 bank conflict) load가 k-block 안에 끝나지 않아 tensor core가 기다립니다. 그러면 평탄화가 아니라 연산 자체를 줄이는 것이 됩니다.</li>
<li>가장 평탄한 한계는 "한 stage를 3 k-block에 걸쳐 올리고 3개 stage가 겹쳐 떠 있는" 상태이고, 이때 순간 속도가 평균과 같아집니다(default에서 SM당 27 GB/s 일정).</li>
</ul>
<h3>지금 어디까지 와 있는가</h3>
'''+T('설정|k-block 내 착지 봉우리 ÷ 평균', '''
baseline|약 4.2
C0|약 1.24
이론적 한계|1.0
''')+'''
<h3>L2를 넘으면</h3>
<ul>
<li>L2는 134 MB이고, 측정상 원본이 111 MB까지는 L2 속도, 148 MB부터 느려지고 222 MB 이상은 DRAM 속도(SM당 8.2 GB/s)입니다.</li>
<li>DRAM 속도는 default 필요량 27 GB/s의 30%라서, miss 비율이 30%를 넘는 구간에서는 평탄화 이전에 load가 모자랍니다.</li>
<li>A + B 크기: O-proj 40 MB, down 160 MB, up+gate 96 MB, LM head 533 MB.</li>
</ul>
<h2>의견</h2>
<ul>
<li>정상 구간에서는 tensor core가 쉬지 않고 돌고 load도 거의 평탄하므로, µs 단위에서 더 평탄하게 만들 대상이 별로 없습니다. load를 다듬는 방향(분할, bank conflict)으로는 default에서 spike를 더 줄이기 어렵다고 봅니다.</li>
<li>전력이 크게 변하는 곳은 전환 구간입니다: 커널 시작과 끝, wave 0처럼 SM이 정렬된 구간, CTA 경계(연산이 멈추고 C를 쓰는 구간), 커널 사이의 공백.</li>
<li>spike 관련 지표(시작 직후 클럭 하락)를 실제로 바꾼 것은 시작 흩뜨림과 클럭 고정뿐입니다.</li>
<li>load가 전체 전력에서 차지하는 비중은 재지 않았습니다. 이것과 k-block 주기 성분은 오실로스코프로 확인할 항목입니다(9장).</li>
</ul>
''')

page('scope_plan.html', '''
<p class="lead">오실로스코프(1 µs 간격으로 2초, 0.5 µs 간격으로 1초)를 장착한 뒤 할 실험 목록입니다. 커널은 0.2 ~ 10.8 ms라 어느 설정으로도 충분히 들어가지만, default 클럭의 k-block 주기(0.91 µs)는 0.5 µs 샘플링으로도 직접 보기 어렵습니다.</p>
<h2>커널 1회 실행 시간 (baseline, 측정한 TFLOPS 중앙값에서 계산)</h2>
'''+T('shape|default|2000 고정|1850 고정|CTA 수 / wave 수', '''
O-proj|0.199 ms|0.223 ms|0.241 ms|512 / 2.7
down|0.745 ms|0.823 ms|0.888 ms|512 / 2.7
up+gate|1.327 ms|1.577 ms|1.704 ms|4,096 / 21.8
LM head|10.77 ms|12.05 ms|13.07 ms|32,064 / 170.6
''')+'''
<p class="mut">default의 O-proj와 down은 클럭이 두 상태로 갈려 0.188 ~ 0.199 ms, 0.700 ~ 0.745 ms 범위입니다. 다른 설정은 baseline과 2% 이내로 같습니다(②만 LM head에서 최대 8% 더 깁니다).</p>
<h2>스코프 window에 들어가는 양 (default)</h2>
'''+T('shape|커널당 샘플 수 (1 µs / 0.5 µs)|연속 실행 횟수 상한 (2초 / 1초)', '''
O-proj|199 / 398|약 10,000 / 5,000
down|745 / 1,490|약 2,700 / 1,340
up+gate|1,327 / 2,654|약 1,500 / 750
LM head|10,770 / 21,540|약 185 / 93
''')+'''
<h2>관측 가능한 대역</h2>
'''+T('현상|시간|주파수|1 µs / 0.5 µs 샘플링으로 관측', '''
k-block 안의 조각 발행 (C0, 3분할)|0.30 µs|3.3 MHz|불가
k-block 주기, default|0.91 µs|1.10 MHz|불가 (주기당 2샘플 미만)
k-block 주기, 1850 / 1590 고정|1.12 / 1.30 µs|0.90 / 0.77 MHz|0.5 µs에서 간신히 가능
DRAM load 몰림 (1 stage)|3.0 µs|0.33 MHz|가능
시작 직후 클럭 하락 구간|160 µs|–|가능 (160 / 320 샘플)
wave (CTA 하나, up+gate)|73 µs|13.7 kHz|가능
커널 전체 (up+gate)|1.3 ms|–|가능
''')+'''
<h2>준비: 스코프와 커널의 시각 맞추기</h2>
<ul>
<li>GPU에서 trigger 신호를 낼 수 없으므로 커널 시작의 전류 상승 edge로 trigger합니다.</li>
<li>실행 사이에 쉬는 시간을 둔 단독 실행(<code>--freq-trace</code>, <code>--idle-ms</code>)을 쓰면 edge가 분명합니다. 50 ms씩 쉬면 2초 window에 약 40회가 들어갑니다.</li>
<li>같은 실행에서 CTA 시작과 끝 시각(phase code 4)과 SM 클럭 trace를 같이 저장해 파형의 시간축을 wave와 CTA 경계에 겹칩니다.</li>
<li>측정 지점에 따라 보이는 대역이 다릅니다. 12V 입력 쪽은 VRM이 걸러서 수백 kHz 이상이 약해지므로, k-block 주기를 보려면 코어 전압 쪽을 재야 합니다.</li>
<li>O-proj는 커널 전체가 0.2 ms라 거의 전부가 시작 하락 구간과 겹칩니다. 정상 구간은 up+gate나 LM head로 봅니다.</li>
</ul>
<h2>실험 목록</h2>
<h3>A. 기준선: 무엇이 spike인지 확인</h3>
'''+T('번호|실험|설정|읽을 것', '''
A1|단독 실행의 전체 파형|baseline, 4개 shape, default|시작 상승의 기울기와 overshoot, 정상 구간 ripple, 끝의 하강. 이후 모든 실험의 기준
A2|클럭 하락과 전압·전류의 대응|up+gate, default와 고정 3종|시작 후 160 µs의 클럭 하락이 전압 droop과 같은 시각인지. di/dt 가설의 직접 확인
A3|정상 구간이 실제로 평탄한가|up+gate, LM head|wave 3 이후의 스펙트럼에서 k-block 주파수와 wave 주파수(13.7 kHz) 성분. default에서 안 보이면 1590 고정으로
A4|연속 실행 대 단독 실행|4개 shape, default|커널 사이 공백이 주기적 spike를 만드는지
''', left=(1,2,3))+'''
<h3>B. 지금까지의 가설 검증</h3>
'''+T('번호|실험|설정|읽을 것', '''
B5|wave 0의 SM 정렬|up+gate|wave 0(첫 73 µs)의 ripple이 이후 구간보다 큰지
B6|시작 흩뜨림|phase code 5, 지연 폭 2 / 8 / 16 / 33 µs|시작 상승 기울기와 droop 깊이가 줄어드는지
B7|분할 설정 대 baseline|C0, BBBBAA + stage commit|착지 봉우리는 4.2배 → 1.24배인데 전력 파형에 차이가 있는지
B8|load 유무|<code>--no-load</code> 대 정상|load가 전체 전력에서 차지하는 몫. B7 해석에 필요
B9|CTA 경계|up+gate, 초반 wave 대 후반 wave|연산이 멈추고 C를 쓰는 구간에서 전류가 꺼지는 크기
''', left=(1,2,3))+'''
<h3>C. bank conflict의 효과</h3>
'''+T('번호|실험|설정|읽을 것', '''
C10|G2S bank conflict 배수별 파형|<code>--k1 1, 2, 3, 4, 8</code>|1.46배를 넘겨 늦출 때 k-block 주기 ripple이 생기는지, 평균만 내려가는지
C11|G2S만 단독|<code>--mode g2s</code>, L2 원본과 DRAM 원본|188 SM이 동시에 load할 때의 전력. 걱정한 상황의 직접 측정
C12|MMA만 단독|mma_time 계열|tensor core만의 전력 수준과 상승 기울기
''', left=(1,2,3))+'''
<h3>D. 메모리 상태와 클럭</h3>
'''+T('번호|실험|설정|읽을 것', '''
D13|DRAM 몰림 구간|LM head 대 up+gate|miss가 몰릴 때 전력이 내려가는지(tensor core 대기)
D14|직전 실행의 영향|<code>--pre 0, 1, 7</code>|L2 상태에 따라 초반 wave 파형이 달라지는지
D15|default의 전력 한계 동작|sustain 실행|600 W 한계에서 클럭이 오갈 때의 주기와 진폭
D16|클럭 고정값별 비교|default, 2000, 1850, 1590|시작 overshoot과 droop의 변화 (진단용)
''', left=(1,2,3))+'''
<h3>E. 다음 단계 후보 (아직 구현 안 됨)</h3>
'''+T('번호|실험|조건', '''
E17|단계적 시작과 끝: SM을 몇 개씩 순차로 켜고 끄기|B6이 효과가 있으면 진행
E18|커널 사이 공백 채우기: 연속 실행에서 전류가 0으로 떨어지지 않게|A4에서 공백이 spike로 확인되면 진행
''', left=(1,2))+'''
<h2>권장 순서</h2>
<p>A1 → A2 → B6 → B7, B8 → C11, C12 → C10. A1과 A2로 spike가 전환 구간에서 오는지 정상 구간에서 오는지가 갈리고, 그 결과에 따라 B와 C 중 어느 쪽이 의미 있는지 정해집니다.</p>
<h2>스코프 없이 더 할 수 있는 실험</h2>
<ul>
<li>CTA 끝의 고정 약 300 cycle과 k-block당 7.6 cycle의 출처 찾기(<code>--no-load</code>에서 조각 발행과 S2R 분산을 하나씩 끄기).</li>
<li>시작 흩뜨림의 지연 폭 줄이기(2 ~ 8 µs).</li>
<li>1590 MHz에서 전체 측정.</li>
<li>직전에 다른 커널을 돌린 뒤 초반 wave 지연이 남는지 확인.</li>
<li>wave별 분석과 원인 분리 실험을 1850과 default에서 반복.</li>
<li>"A last + B first + C first" 조합 측정(기대는 낮음).</li>
</ul>
''')

R='/workspace/kernels/throttle_gemm/results'
files=[('clock_lock_2000_2026-12-09.txt','클럭 2000 MHz 고정: cycle 수, TFLOPS, 착지 분포'),('clock_lock_1850_2026-12-09.txt','클럭 1850 MHz 고정과 고정 유지 여부'),
('upgate_loss_split_2026-12-09.txt','up+gate 손실 분해와 wave별 분석'),('wave_slowdown_cause_2026-12-09.txt','초반 wave 지연의 원인 분리'),
('reuse_count_2026-12-09.txt','A, B, C 재사용 횟수와 간격'),('c_evict_2026-12-09.txt','C store eviction hint'),('bfirst_aprefetch_2026-12-09.txt','B first 순서와 A prefetch'),
('stage_commit_2026-12-09.txt','stage commit'),('evict_ab_2026-12-09.txt','A, B cp.async eviction hint (default 클럭 착지 분포 포함)'),
('g2s_time_2026-12-09.txt','G2S 단독 시간 (default 클럭)'),('breakdown_time_2026-12-09.txt','MMA / S2R 시간'),('mma_time_2026-12-09.txt','mma 시간')]
b='<p class="lead">이 보고서의 수치가 나온 결과 파일 전문입니다. 제목을 누르면 열립니다. 파일은 <code>results/</code>에 있습니다.</p>'
for f,d in files:
    b+=f'<details><summary>{f} — {d}</summary><pre>{raw(os.path.join(R,f))}</pre></details>'
b+='<p class="mut">2026-12-07, 2026-12-08 날짜의 결과 폴더와 파일(final_2026-12-08, freq_2026-12-08, sm_stagger, sustain 등)은 이 보고서의 범위가 아니라 싣지 않았습니다.</p>'
page('raw.html', b)
