import fig_cycles as FC
from lib import *
page('index.html', '''
<p class="lead">BF16 GEMM 커널(CUTLASS multistage 기반, tile 128x256x32, 4 stage)에서 global→shared load(G2S)를 나눠 발행하는 설정들을 비교하고, 손실의 출처와 전력 spike 관점의 한계를 정리한 보고서입니다. 범위는 2026-12-09 하루 동안의 실험이며, 그 이전 날짜의 결과 폴더는 다루지 않습니다.</p>
<h2>핵심 결론</h2>
<ul>
<li><b>load 분할(C0)은 load의 순간 봉우리를 평균의 약 4.2배에서 1.24배로 낮춥니다.</b> 이론적 한계는 1.0이라 load 쪽 평탄화는 거의 끝난 상태입니다.</li>
<li><b>성능 비용은 up+gate에서만 뚜렷합니다.</b> default 클럭에서 −1.65%, 2000 MHz 고정에서 −1.09%, 1850 MHz 고정에서 −0.40%이고, 나머지 shape은 ±0.3% 안입니다.</li>
<li><b>L2 우선순위 hint는 한 번도 이득이 없었습니다.</b> C evict_first는 영향이 없고, A prefetch evict_last는 −1.2 ~ −2.6%, A evict_first는 LM head에서 최대 −7.6%입니다.</li>
<li><b>BBBBAA 순서와 stage commit은 비용 없이 늦은 꼬리를 줄입니다.</b> 2000 MHz 고정 up+gate에서 C0보다 0.26%p 좋습니다.</li>
<li><b>클럭을 낮추면 DRAM load만 여유가 생깁니다.</b> 연산, S2R, L2 load는 cycle 수가 같고(클럭에 비례), DRAM load만 시간이 고정(stage당 약 3.0 µs)입니다.</li>
<li><b>up+gate 손실 1% 중 약 0.85%p는 초반 wave 현상과의 상호작용입니다.</b> 직전 실행이 L2에 남긴 내용과 188개 CTA의 동시 시작이 겹칠 때만 생기고, 둘 중 하나를 없애면 사라집니다.</li>
<li><b>클럭 고정은 정상 구간에서만 유지됩니다.</b> 커널 시작 후 약 160 µs 동안은 고정값보다 최대 9% 낮습니다. di/dt에 의한 것으로 보고 제거 대상에서 제외했습니다(측정에서는 빼지 않습니다).</li>
<li><b>SM 사이의 k-block 위상은 wave 0에서만 정렬됩니다.</b> 이후에는 저절로 흩어지므로, "모든 SM이 동시에 load하는 주기적 spike"는 첫 약 73 µs에만 해당합니다.</li>
<li><b>SM당 필요한 load 속도는 문제 크기와 무관하게 고정입니다</b>(default에서 27 GB/s). load를 느리게 할 수 있는 여유는 최대 약 1.46배입니다.</li>
</ul>
<h2>보고서 구성</h2>
'''+T('장|내용', '''
<a href="setup.html">1. 커널과 실험 도구</a>|커널 구성, shape, stagger 스위치, 추가한 측정 도구, 주의할 점
<a href="cycles.html">2. cycle 수와 시간 축</a>|mma, S2R, G2S의 cycle 수와 클럭별 변화, k-block window
<a href="landing.html">2-1. 설정별 load 도착 분포</a>|설정 17개 × 클럭 3개 × shape 4개의 도착 비율 곡선과 도착량 막대 (2026-12-10 재측정)
<a href="reuse_evict.html">3. 재사용 횟수와 L2 우선순위</a>|A, B, C의 재사용 횟수와 간격, eviction hint 실험 4종
<a href="order_commit.html">4. load 순서와 stage commit</a>|BBBBAA 순서, stage commit의 동작과 결과
<a href="clock_lock.html">5. 클럭 고정 실험</a>|base clock 스펙, 고정 유지 여부, default / 2000 / 1850의 TFLOPS와 착지
<a href="upgate_loss.html">6. up+gate 손실 분석</a>|load 유무 분리, CTA 구간별 분해, wave별 분해
<a href="wave_cause.html">7. 초반 wave 지연의 원인</a>|L2 상태 조작과 시작 흩뜨림으로 원인 분리
<a href="power.html">8. 전력 spike 관점</a>|SM 위상 정렬, 시작 직후 클럭 하락, arithmetic intensity와 평탄화 한계
<a href="scope_plan.html">9. 오실로스코프 실험 계획</a>|커널 실행 시간, 관측 가능한 대역, 실험 목록
<a href="raw.html">10. 원자료</a>|결과 텍스트 파일 전문
''', left=(1,))+'''
<h2>확인하지 못한 것</h2>
<ul>
<li>k-block 주기(약 1 MHz)의 전력 변동은 직접 재지 못했습니다. 정상 구간이 평탄하다는 것은 착지 분포와 SM 위상에서 나온 추론입니다.</li>
<li>초반 wave 지연에서 "밀려나는 C가 DRAM에 다시 쓰이며 load와 경합한다"는 기전은 추정입니다.</li>
<li>CTA 끝에서 드는 고정 약 300 cycle의 출처(어느 명령인지)는 찾지 못했습니다.</li>
<li>load를 끈 상태에서 C evict_first가 1.05% 빠른 이유는 분석하지 않았습니다.</li>
<li>hint를 붙인 <code>cp.async</code> 형식 자체의 비용을 hint 효과와 분리하는 대조 실험(evict_normal)은 하지 않았습니다.</li>
<li>"A evict_last + B evict_first + C evict_first" 조합은 빌드와 측정을 하지 않았습니다.</li>
<li>wave별 분석과 원인 분리 실험은 2000 MHz 고정에서만 했습니다. 1590 MHz는 클럭 유지 여부만 쟀습니다.</li>
<li>NVML 전력은 100 ms마다 갱신되고 약 25 ms 평균이라 spike 근거로 쓸 수 없습니다. 이 보고서에서는 참고 수치로만 적었습니다.</li>
</ul>
<div class="note">현재 GPU 0은 1850 MHz로 고정되어 있습니다. 해제는 <code>nvidia-smi -i 0 -rgc</code>입니다.</div>
''')

page('setup.html', '''
<p class="lead">모든 측정은 GPU 0(RTX PRO 6000 Blackwell Server Edition, SM 188개)에서 했고, C0 코드는 그대로 두고 새 실험은 N0 폴더에 넣었습니다.</p>
<h2>하드웨어</h2>
'''+T('항목|값', '''
GPU|NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120), GPU 0
SM 수|188
SMEM|SM당 102,400 B, CTA당 최대 101,376 B
L2 cache|134 MB (134,217,728 B)
메모리 대역폭|스펙 1,597 GB/s, 측정 약 1.54 TB/s (SM당 8.2 GB/s x 188)
최대 클럭|2,430 MHz (nvidia-smi 보고값)
전력 한계|600 W
''', left=(1,))+'''
<h2>커널 구성</h2>
'''+T('항목|값', '''
연산|C[M,N] = A[M,K] x B[N,K]<sup>T</sup>, BF16, beta = 0
tile|128 x 256 x 32 (M x N x K)
stage 수|4 (stage 하나 24,576 B, 합계 98,304 B, CTA SMEM 98,368 B)
warp 수|8 (256 thread), SM당 CTA 1개
k-block 하나의 연산|mma 64개 x 8 warp, 2,064.5 cycle
k-block 하나의 load|A 8,192 B + B 16,384 B = 24,576 B, thread당 cp.async 6개 (A 2, B 4)
''', left=(1,))+'''
<h2>shape</h2>
'''+T('이름|M, N, K|CTA 수|wave 수 (CTA ÷ 188)|CTA당 k-block', '''
O-proj|8192, 2048, 2048|512|2.7|64
down|8192, 2048, 8192|512|2.7|256
up+gate|8192, 16384, 2048|4,096|21.8|64
LM head|8192, 128256, 2048|32,064|170.6|64
''')+'''
<h2>설정 이름과 stagger 값</h2>
<p><code>--stagger</code>는 자릿수마다 뜻이 다른 숫자입니다. 아래 자리(…82003)가 C0이고, 위 자리는 N0에서 추가했습니다.</p>
'''+T('이름|--stagger|--c-evict|내용', '''
baseline|0|off|CUTLASS 그대로. stage 경계에서 cp.async 6개를 한 번에 발행
C0|82003|off|G2S 3분할(AA / BB / BB를 경계, +21 mma, +42 mma 시점에 발행) + S2R 분산
C0 + C first|82003|first|C0에 C store의 L2 evict_first
BBBBAA|10082003|off|조각 순서를 B, B, A로
BBBBAA + stage commit|50082003|off|위에 더해 조각 0을 발행하기 전에 commit
BBBBAA + A prefetch + C first|30082003|first|A의 cp.async 앞에 prefetch evict_last
① B last + C first|600082003|first|AABBBB 순서, B의 cp.async에 evict_last
② A first + C first|100082003|first|AABBBB 순서, A의 cp.async에 evict_first
''', left=(3,))+'''
<h3>자릿수별 뜻 (N0)</h3>
'''+T('자리|값|내용', '''
10<sup>5</sup>|1|착지(대역폭) trace: k-block당 1회 mbarrier를 조사해 조각별 착지 여부 기록
10<sup>6</sup>|1|phase trace: CTA 시작, k-block 16 끝, k-block 48 끝, main loop 끝을 clock64로 기록
10<sup>6</sup>|4|CTA 시작과 끝을 globaltimer(ns)로 기록. SM 사이 비교가 가능
10<sup>6</sup>|5|wave 0의 CTA만 0 ~ 65,535 tick(약 33 µs) 임의 지연 후 시작. 기록은 1과 같음
10<sup>7</sup> (비트)|1|조각 순서 B, B, A
10<sup>7</sup> (비트)|2|A의 cp.async 앞에 prefetch.global.L2::evict_last
10<sup>7</sup> (비트)|4|stage commit: stage 경계에서 commit을 조각 0 발행보다 먼저
10<sup>8</sup>|a + 3b|main loop cp.async의 L2 우선순위. a는 A, b는 B: 0 그대로, 1 evict_first, 2 evict_last
''', left=(2,))+'''
<h2>추가한 실행 옵션과 도구</h2>
'''+T('도구|내용', '''
<code>--c-evict off&#124;first&#124;last&#124;normal</code>|C store의 L2 우선순위 (N0 전용)
<code>--no-load</code>|main loop에서 cp.async를 내지 않음. 코드는 같고 메모리 통행만 없음. prologue load는 남음
<code>--pre N</code>|매 실행 직전의 L2 상태 조작(비트): 1 = 1 GiB 임시 버퍼 읽기, 4 = B 읽기, 2 = A 읽기. 이 옵션의 TFLOPS는 타이머에 읽기 커널이 포함되어 유효하지 않음
<code>--freq-trace N</code>|SM 하나에서 clock64와 globaltimer를 같이 찍어 실제 클럭을 측정
<code>scripts/bw_landing.py</code>|조각별 착지 분포, 50 / 90 / 99% 시점, 기한 시점 미착지 비율
<code>scripts/reuse_count.py</code>|A, B tile의 재사용 횟수와 간격
<code>scripts/l2_evict_test.cu</code>, <code>l2_prefetch_test.cu</code>|store hint와 prefetch가 L2에 실제로 작용하는지 확인
''', left=(1,))+'''
<h2>코드 위치</h2>
<ul>
<li>C0: <code>include/throttled/</code>, <code>src/kernel_cutlass.cu</code>, 실행 파일 <code>build/throttle_bench</code>. 이번 작업에서 수정하지 않았습니다.</li>
<li>N0: <code>include/N0/</code>, <code>src/kernel_n0.cu</code>, 실행 파일 <code>build_n0/n0_bench</code>.</li>
<li>빌드: <code>cmake -S . -B build_n0 -G Ninja -DCMAKE_CUDA_FLAGS=-DTG_ONLY=3</code> 후 <code>cmake --build build_n0 --target n0_bench -j2</code></li>
</ul>
<h2>주의할 점</h2>
<ul>
<li><b>ptxas(sm_120a) 문제:</b> hint를 붙인 cp.async는 SMEM 주소가 "레지스터 + uniform 레지스터" 형태로 나오면 illegal instruction으로 죽습니다. 주소를 <code>threadIdx.z</code>와 XOR해 한 레지스터에 담기게 해서 피했습니다.</li>
<li><b>L2 우선순위:</b> evict_first, evict_normal, evict_last, unchanged만 있습니다. "evict second"는 없습니다. prefetch는 evict_last와 evict_normal만 받습니다.</li>
<li><b>default 클럭의 잡음:</b> O-proj와 down은 실행마다 클럭이 두 상태(O-proj 345 / 365, down 369 / 393 TFLOPS)로 갈려 작은 차이를 가를 수 없습니다. 클럭을 고정하면 편차가 ±0.1 TFLOPS 수준이 됩니다.</li>
<li><b>clock64:</b> SM마다 따로 가는 값이라 SM 사이 시각 비교에는 쓸 수 없습니다. 그런 비교는 globaltimer로 했습니다.</li>
</ul>
''')

page('cycles.html', '''
<p class="lead">연산, S2R, L2에서 오는 load는 클럭을 바꿔도 cycle 수가 같습니다. DRAM에서 오는 load만 시간이 고정이라 클럭을 낮추면 cycle 수가 줄어듭니다.</p>
<h2>그림으로 보는 pipeline</h2>
'''+FC.FCSS+'''
<p>가로축은 stage 경계 P(i)부터의 cycle이고 세 그림의 축은 같습니다. 연산(mma 64개)이 k-block의 99%를 차지하고, S2R과 G2S는 그 위에 겹쳐 진행됩니다. ldmatrix 8개는 단독으로 257 cycle이지만 mma와 겹쳐 step당 9 ~ 21 cycle만 늘립니다.</p>
<h3>기존: baseline (k-block 2,064.5 cycle)</h3>
<p>cp.async 6개를 stage 경계에서 한 번에 발행하고, ldmatrix 8개를 각 MMA step 앞에 몰아서 실행합니다.</p>
'''+FC.fig1('base')+FC.fig2('base')+'''
<h3>적용하려는 방식: C0 (<code>--stagger 82003</code>, k-block 2,072.2 cycle)</h3>
<p>cp.async를 세 조각(A 2개 / B 2개 / B 2개)으로 나눠 k-block 안의 세 시점에 발행하고, ldmatrix를 mma 사이에 나눠 넣습니다.</p>
'''+FC.fig1('c0')+FC.fig2('c0')+'''
<div class="note">조각 0의 기한이 1 k-block인 것은 A라서가 아니라 조각 0이라서입니다. C0는 stage 경계에서 "조각 0 발행 → commit → wait" 순서라, 방금 발행한 조각 0이 이전 stage의 조각 1, 2와 같은 묶음에 들어가고 그 묶음은 다음 경계 P(i+1)에서 완료를 요구받습니다. 이 stage가 실제로 읽히는 것은 P(i+2)부터이므로 1 k-block은 필요보다 이른 기한입니다. BBBBAA(stage commit 없음)에서는 조각 0이 B라서 B 2개가 1 k-block 기한을 받고, A(조각 2)는 P(i+2)까지입니다.</div>

<h3>후보: BBBBAA + stage commit (<code>--stagger 50082003</code>, k-block 2,071.7 cycle)</h3>
<p>C0와 발행 시점은 같고, 조각 순서를 B / B / A로 바꾸고 commit을 발행 앞으로 옮겨 조각 0의 기한을 2 k-block으로 늘린 것입니다.</p>
'''+FC.fig1('commit')+FC.fig2('commit')+'''
<p class="mut">착지 시점과 발행 시점은 up+gate, 2000 MHz 고정의 trace 3회 평균입니다(해상도 ±1/32 k-block). 조각 1, 2의 기한은 측정한 발행 시점 기준이고, 4장의 1.67, 1.34는 mma 개수로 환산한 값입니다. baseline의 기한 위치는 코드의 <code>cp_async_wait&lt;kStages − 2&gt;</code> 기준입니다. 4 stage 그림은 순서를 보이는 개념도이며, "대기"와 "S2R → mma" 칸의 경계는 대략입니다.</p>
<h3>k-block window와 load 길이 비교</h3>
<p>L2에서 오는 load는 window 안에 들어가고, DRAM에서 오는 load는 2.7 ~ 3.3 k-block이 걸립니다.</p>
'''+FC.fig3()+'''
<h2>cycle 수: default, 2000 고정, 1850 고정</h2>
'''+T('항목|default (약 2270 MHz)|2000 고정|1850 고정', '''
mma 1개 (warp당, 8 warp)|32.0|32.0|32.0
MMA step (mma 32개)|1,024.7|1,024.7|1,024.7
S2R step (ldmatrix 8개)|256.6|256.6|256.6
S2R 후 MMA, 1 step|1,046.2|1,046.2|1,046.2
S2R을 MMA에 끼워넣기, 1 step|1,034.1|1,034.1|1,034.1
stage (끼워넣기 2회 + sync)|2,068.8|2,068.8|–
G2S stage 단독, 1 SM, drain|1,168.0|1,165.7|1,162.3
G2S stage 단독, 1 SM, pipeline|768.6|768.9|768.8
G2S stage 단독, 188 SM, L2에서 (18 ~ 111 MB)|1,425 ~ 1,427|1,393 ~ 1,397|1,388 ~ 1,390
G2S stage 단독, 188 SM, DRAM에서 (222 MB 이상)|6,860 ~ 6,930|5,965 ~ 6,015|5,518 ~ 5,560
mma 64 + ld 16 + G2S (L2)|2,118.0|2,117.8|–
mma 64 + ld 16 + G2S (DRAM)|6,848.3|5,995.8|–
GEMM k-block, baseline|2,064.5|2,064.5|2,064.5
GEMM k-block, C0|2,071.8 ~ 2,072.1|2,072.2 ~ 2,072.6|2,072.2 ~ 2,072.5
GEMM k-block, BBBBAA + stage commit|2,072.0|2,071.6 ~ 2,071.8|2,071.7
''')+'''
<p class="mut">"–"는 그 조건에서 따로 정리하지 않은 항목입니다. 1850에서 원본 148 MB일 때 G2S는 4,373 cycle(SM당 10.4 GB/s)로, L2와 DRAM의 중간입니다.</p>
<h2>load 속도 (188 SM 동시, SM당)</h2>
'''+T('원본|default|2000 고정|1850 고정|해석', '''
L2|39.4 GB/s|35.0 GB/s|32.5 GB/s|클럭에 비례 (GB/s ÷ MHz = 0.0174 ~ 0.0176)
DRAM|8.2 GB/s|8.2 GB/s|8.2 GB/s|클럭과 무관
1 SM 단독, L2 (pipeline)|–|63.7 GB/s|59.0 GB/s|경합이 없어도 클럭에 비례
''', left=(4,))+'''
<ul>
<li>L2 load는 "초당 몇 바이트"가 아니라 "cycle당 몇 바이트"로 정해집니다. L2와 SM 사이 경로가 SM과 같은 클럭으로 돈다고 추정합니다(비례 관계는 측정, 기전은 추정).</li>
<li>DRAM은 별도 클럭(메모리 12,481 MHz)이라 속도가 고정입니다.</li>
</ul>
<h2>k-block window와 load의 시간 축</h2>
'''+T('클럭 (MHz)|k-block window|L2 load 1 stage|DRAM load 1 stage (188 SM 동시)|SM당 필요 대역폭', '''
약 2270 (default)|0.91 µs|0.63 µs = 0.69 k-block|3.0 µs = 3.34 k-block|27.0 GB/s
2000|1.03 µs|0.70 µs = 0.68 k-block|3.0 µs = 2.90 k-block|23.8 GB/s
1850|1.12 µs|0.75 µs = 0.67 k-block|3.0 µs = 2.68 k-block|22.0 GB/s
1590 (환산)|1.30 µs|0.87 µs = 0.67 k-block|3.0 µs = 2.31 k-block|18.9 GB/s
''')+'''
<ul>
<li>1590 행은 측정이 아니라 2000과 1850의 측정값에서 환산한 것입니다.</li>
<li>L2 load는 어느 클럭에서도 window의 약 67 ~ 69%를 씁니다. 클럭을 낮춰도 L2 load를 더 퍼뜨릴 공간은 생기지 않습니다.</li>
<li>DRAM load는 클럭을 낮출수록 k-block 단위로 짧아집니다. 다만 base clock에서도 2.3 k-block이라 188 SM이 동시에 DRAM에서 읽으면 1 k-block 안에 끝나지 않습니다.</li>
<li>평균으로는 DRAM이 모자라지 않습니다. up+gate에서 DRAM에서 한 번은 읽어야 하는 양은 A + B 96 MB로 전체 load량 6,144 MB의 1.6%이고, DRAM이 감당하는 miss 비율은 default 약 30%, 2000에서 약 34%, 1590에서 약 43%입니다.</li>
<li>문제는 몰림입니다. 새 tile을 시작할 때처럼 miss가 한꺼번에 생기면 그 load는 2.3 ~ 3.3 k-block이 걸립니다.</li>
</ul>
''')
