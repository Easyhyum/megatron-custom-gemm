# scope_stagger: stagger 설정 4종의 전원 파형 비교 (오실로스코프)

처음 보는 사람이나 새 Claude 세션이 이 폴더만 읽고 실험을 이어갈 수 있게 쓴 문서다.
명령은 모두 `kernels/throttle_gemm/`에서 실행하는 것을 기준으로 적었다.

## 0. 현재 상태 (2026-12-10)

| 항목 | 상태 |
|---|---|
| GPU 쪽 실행 스크립트 (`run_all.sh`, `<config>/run.sh`) | 있음. 스코프 없이도 돌고 처리율 비교표를 낸다 |
| 오실로스코프 | **아직 연결 전** |
| 스코프 파형을 받아 오거나 분석하는 코드 | **없음. 일부러 만들지 않았다** (연결 뒤 probe 위치와 trigger가 정해지면 만든다) |
| probe 위치, trigger 레벨, 판정 기준 | 미정. 5절의 빈 칸을 측정하는 사람이 채운다 |

즉 지금 이 폴더가 하는 일은 "스코프가 잡기 좋은 형태로 커널을 실행시키는 것"까지다.
파형 저장은 스코프에서 손으로 한다.

## 1. 실험 목적

BF16 GEMM 커널(CUTLASS 기반, SM120, tile 128x256x32, 4 stages)에 넣은 load 분산이
**전원 파형의 spike를 실제로 줄이는지**를 오실로스코프로 직접 확인한다.

지금까지는 SM 클럭 trace와 NVML 전력으로만 판단했다. NVML은 100 ms마다 갱신되고 약 25 ms 구간의 평균이라
spike의 증거가 되지 못한다. 이 실험이 처음으로 전압/전류 파형을 직접 보는 측정이다.

프로젝트의 목표는 **default 클럭에서 전력 spike를 최소로 하는 것**이고, 허용하는 처리율 손실은 1 ~ 2 %다.

비교하는 조절 세 가지:

| 조절 | 하는 일 | 설정 |
|---|---|---|
| G2S 3분할 | k-block의 `cp.async`를 3등분해 k-block 전체에 고르게 발행 | `--stagger` 코드의 `2003` |
| S2R spread | 다음 MMA step의 `ldmatrix`를 현재 step의 `mma.sync` 사이에 분산 | `--stagger` 코드의 `80000` |
| SM stagger | 첫 wave의 CTA가 16 SM 묶음 단위로 시간차를 두고 main loop에 진입 | `--sm-stagger-us`, `--sm-stagger-group 16` |

`--stagger 82003` = S2R spread + G2S 3분할. `--stagger 0` = 원래 CUTLASS 순서.

## 2. 폴더

| 폴더 | 커널 (`--stagger`) | SM stagger | 용도 |
|---|---|---|---|
| `base/` | 0 | 끔 | **기준.** 모든 비교의 분모 |
| `g2s3_s2r/` | 82003 | 끔 | G2S/S2R 조절만의 효과 |
| `base_sm/` | 0 | 켬 | SM stagger만의 효과 |
| `g2s3_s2r_sm/` | 82003 | 켬 | 둘 다 |

SM stagger 주기(16 SM 묶음당): O-proj 0.10 us, down 0.20 us, up+gate 1.0 us, LM head 12 us.
손실 0.5 % 미만인 가장 큰 값으로 고른 것이다 (`results/sm_stagger_fine_2026-12-08.txt`).
바꾸려면 `base_sm/run.sh`와 `g2s3_s2r_sm/run.sh`의 `SM_US`를 **둘 다** 고친다.

| 파일 | 역할 |
|---|---|
| `run_all.sh` | 네 설정을 같은 인자로 차례로 돌리고 `summarize.py`를 부른다 |
| `<config>/run.sh` | 설정값(`STAGGER`, `SM_US`)만 정하고 `common.sh`를 부른다 |
| `common.sh` | 실제 실행. 연산과 테스트를 돌리고 로그를 남긴다 |
| `summarize.py` | 설정별 최신 로그를 읽어 기준 대비 표를 출력한다 |

연산(모양 M,N,K, M = 8192 토큰, Llama-3.2-1B, hidden 2048):
`oproj` 8192,2048,2048 / `down` 8192,2048,8192 / `upgate` 8192,16384,2048 / `lmhead` 8192,128256,2048 (vocab 128256은 가정).

## 3. 실행 전 확인

1. **컨테이너 안에서 실행한다.** CUTLASS는 `/opt/cutlass`, CUDA 13.2.
2. **bench 빌드** (병렬도는 4를 넘기지 않는다. 이 컨테이너는 `MAX_JOBS=2`):
   ```
   cmake -S . -B build -G Ninja && cmake --build build -j"${MAX_JOBS:-2}"
   ```
   `build/throttle_bench`가 이미 있으면 생략한다. 다른 바이너리를 쓰려면 `BENCH=<경로>`.
3. **GPU가 비어 있는지 확인한다.** 다른 프로세스가 같은 GPU를 쓰면 수치도 파형도 못 쓰게 된다.
   ```
   nvidia-smi --query-compute-apps=pid,used_memory --format=csv     # 비어 있어야 한다
   nvidia-smi --query-gpu=utilization.gpu,power.draw --format=csv   # 0 %, 약 35 W
   ```
   2026-12-09에 다른 세션의 `throttle_bench`와 겹쳐 O-proj burst가 365 → 150~300 TFLOPS로 흔들린 적이 있다.
   전원 파형을 볼 때는 팬과 전원을 같이 쓰는 옆 GPU도 비어 있어야 한다.
4. **GPU 클럭이 default인지 확인한다.** 이 실험의 기준은 default 클럭이다.
   ```
   nvidia-smi --query-gpu=clocks.sm --format=csv    # 유휴 시 약 2,290 또는 2,430 MHz면 default
   nvidia-smi -i 0 -rgc                             # 고정 해제 (default로 복귀)
   ```
   **2026-12-10 현재 GPU 0은 1850 MHz로 고정돼 있다** (다른 세션의 클럭 고정 실험, `nvidia-smi -i 0 -lgc 1850,1850`).
   이 상태에서는 O-proj single이 약 279 TFLOPS로 나와 6절의 참고값(343.7)과 맞지 않는다.
   다른 세션이 아직 쓰는 중일 수 있으니 해제 전에 확인한다.
5. GPU 번호는 `GPU=<n>` (기본 0).

## 4. 실행

```
test/scope_stagger/run_all.sh                 # 네 설정 x 네 연산 x (single + burst), 끝나면 비교표. 약 35분
test/scope_stagger/run_all.sh upgate single   # 연산 하나, 테스트 하나 (스코프 측정의 기본 형태)
test/scope_stagger/base/run.sh upgate single  # 설정 하나만
RUNS=1000 IDLE_MS=200 test/scope_stagger/g2s3_s2r_sm/run.sh lmhead single
python3 test/scope_stagger/summarize.py       # 표만 다시 출력
```

인자: `[oproj|down|upgate|lmhead|all] [single|burst|freq|all]`. 테스트 `all`은 single + burst다 (`freq`는 따로 지정).

| 테스트 | 내용 | 환경 변수 (기본값) |
|---|---|---|
| `single` | `WARM_SEC`초 연속 워밍업 뒤 `RUNS`회 실행, 매 실행 전 `IDLE_MS` 대기 | `RUNS` 100, `IDLE_MS` 50, `WARM_SEC` 5 |
| `burst` | `BURST_SEC`초 연속 실행, 1초마다 TFLOPS/클럭/전력/온도 | `BURST_SEC` 80 |
| `freq` | `single`과 같은 방식으로 실행하면서 SM 하나에서 클럭을 기록 | `FREQ_DIR` `test/scope_stagger/freq_out` |

모든 테스트 앞에 cuBLAS 결과 비교(`check: PASS`)가 돌고, 뒤에 `PAUSE_SEC`(기본 10초)만큼 쉰다.
이 휴지가 스코프를 다시 arm하고 파형을 저장하는 시간이다. 모자라면 `PAUSE_SEC=60`처럼 늘린다.
터미널의 `[HH:MM:SS] START/END <op> <test>` 줄로 지금 어느 구간이 도는지 알 수 있다.

로그: `test/scope_stagger/<config>/logs/<timestamp>/<op>_<test>.log` (git에서 제외됨).

## 5. 오실로스코프 측정

### 5.1 장비와 기본 설정

- 장비: **Keysight DSOX1202A** (2채널).
- 기본 시간 분해능: **샘플 간격 약 20 ns (50 MSa/s)**.

이 문서는 "20 ns"를 **샘플 간격**으로 읽고 썼다. 만약 20 ns/div(화면 전체 200 ns)를 뜻한 것이라면
화면에 k-block 하나(0.91 us)도 다 들어가지 않으므로 아래 표는 맞지 않는다. 측정 전에 어느 쪽인지 확정한다.

이 스코프는 샘플 간격을 직접 정하지 않는다. time/div와 메모리 깊이에서 정해지므로, 화면의 `Sa/s` 표시로 확인한다.
아래는 장비 사양을 기억에 의존해 적은 것이라 **연결 후 실물에서 확인해야 한다**:
최대 2 GSa/s(두 채널을 같이 켜면 채널당 절반), 메모리 1 Mpts 또는 2 Mpts, 대역폭 70 MHz(옵션에 따라 100/200 MHz), 8 bit.

| 메모리 깊이 | 20 ns 간격일 때 한 번에 잡히는 길이 | 그때의 time/div (10칸) |
|---|---|---|
| 1 Mpts | 20 ms | 2 ms/div |
| 2 Mpts | 40 ms | 4 ms/div (가까운 단계는 5 ms/div) |

어느 쪽이든 가장 긴 커널(LM head 10.8 ms) 1회가 통째로 들어간다.

### 5.2 20 ns 간격에서 보이는 것

커널 1회 실행 시간은 baseline, default 클럭 기준이다 (`results/report_2026-12-09/scope_plan.html`).

| 현상 | 시간 | 20 ns 샘플 수 | 관측 |
|---|---|---|---|
| G2S 3분할의 조각 간격 | 0.30 us (3.3 MHz) | 15 | 가능 |
| k-block 주기 | 0.91 us (1.10 MHz) | 45 | 가능 |
| DRAM load가 몰린 stage | 3.0 us | 150 | 가능 |
| wave (CTA 하나, up+gate) | 73 us | 3,650 | 가능 |
| 시작 직후 클럭 하락 구간 | 160 us | 8,000 | 가능 |
| O-proj 커널 전체 | 0.199 ms | 9,950 | 가능 |
| down 커널 전체 | 0.745 ms | 37,250 | 가능 |
| up+gate 커널 전체 | 1.327 ms | 66,350 | 가능 |
| LM head 커널 전체 | 10.77 ms | 538,500 | 가능 (메모리의 절반 이상을 쓴다) |

시간 분해능은 충분하다. 실제로 보이느냐는 **probe 위치**가 정한다.
12 V 입력 쪽은 VRM이 걸러서 수백 kHz 이상이 약해진다. k-block 주기(1.1 MHz)와 조각 간격(3.3 MHz)을 보려면
코어 전압 쪽을 재야 한다. 8 bit라서 DC 위의 작은 ripple은 AC coupling으로 수직 범위를 좁혀야 보인다.

### 5.3 trigger

GPU에서 trigger 신호를 낼 수 없다. **커널 시작의 전류(또는 전압 droop) edge로 trigger한다.**

- `single` 테스트를 쓴다. 실행 사이에 50 ms를 쉬므로 edge가 분명하다.
- 20 ms window면 한 화면에 커널 1회만 들어간다 (50 ms 간격이므로).
- 100회가 약 5 ~ 6초에 지나간다. 스코프가 매 실행을 저장하지는 못하므로 Single 모드로 1회를 잡거나,
  `IDLE_MS`를 늘려 간격을 벌린다.
- 워밍업 5초(`WARM_SEC`) 동안은 연속 실행이므로 그 구간에서 trigger되지 않게 arm 시점을 맞춘다.

### 5.4 측정 순서 (제안)

1. `base` + `upgate` + `single`로 기준 파형을 잡는다. 시작 상승, 정상 구간 ripple, 끝의 하강을 본다.
2. 같은 연산을 `g2s3_s2r`, `base_sm`, `g2s3_s2r_sm`으로 바꿔 같은 스코프 설정으로 잡는다.
   `run_all.sh upgate single`이 이 순서를 한 번에 돌린다 (설정 사이에 `PAUSE_SEC` 휴지).
3. 나머지 연산(`oproj`, `down`, `lmhead`)으로 반복한다. O-proj는 0.2 ms라 거의 전부가 시작 하락 구간과 겹친다.
   정상 구간은 up+gate나 LM head로 본다.
4. `burst`로 연속 실행의 파형을 본다 (커널 사이 공백이 주기적 spike를 만드는지).

더 넓은 실험 목록(A1 ~ E18)은 `results/report_2026-12-09/scope_plan.html`에 있다. 그 문서는 1 us / 0.5 us 간격을
가정하고 쓴 것이라, k-block 주기를 "관측 불가"로 적은 부분은 20 ns 간격에서는 해당하지 않는다.

### 5.5 해석할 때 지킬 것

- **시작 후 약 160 us의 클럭 하락은 피할 수 없는 di/dt 응답이다.** 없애려 하지 않는다.
  그렇다고 측정 구간에서 빼지도 않는다. 파형 비교에 포함한다.
- NVML 전력값(로그의 `power=`)은 spike의 증거로 쓰지 않는다. 평균 전력 수준을 보는 참고값이다.
- 파형을 비교하기 전에 6절의 처리율 표에서 `check: PASS`와 `rel`을 먼저 확인한다.
  틀린 결과를 내거나 크게 느려진 설정은 파형이 좋아 보여도 의미가 없다.

### 5.6 측정자가 채울 것 (미정)

| 항목 | 값 |
|---|---|
| probe 위치 (12 V 입력 / 코어 전압 / 전류 shunt 등) | |
| probe 종류와 배율, coupling, 대역 제한 | |
| 채널 구성 (CH1, CH2) | |
| time/div, 실제 `Sa/s`, 메모리 깊이 | |
| trigger 소스, 레벨, 기울기, holdoff | |
| 파형 저장 방식 (USB 메모리의 CSV / 화면 캡처)과 파일 이름 규칙 | |
| 판정에 쓸 값 (시작 overshoot, droop 깊이, 정상 구간 ripple p-p, 1.1 MHz 성분 등) | |

파형 파일은 `test/scope_stagger/scope_out/<op>_<config>_<번호>.csv`처럼 설정 이름을 로그와 맞춰 두면
나중에 분석 코드를 붙이기 쉽다 (제안일 뿐, 폴더는 아직 없다).

## 6. 처리율 평가 (스코프 없이 가능)

`python3 test/scope_stagger/summarize.py`가 연산별로 네 설정을 한 줄씩 출력한다. `rel` = 그 값 / 같은 연산의 `base` 값.
`run_all.sh`는 끝에서 이 표를 자동으로 출력한다.

```
python3 test/scope_stagger/summarize.py                             # 설정별 최신 로그
python3 test/scope_stagger/summarize.py base=<로그 폴더> g2s3_s2r=<로그 폴더>   # 로그 폴더 지정
```

읽는 순서:

1. **`check`가 전부 `PASS`인가.** 아니면 그 설정은 결과가 틀린 것이므로 처리율은 의미가 없다.
2. **single의 `rel(median)`**: 격리된 1회 실행의 처리율 손실.
3. **burst의 `rel(sat)`**: 전력 한도(600 W)에 닿아 클럭이 내려간 포화 구간(마지막 1/4)의 손실.
   `rel(avg)`는 예열 구간을 포함한 전체 평균이다.
4. burst의 `thr`가 `0x0`이 아니면 드라이버가 throttle을 건 것이므로 그 실행은 따로 본다.

판단 기준:

- **재실행 편차가 약 ±1 %다.** 같은 설정을 다시 돌려 down single이 1.000 → 1.011로 나온 적이 있다
  (`results/final_2026-12-08/summary.txt`). 1 % 안쪽 차이는 차이로 보지 않는다.
- 확신이 필요하면 `base`를 앞뒤로 한 번씩 더 돌려 편차를 직접 본다.
- single은 실행 직전 클럭(`clk`)이 설정 간에 같은지 본다. idle 클럭에 두 상태(약 2,290 / 2,430 MHz)가 있어서,
  상태가 다르면 처리율도 그만큼 다르다.

참고값(2026-12-08, GPU 0, `results/final_2026-12-08/summary.txt`), base 대비:

| 연산 | base single median (TFLOPS) | g2s3_s2r single / burst sat | g2s3_s2r_sm single / burst sat |
|---|---|---|---|
| oproj | 343.7 | 1.019 / 0.997 | 1.016 / 0.993 |
| down | 380.0 | 1.000 / 0.998 | 0.999 / 0.996 |
| upgate | 406.0 | 0.990 / 0.986 | 0.992 / 0.995 |
| lmhead | 417.9 | 0.999 / 0.995 | 0.996 / 0.993 |

새 측정이 이 표와 1 % 넘게 어긋나면 먼저 3절의 GPU 점유를 의심한다.

## 7. 클럭 trace (freq, 스코프 파형과 겹쳐 볼 때)

커널 시작 직후 SM 클럭이 얼마나 내려가는지 GPU 안에서 기록한다. 스코프 파형의 시간축과 맞춰 보는 용도다.

```
test/scope_stagger/run_all.sh all freq                          # freq_out/ft_<op>_<config>.bin 16개
python3 scripts/ft_analyze.py test/scope_stagger/freq_out       # summary.txt, representative_mhz.csv, freq_<op>.png
```

`ft_analyze.py`는 네 연산 x 네 설정의 파일 16개가 모두 있어야 돈다. 참고값은 `results/freq_2026-12-08/summary.txt`.
그때는 G2S/S2R 조절이 클럭 하락폭을 바꾸지 못했고(oproj 251 → 256 MHz), LM head에서 SM stagger만 279 → 103 MHz로 줄였다.

`freq` 테스트는 **아직 실제로 돌려 보지 못했다.** bench의 `--freq-trace` 자체는 12/08 결과를 만든 기능이다.
`run_all.sh`는 2026-12-10에 `oproj single`(20회, 1850 MHz 고정 상태)로 네 설정이 모두 `check: PASS`와 비교표까지
나오는 것을 확인했다. `burst`와 네 연산 전체는 이 폴더에서 돌려 보지 않았다.

## 8. 설정을 바꾸거나 새로 만들 때

- 새 설정은 `test/scope_stagger/<이름>/run.sh`를 기존 것처럼 만든다 (`STAGGER`, `SM_US`, `source ../common.sh`).
  `summarize.py`는 `logs/`가 있는 폴더를 자동으로 찾는다. `run_all.sh`에 넣으려면 그 안의 목록에 이름을 추가한다.
- 이 폴더는 C0(`include/throttled/`, `build/throttle_bench`)만 다룬다. 이후 후보 커널(`include/N0/`, `build_n0/n0_bench`)을
  재려면 `BENCH=`로 바이너리를 바꾸되, 인자가 다를 수 있으니 `--help`로 먼저 확인한다.
- `--stagger` 코드의 전체 뜻은 `include/throttled/mma_multistage_throttled.h`의 `kTgMode` 주석에 있다.
- 다른 종류의 실험은 `test/<test 이름>/`으로 폴더를 새로 만들고 그 안에 `run_all.sh`와 `README.md`를 둔다.

## 9. 관련 자료

| 위치 | 내용 |
|---|---|
| `results/report_2026-12-09/scope_plan.html` | 스코프 실험 전체 목록 (A1 ~ E18) |
| `results/final_2026-12-08/` | 네 설정의 single/burst 로그와 요약 |
| `results/freq_2026-12-08/` | 클럭 trace, 요약, 그림 |
| `results/sm_stagger_sweep_2026-12-08.txt`, `sm_stagger_fine_2026-12-08.txt` | SM stagger 주기 탐색 |
| `results/g2s_time_2026-12-09.txt`, `breakdown_time_2026-12-09.txt` | 구간별(G2S/S2R/MMA) 단독 비용 |
| `include/throttled/original/` | 원본 CUTLASS 파일과 fork의 diff |
| `git -c safe.directory=/workspace -C /workspace show HEAD:docs/HANDOFF_throttled_gemm.md` | 프로젝트 전체 설계 문서 (커밋에만 있다) |
