# Handoff: 메모리 로딩 배율 조절 GEMM 커널 (SM120, BF16)

작성일 2026-12-04 (같은 날 3단계 추가). 이 문서 하나로 작업을 이어받을 수 있게 썼다. 두 단계로 구성된다.

1. **Profile**: 각 로딩 구간의 실제 시간과 최대 대역폭을 재서, 쓸 수 있는 배율 범위를 구한다.
2. **구현**: 배율을 인자로 받아 실행하는 BF16 GEMM 커널을 만든다.

1단계의 측정값이 2단계의 허용 배율을 정한다. 반드시 이 순서로 진행한다.

3단계(weight 사전 shuffle)는 선택 작업이다. 1단계 결과가 7절의 도입 조건에 해당할 때만 진행한다.

## 1. 목표

compute-bound인 학습 GEMM에서 MMA 처리율은 유지하고, 메모리 로딩 두 구간의 순간 대역폭을 bank conflict로 낮춘다.

- 구간 1 (G2S): global/L2 → SMEM, `cp.async`
- 구간 2 (S2R): SMEM → 레지스터, `ldmatrix`
- 배율 k1(구간 1), k2(구간 2)는 "conflict 없을 때 대비 wavefront가 몇 배인가"로 정의한다.
- 기본 운용은 k1 = 2 × k2 이다.

## 2. 환경과 제약

| 항목 | 값 |
|---|---|
| GPU | RTX PRO 6000 Blackwell Server Edition, SM120, 96GB, 600W |
| 호스트 | Driver 595.99.02 (CUDA 13.2), Docker 29.2.1, NVIDIA Container Toolkit 1.19.1 |
| 이미지 | `easyhyum/megatron-custom-gemm` (`nvcr.io/nvidia/pytorch:26.04-py3` 기반, CUTLASS는 `/opt/cutlass`) |
| repo | `megatron-custom-gemm` (`scripts/build.sh`, `scripts/run.sh`, `kernels/`) |
| 대상 arch | `-gencode=arch=compute_120a,code=sm_120a` |

**반드시 지킬 것**

- 빌드와 컴파일 병렬도는 항상 4 이하다 (`MAX_JOBS=4`, `make -j4`, `cmake --build . -j4`).
- GPU 번호는 인자로 받는다. 실행 전에 `nvidia-smi`로 그 GPU가 비어 있는지 확인한다. 2026-12-03에는 1번과 3번이 다른 작업에 쓰이고 있었다.
- 전력을 잴 때는 팬을 같이 쓰는 옆 GPU도 비어 있어야 한다.
- SM120은 warp-level `mma.sync`를 쓴다. `tcgen05`와 TMEM은 쓰지 않는다.
- 구간 1은 TMA가 아니라 `cp.async`로 구현한다. TMA는 store conflict를 조절할 수 없다.

## 3. 커널 구성

| 항목 | 값 | 비고 |
|---|---|---|
| 데이터 형식 | A, B는 BF16, 누적은 FP32, 출력은 BF16 | |
| MMA 명령 | `mma.sync` m16n8k16 | |
| thread block tile | 128 × 256 × 32 (M × N × K) | 128 × 128 × 32도 인자로 선택 가능하게 |
| warp | 8개 (2 × 4), warp tile 64 × 64 | C가 스레드당 레지스터 128개 |
| pipeline | 4단 | stage당 SMEM 24KB, 합계 96KB. SM120 한도 101,376B |
| SMEM 행 | 128B = 16B 자리 8개 | swizzle 단위 |

operand 방향은 fwd(A row-major, B는 K 방향 연속)부터 구현한다. dgrad와 wgrad는 그다음이다.

조절은 main loop 안에만 넣는다. 타일 시작(pipeline 채우기)과 끝(C 쓰기)은 항상 최대 속도로 둔다.

## 4. 배율을 만드는 방법

두 배율은 서로 다른 자유도에 둔다. 읽는 쪽은 SMEM 레이아웃으로, 쓰는 쪽은 스레드 배정으로 정한다.

### 4.1 k2: swizzle 비트 수 (레이아웃)

| swizzle 비트 | k2 (예상) |
|---|---|
| 3 | 1 |
| 2 | 2 |
| 1 | 4 |

- k2 = 1.5는 k-block마다 3비트와 2비트를 번갈아 써서 만든다. pipeline 버퍼별로 레이아웃이 달라지므로, 쓰는 쪽과 읽는 쪽이 같은 버퍼에 같은 swizzle을 쓰도록 버퍼 인덱스로 swizzle을 고른다.
- 2비트가 정확히 2배인지는 예상값이다. 1단계에서 확인한다.

### 4.2 k1: `cp.async` 스레드 배정

`cp.async` 명령 하나는 스레드 32개가 16B chunk를 하나씩 복사한다. 32개 chunk를 물리적 자리 몇 개에 모으느냐로 배율이 정해진다.

| 32개 chunk의 묶음 | wavefront | k1 |
|---|---|---|
| 4개 행 × 8자리 | 4 | 1 |
| 8개 행 × 4자리 | 8 | 2 |
| 자리 3개에 12, 12, 8 | 12 | 3 |
| 16개 행 × 2자리 | 16 | 4 |
| 32개 행 × 1자리 | 32 | 8 |

- 레이아웃은 건드리지 않는다. 어느 스레드가 어느 chunk를 복사하는지만 바꾼다.
- swizzle이 걸려 있으면 물리 자리를 기준으로 고른다. 물리 자리 p를 원하면 r번째 행에서 논리 자리 `p XOR (r의 swizzle 비트)`를 복사한다.
- 보조 수단으로 warp divergence를 둔다 (`--g2s-method diverge`). 스레드를 k개 그룹으로 나눠 그룹별로 `cp.async`를 실행한다. 컴파일러가 분기를 없애지 않게 inline asm으로 쓴다. `ldmatrix`와 `mma.sync`에는 divergence를 쓰지 않는다.

### 4.3 허용 조합 (가정값, 1단계에서 교체)

SMEM 최대 대역폭을 SM당 256 GB/s로 가정하면 k-block 하나(1.05 µs)에 대해 다음이 성립해야 한다.

```
t_g2s × k1 + t_s2r × k2 ≤ t_kblock        (가정값: 0.096 × k1 + 0.256 × k2 ≤ 1.05, µs)
```

| k1 | k2 | bank 사용 | 판정 (가정 기준) |
|---|---|---|---|
| 2 | 1 | 43% | 가능 |
| 3 | 1.5 | 64% | 가능 |
| 4 | 2 | 85% | 한계 |
| 6 | 3 | 128% | 초과 |

`t_g2s`, `t_s2r`, `t_kblock`은 1단계의 측정값으로 바꾼다.

## 5. 1단계: Profile

### 5.1 만들 실행 파일: `throttle_bench`

모드 네 개를 하나의 실행 파일에 넣는다.

| `--mode` | 하는 일 | 얻는 값 |
|---|---|---|
| `g2s` | `cp.async` 복사만 반복 (MMA 없음) | SM당 G2S 최대 대역폭, k1별 시간 |
| `s2r` | `ldmatrix` load만 반복 (결과는 XOR로 모아 버리지 않게) | SM당 S2R 최대 대역폭, k2별 시간 |
| `mma` | 레지스터 값으로 `mma.sync`만 반복 | SM당 MMA 최대 처리율 |
| `gemm` | 전체 GEMM | 처리율, 구간별 시간 |

공통 인자:

```
--gpu N                 사용할 GPU (필수)
--mode g2s|s2r|mma|gemm
--mnk M,N,K             기본 8192,16384,2048
--tile 128x256x32       thread block tile
--stages 4
--k1 1|2|3|4|8          G2S 배율
--k2 1|1.5|2|4          S2R 배율
--g2s-method conflict|diverge
--iters 50  --warmup 5
--check                 cuBLAS 결과와 비교 (gemm 모드)
--csv out.csv           결과를 한 줄씩 추가
```

### 5.2 시간 측정

- **커널 전체 시간**: `cudaEvent`로 잰다. warmup 뒤 `--iters`번의 중앙값을 쓴다.
- **구간별 시간 (gemm 모드)**: 빌드 옵션 `-DTHROTTLE_TIMING=1`일 때만 켠다. 각 warp의 0번 스레드가 PTX `%clock64`를 읽어 G2S 발행, S2R, MMA 구간의 누적 cycle을 SM별로 더한다. 계측이 성능에 영향을 주므로 처리율 측정과는 따로 돌린다.
- **클럭 고정**: 측정 중 `nvidia-smi -i N -lgc <freq>`로 클럭을 고정한다. 끝나면 `-rgc`로 되돌린다. 고정한 값을 CSV에 적는다.
- **전력**: NVML로 10ms 간격(가능한 가장 짧은 간격)으로 읽어 평균과 최대를 CSV에 적는다. 커널을 2초 이상 반복해서 돌려 표본을 확보한다.

### 5.3 `ncu`로 볼 지표

지표 이름은 버전마다 다를 수 있다. `ncu --query-metrics`로 먼저 확인한다.

- `gpu__time_duration.sum`
- `sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed` (MMA 발행률)
- Source 페이지의 `L1 Wavefronts Shared`, `L1 Wavefronts Shared Ideal`, `L1 Wavefronts Shared Excessive` (명령별 실효 배율)
- `smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio`
- `smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio`
- `lts__t_sector_hit_rate.pct` (L2 hit 비율)
- `dram__bytes_read.sum`, `dram__throughput.avg.pct_of_peak_sustained_elapsed`

conflict 카운터(`l1tex__data_bank_conflicts_pipe_lsu_mem_shared*`)는 다른 중재 충돌도 함께 세므로 참고만 한다. `ldmatrix`는 수치가 이상하게 나오는 사례가 있어서 실행 시간을 1차 근거로 삼는다.

### 5.4 Profile 순서와 산출물

`scripts/profile.sh --gpu N`이 아래를 순서대로 돌리고 `results/profile_<날짜>.csv`와 `results/slack.json`을 남긴다.

1. `mma` 모드: SM당 MMA 최대 처리율 → `t_kblock`
2. `g2s` 모드, k1 = 1, 2, 3, 4, 8: 시간이 k1배로 늘어나는지, k1 = 1의 최대 대역폭 → `t_g2s`
3. `s2r` 모드, k2 = 1, 2, 4: 시간이 k2배로 늘어나는지, k2 = 1의 최대 대역폭 → `t_s2r`
4. `gemm` 모드, (k1, k2) = (1, 1): 기준 처리율, L2 hit 비율, 구간별 시간
5. `gemm` 모드, k2 = 1로 두고 k1만 올림: 처리율이 꺾이는 k1, `ldmatrix`의 excessive wavefront 증가량(쓰기와 읽기의 겹침)
6. `gemm` 모드, k1 = 1로 두고 k2만 올림: 처리율이 꺾이는 k2

`slack.json`에는 다음을 적는다.

```json
{"t_kblock_us": 0, "t_g2s_us": 0, "t_s2r_us": 0,
 "k1_solo_max": 0, "k2_solo_max": 0,
 "pairs_ok": [[2, 1], [3, 1.5]], "clock_mhz": 0, "tile": "128x256x32"}
```

`pairs_ok`는 기준 처리율의 97% 이상을 유지한 조합이다.

## 6. 2단계: 배율 조절 GEMM

### 6.1 실행

`throttle_bench --mode gemm`이 곧 구현체다. 배율은 인자로 받는다.

```
throttle_bench --gpu 2 --mode gemm --mnk 8192,16384,2048 --k1 4 --k2 2 --check --csv results/run.csv
```

- 배율은 커널 인자(런타임 값)로 넘긴다. k2는 레이아웃을 바꾸므로 swizzle 비트 수를 런타임 값으로 받는 주소 계산을 쓴다. 분기 비용이 크면 k2별로 템플릿 인스턴스를 만들고 호스트에서 고른다.
- `slack.json`이 있으면 읽어서, `pairs_ok`에 없는 조합에는 경고를 출력한다. 실행은 막지 않는다.
- `--check`는 cuBLAS BF16 결과와 최대 상대 오차를 비교한다. 1e-2를 넘으면 실패로 처리한다.

### 6.2 Sweep

`scripts/sweep.sh --gpu N`은 아래 조합을 돌려 `results/sweep_<날짜>.csv`를 남긴다.

- (k1, k2): (1, 1), (2, 1), (3, 1.5), (4, 2), (6, 3), (8, 1), (1, 2), (1, 4)
- GEMM 모양 (Llama-3.2-1B, T = 8192): QKV 8192 × 3072 × 2048, O-proj 8192 × 2048 × 2048, up+gate 8192 × 16384 × 2048, down 8192 × 2048 × 8192
- 열: 모양, tile, k1, k2, 시간, TFLOPS, 기준 대비 처리율, 평균 전력, 최대 전력, 실효 k1, 실효 k2, 클럭

### 6.3 Megatron 연결

`kernels/custom_gemm/csrc/gemm_sm120.cu`의 `launch_custom_gemm()`에서 이 커널을 부른다. 배율은 환경 변수 `CUSTOM_GEMM_K1`, `CUSTOM_GEMM_K2`로 받는다. 값이 없으면 (1, 1)이다. 이 연결은 sweep 결과가 나온 뒤에 한다.

## 7. 3단계 (선택): weight 사전 shuffle

### 7.1 도입 조건

1단계 결과가 아래 중 하나에 해당할 때만 진행한다.

- swizzle로 만든 k2가 2배, 4배로 깔끔하게 나오지 않거나, k2 = 3이 꼭 필요하다.
- k1을 올릴 때 global 쪽 coalescing 악화가 크다 (`dram__bytes_read`나 L2 트래픽이 기준 대비 10% 이상 증가).

### 7.2 얻는 것

| 효과 | 내용 |
|---|---|
| k2를 자유롭게 | weight를 스레드별 fragment 순서로 두면 `ldmatrix` 대신 스레드별 16B load로 읽는다. 임의의 k-way conflict와 divergence를 쓸 수 있고, k-block마다 swizzle을 바꾸는 구현이 필요 없다 |
| k1의 부작용 제거 | global에서 연속인 512B가 SMEM에서 같은 bank에 몰리도록 global 순서를 정한다. coalescing을 유지한 채 store conflict만 만든다 |

MMA 처리율과 AI는 변하지 않는다. 적용 대상은 B operand(weight)뿐이고, A operand(activation)는 `ldmatrix`와 swizzle을 그대로 쓴다. 두 operand의 배율이 다르므로 4.3의 식에는 바이트 가중 평균 배율을 넣는다.

input(activation)은 shuffle하지 않는다. 매 GEMM마다 재배치가 필요해서 GEMM 시간의 3~26%가 든다.

### 7.3 구조: GPU에 weight 두 벌

weight는 global batch 끝의 optimizer step에서만 바뀐다. 그때 두 배치를 한꺼번에 만든다.

| weight 사본 | 배치 | 쓰는 곳 |
|---|---|---|
| FP32 원본 | 표준 | optimizer, 체크포인트 |
| BF16 fwd용 | fwd fragment 순서 (B = Wᵀ, K = in) | fwd GEMM |
| BF16 bwd용 | dgrad fragment 순서 (B = W, K = out) | dgrad GEMM |

- **갱신 위치**: Megatron이 optimizer step 뒤에 FP32 원본을 BF16 모델 weight로 복사하는 단계 (`megatron/core/optimizer/optimizer.py` 926행의 `_copy_main_params_to_model_params`, distributed optimizer를 쓰면 `distrib_optimizer.py` 2709행의 같은 이름 함수). 줄 번호는 커밋 `2d7060f44` 기준이다.
- **gradient**: wgrad는 표준 배치의 FP32 `main_grad`에 그대로 누적한다. wgrad 커널과 체크포인트는 바꾸지 않는다.
- **추가 메모리**: 파라미터당 2바이트 (Llama-3.2-1B 기준 약 2.5GB).
- **추가 시간**: 스텝당 사본 하나를 더 쓰는 비용으로 약 2 ms (추정).
- **shuffle 커널**: 표준 배치 → fragment 순서 변환을 GPU 커널로 만든다. tile과 warp 구성(3절)이 바뀌면 순서도 바뀌므로, 순서 계산을 `smem_layout.hpp`와 같은 헤더에 둔다.

### 7.4 쓰지 않는 대안

| 대안 | 쓰지 않는 이유 |
|---|---|
| 한 벌만 두고 pipeline bubble에서 배치 전환 | 1F1B 정상 구간에서는 한 stage에서 fwd와 bwd가 번갈아 실행되어 두 배치가 동시에 필요하다. microbatch마다 두 번 전환(각 약 3.4 ms)해야 한다 |
| 호스트 DRAM에 bwd용을 두고 다시 load | 매 스텝 내려받기, CPU 재배치, 다시 올리기가 필요하다. PCIe 전송만 2.4GB에 50 ms 이상이다. GPU 메모리가 모자랄 때만 검토한다 |

bubble 구간은 GPU가 쉬어서 전력이 이미 낮다. 타일 시작 구간과 같은 이유로 배율 조절을 넣지 않는다.

### 7.5 추가 인자

```
--b-layout std|frag         B operand의 global 배치 (기본 std)
--s2r-method ldmatrix|thread   B operand를 읽는 방법 (frag일 때만 thread 가능)
--k2b 1|1.5|2|3|4           B operand의 S2R 배율 (thread일 때 임의 값)
```

`throttle_bench`는 `--b-layout frag`일 때 호스트에서 만든 B를 shuffle 커널로 변환한 뒤 실행한다. `--check`는 표준 배치 결과와 비교한다.

## 8. 파일 배치

```
kernels/throttle_gemm/
  CMakeLists.txt              sm_120a, CUTLASS include, 빌드는 -j4
  include/smem_layout.hpp     swizzle(비트 수) 주소 계산, 물리 자리 계산, fragment 순서
  include/g2s_assign.hpp      k1별 스레드 → chunk 배정
  src/kernel_gemm.cu          main loop, prologue, epilogue
  src/kernel_micro.cu         g2s, s2r, mma 모드
  src/kernel_shuffle.cu       (3단계) 표준 배치 → fragment 순서
  src/main.cpp                인자 처리, 측정, NVML, CSV
scripts/profile.sh
scripts/sweep.sh
results/                      .gitignore에 추가
```

## 9. 완료 기준

- [ ] `--check`가 (1, 1)과 (4, 2)에서 fwd 모양 네 개 모두 통과한다.
- [ ] `g2s` 모드에서 k1 = 1, 2, 4의 wavefront 비율이 Source 페이지 기준 1 : 2 : 4 (±10%)이다.
- [ ] `s2r` 모드에서 k2 = 1, 2의 실행 시간 비율이 측정되어 있다. 2배가 아니면 실제 값을 문서에 적는다.
- [ ] `slack.json`이 측정값으로 채워져 있다.
- [ ] sweep CSV에 처리율과 전력이 모든 조합에 대해 들어 있다.
- [ ] 모든 빌드 명령이 병렬도 4 이하다.
- [ ] (3단계를 진행한 경우) `--b-layout frag`에서 `--check`가 통과하고, `--k2b 3`의 실효 배율이 측정되어 있다.
- [ ] (3단계를 진행한 경우) Megatron에서 optimizer step 뒤 두 사본이 갱신되고, 몇 스텝의 loss가 표준 배치 실행과 일치한다.

## 10. 검증이 필요한 가정

아래는 실측 전의 추정이다. 1단계에서 확인하고, 틀리면 이 문서의 표를 고친다.

| 가정 | 확인 방법 |
|---|---|
| SMEM 최대 대역폭이 SM당 256 GB/s | `g2s`, `s2r` 모드의 k = 1 결과 |
| dense BF16 최대 500 TFLOPS, 실효 75% | `mma` 모드 |
| swizzle 2비트가 `ldmatrix` 2배 | `s2r` 모드 |
| `cp.async` store conflict가 실제로 복사를 늦춤 | `g2s` 모드. 비동기라 흡수될 가능성이 있음 |
| SM당 레지스터 총량 65,536개 | 128 × 256 tile이 SM당 CTA 1개로 올라가는지 |
| L2 hit 비율 약 94% | `gemm` 모드의 `lts__t_sector_hit_rate.pct` |
| weight 두 벌 갱신이 스텝당 약 2 ms | (3단계) optimizer step 전후 시간 측정 |
| `%clock64`를 SM120 디바이스 코드에서 읽을 수 있음 | 컴파일과 값 확인. 안 되면 구간별 시간은 모드별 실행 시간의 차이로 구한다 |

## 11. 알려진 위험

- **쓰기와 읽기의 겹침**: k1을 올리면 k2 = 1이어도 읽기가 느려진다. 5.4의 5번에서 크기를 잰다. 실효 비율이 2 : 1보다 좁아지면 k1을 한 단계 올려 맞춘다.
- **global 쪽 부작용**: 여러 행에서 chunk를 모으면 global 읽기의 coalescing이 나빠진다. `dram__bytes_read`와 L2 지표가 기준 대비 얼마나 변하는지 함께 적는다.
- **L2 miss 구간**: 커널 시작 직후처럼 miss가 몰리면 이미 메모리가 병목이라 배율의 효과가 다르게 나온다. 측정은 warmup 뒤의 정상 구간에서 한다.
- **레지스터 spill**: warp tile 64 × 64는 C만으로 스레드당 128개를 쓴다. `nvcc` 출력에서 스레드당 레지스터 수와 local memory 사용 여부를 확인한다.
- **weight 사본 불일치 (3단계)**: FP32 원본을 바꾸는 경로가 optimizer step 말고도 있으면(체크포인트 load, weight 초기화 등) 두 사본이 낡는다. 그 경로마다 갱신을 호출하고, 디버그 빌드에서는 fwd 전에 사본과 원본의 일치를 검사한다.
- **알려진 버전 문제**: CUTLASS v4.3.4와 CUDA 13.1 조합에서 79a 예제가 misaligned 에러로 죽은 적이 있다. 이미지의 CUDA(13.2.x)에서 쓰는 CUTLASS 태그를 고정하고 README에 적는다.
