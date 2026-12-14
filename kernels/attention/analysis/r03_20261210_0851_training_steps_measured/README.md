# r03 — 학습 forward / backward 단계별 cycle 실측

| 항목 | 내용 |
|---|---|
| 시각 | 2026-12-10 08:51 |
| 질문 | 각 단계에서 load(G2S, S2R)와 CUDA core / tensor core가 몇 cycle 쓰이고, 늘릴 여지는 얼마인가 (forward, backward 따로) |
| 상태 | **현재 기준값** (r01의 추정을 대체) |
| 조건 | B=4, S=8,192, 16 head, head dim 128, BF16, causal. GPU 0, 1,845 MHz 고정 |
| 근거 | 패키지 소스를 따로 빌드해 `clock64` 시각을 심은 추적 빌드 (`fa_trace/`) |

## 측정 방법과 한계

- 소스를 그대로 따로 빌드하면 패키지와 시간이 같습니다 (forward 4,243 / 4,242 µs, backward 9,970 / 9,989 µs). `--use_fast_math`가 있어야 일치합니다.
- 두 커널 모두 register 255개를 다 써서, 시각을 하나 심을 때마다 코드 생성이 바뀝니다. 시각 2개짜리 빌드도 0~11% 느려집니다.
- 그래서 가장 덜 느려진 빌드의 구간을 쓰고, 합이 계측 없는 주기와 같아지도록 맞췄습니다. **단계별 값은 ±5%, softmax 내부는 ±10%** 입니다.
- tensor core 시간은 `mma` 개수 × 4.0 cycle([r02](../r02_20261210_0825_spread_and_interleave/README.md))로 구하고, S2R은 GEMM 구간에서 그것을 뺀 값입니다.
- load 도착 시간은 발행 직후 바로 기다리는 별도 빌드로 쟀습니다 (그동안 다른 일 없음).
- warp 0의 thread 0 기준, CTA의 처음·끝 4개 반복은 제외했습니다.

## FORWARD: 한 반복 5,090 cycle

| 순서 | 단계 | cycle | 종류 | 비고 |
|---|---|---|---|---|
| 1 | K 대기 | 24 | 대기 | |
| 2 | V[n] 발행 16,384 B | 130 | G2S | 도착 710 (p99 936) |
| 3 | `Q·Kᵀ` | 2,135 | TC 2,061 + S2R 약 75 | `mma` 512개 |
| 4 | V 대기 | 15 | 대기 | |
| 5 | K[n−1] 발행 16,384 B | 173 | G2S | 도착 680 (p99 979) |
| 6 | softmax | 470 | CUDA core | 최댓값+rescale 약 170, `exp2`+합 약 260, bf16 변환 약 40 |
| 7 | `P·V` | 2,100 | TC 2,061 + S2R 약 40 | `mma` 512개 |
| 8 | 반복 끝 처리 | 57 | CUDA core | |

| 종류 | cycle | 비중 |
|---|---|---|
| tensor core | 4,122 | 81% |
| CUDA core | 527 | 10% |
| G2S 발행 | 303 | 6% |
| S2R | 약 115 | 2% |
| 대기 | 39 | 1% |

tensor core가 쉬는 시간은 968 cycle입니다 (두 GEMM 사이 658 + 반복 경계 310).

### forward에서 늘릴 여지

| 대상 | 지금 | 가능 | 필요한 것 |
|---|---|---|---|
| V load 구간 | 2,135 | 2,790 | 대기 위치만 `P·V` 직전으로 옮김 (메모리 추가 없음) |
| V load 구간 | 2,135 | 5,090 | V 버퍼 하나 추가 (+16 KB) |
| K load 구간 | 2,640 | 5,090 | K 버퍼 하나 추가 (+16 KB, 여유 36 KB) |
| softmax | 470 연속 | 300을 `P·V` 안으로 | k-step 단위 섞기 ([r02](../r02_20261210_0825_spread_and_interleave/README.md)) |
| tensor core 쉬는 시간 | 968 | 약 670 | 위 섞기의 결과 |
| S2R, tensor core 자체 | – | 여지 없음 | |

![fwd](fwd_steps.png)

## BACKWARD: 한 반복 6,385 cycle

warp 0이 각 단계에 머무는 시간입니다. warp 8개가 barrier 사이에서 서로 어긋나므로 GEMM 하나가 540~1,850 cycle로 퍼져 보입니다.

| 순서 | 단계 | cycle | 종류 | 비고 |
|---|---|---|---|---|
| 1 | 대기 + D 읽기 (256 B) | 161 | 대기 38 + gmem 123 | |
| 2 | `S = Q·Kᵀ` | 1,054 | TC + S2R | |
| 3 | `P = exp2(S − LSE)` | 206 | CUDA core | |
| 4 | P → shared memory (8 KB) | 68 | CUDA core + R2S | |
| 5 | `dP = dO·Vᵀ` | 759 | TC + S2R | V는 register에 있음 |
| 6 | `dS = P ∘ (dP − D)` | 54 | CUDA core | |
| 7 | Q[m−1] 발행 16,384 B | 100 | G2S | 도착 489 (p90 813) |
| 8 | dS → shared memory + barrier | 89 | CUDA core + R2S | |
| 9 | `dV += Pᵀ·dO` | 1,074 | TC + S2R | |
| 10 | barrier + dO[m−1] 발행 | 367 | G2S | 도착 645 (p90 990) |
| 11 | `dQ = dS·K` | 924 | TC + S2R | |
| 12 | LSE[m−1] 읽기 (256 B) | 83 | gmem | |
| 13 | `atomicAdd` dQ 32,768 B | 575 | gmem 읽기 + 쓰기 | |
| 14 | `dK += dSᵀ·Q` | 794 | TC + S2R | |
| 15 | 반복 끝 처리 | 78 | | |

- tensor core 사용: `mma` 1,280개 × 4.0 = 5,104 cycle, SM 시간의 80%.
- warp 8개에서는 `ldmatrix`가 다른 warp의 `mma` 뒤에 숨어서 **S2R을 따로 분리할 수 없습니다.**

### backward에서 늘릴 여지

| 대상 | 지금 | 가능 | 필요한 것 |
|---|---|---|---|
| Q load 구간 | 4,020 | 6,385 | 발행을 반복 맨 앞으로 옮김 (메모리 추가 없음) |
| dO load 구간 | 2,490 | 6,385 | dO 버퍼 하나 추가 (+16 KB, 여유 20 KB) |
| `atomicAdd` dQ | 575 연속 | dK 구간 1,369에 걸쳐 분산 | |
| tensor core 쉬는 시간 | 1,281 | – | 이미 5개 틈으로 나뉘어 있음 |

![bwd](bwd_steps.png)

## forward와 backward 비교 (2026-12-11 추가)

한 반복의 타일 크기가 다릅니다 (forward 128×64, backward 64×64). 같은 넓이로 맞추면 backward는 6,385 × 2 = 12,770 cycle로 forward의 2.5배이고, GEMM 개수(2개 대 5개)와 맞습니다. 커널 시간 비교는 [r05](../r05_20261211_0503_spike_check_runs/README.md)에 있습니다.

## 파일

- 표 원문: `steps.txt`
- 스크립트: `../../scripts/flash_attn_steps.py`
- 추적 빌드와 분석: `../../fa_trace/` (`main.cu`, `an.py`, `an2.py`, `an3.py`, `tr/*.bin`)
