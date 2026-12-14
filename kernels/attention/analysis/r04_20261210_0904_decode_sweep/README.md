# r04 — decode 단계: 길이·배치별 단계 cycle

| 항목 | 내용 |
|---|---|
| 시각 | 2026-12-10 09:04 |
| 질문 | decode는 memory bound지만, tensor core와 memory load가 동시에 도는 순간에 spike가 날 수 있지 않은가. 길이·배치별 그림과 수치 |
| 상태 | **현재 기준값**. SM 간 위상과 실제 전력은 미확인 |
| 조건 | 16 head, head dim 128, BF16. GPU 0, **기본 클록 (고정 안 함, 부하 중 약 2,300 MHz)** |
| 근거 | 패키지 소스를 따로 빌드한 decode 하니스와 추적 빌드 (`fa_trace/dec.cu`) |

## 결론

- **tensor core가 돌 때는 항상 load가 진행 중입니다.** `Q·Kᵀ`는 V 발행 직후, softmax와 `P·V`는 K 발행 직후에 돕니다.
- **반대로 load만 있고 연산이 없는 시간이 60% 이상입니다** (메모리 한계 영역).
- **메모리 한계 영역에서는 길이·배치가 달라도 한 반복의 모양이 거의 같습니다.** 커널 시간만 토큰 수에 비례합니다.
- **tensor core 일을 반복 전체에 펼 여지가 큽니다.** 메모리가 속도를 정하므로 `mma`를 천천히 돌려도 느려지지 않습니다.

## 커널

Megatron의 decode(`megatron/core/transformer/attention.py`의 `flash_decode`)는 `flash_attn_with_kvcache`를 부르고, 이 GPU에서는 `flash_fwd_splitkv_kernel`(split이 2 이상이면 + `flash_fwd_splitkv_combine_kernel`)이 돕니다.

| 항목 | 값 |
|---|---|
| 한 반복의 타일 | query 64행 × key 128개 |
| warp 수 / shared memory | 4 / 81,920 B |
| SM당 CTA | 1 |
| 한 반복의 load | K 32,768 B + V 32,768 B = 65,536 B |
| 한 반복의 `mma` | 1,024개 (`Q·Kᵀ` 512 + `P·V` 512) |
| `mma` 1개당 load | 64 B (학습 forward는 32 B) |
| 쓰이지 않는 계산 | query는 토큰 1개인데 타일은 64행이라 `mma`의 63/64 |

## 메모리 한계 영역의 한 반복 (B=16, S=8,192)

| 순서 | 단계 | cycle | 종류 |
|---|---|---|---|
| 1 | K 대기 | 5,810 | 연산 없음 |
| 2 | V[n] 발행 32,768 B | 602 | G2S |
| 3 | `Q·Kᵀ` | 2,201 | TC |
| 4 | V 대기 | 6,030 | 연산 없음 |
| 5 | K[n−1] 발행 32,768 B | 694 | G2S |
| 6 | softmax | 913 | CUDA core |
| 7 | `P·V` | 2,099 | TC |

- 합계 18,349 cycle (약 8 µs). tensor core 22%, 대기 65%.
- V는 약 8,200 cycle, K는 약 8,800 cycle 동안 도착 중이라 어느 순간에나 32 KB load 하나가 진행 중입니다.
- 반복당 65,536 B를 약 8 µs에 받으므로 SM당 8.2 GB/s, 전체 약 1.5 TB/s입니다 (DRAM 한계).

![steps](decode_steps.png)

## 길이·배치별 요약

| S | B | split 수 | CTA 수 | CTA당 반복 | 커널 µs | 처리량 TB/s | 반복 cycle | TC 비중 | 대기 비중 |
|---|---|---|---|---|---|---|---|---|---|

- B×S가 32,768 토큰 이상인 10개 조합이 메모리 한계 영역입니다 (반복 15,000~18,500 cycle, TC 22~27%, 대기 58~65%).
- B×S가 8,192 토큰 이하인 6개 조합은 K+V 합계가 67 MB 이하라 벤치마크가 L2에서 다시 읽습니다. **이 값은 하한**이고, 층이 여러 개인 실제 모델에서는 메모리 한계 영역에 가까워질 것입니다. ([r05](../r05_20261211_0503_spike_check_runs/README.md)의 실험은 KV cache를 8개 두고 번갈아 읽어 이 점을 보완했습니다.)
- TC 비중은 4,122 / 반복 cycle로 계산했습니다.

## 길이·배치별 단계 cycle

| S | B | K 대기 | V 발행 | `Q·Kᵀ` | V 대기 | K 발행 | softmax | `P·V` | V 도착 (단독) | K 도착 (단독) |
|---|---|---|---|---|---|---|---|---|---|---|

- "도착 (단독)"은 발행 직후 바로 기다리는 별도 빌드에서 잰 load 시간입니다.
- CTA당 반복이 1회인 조합은 다음 반복을 위한 K 발행이 없습니다 (–).
- softmax 값은 시각 3개짜리 빌드에서 나온 것이라 다소 크게 나왔을 수 있습니다.

![sweep](decode_sweep.png)

## 늘릴 여지

| 대상 | 지금 | 가능 | 비고 |
|---|---|---|---|
| tensor core | 4,122 cycle이 두 덩어리 | 18,349 cycle 전체에 분산 | 메모리가 속도를 정하므로 느려지지 않음 |
| tensor core 일의 양 | 타일 64행 | 16행이면 `mma` 1/4 | 전력 효과는 재지 않음 |
| load | 연속으로 흐름 | 여지 없음 | 이미 DRAM 한계 |

## 확인하지 못한 것

- **SM 간 위상**: SM마다 burst가 같은 시점에 겹치는지 모릅니다. `clock64`는 SM끼리 비교할 수 없어 `globaltimer`로 다시 재야 합니다.
- **실제 전력 파형**: 이 분석은 cycle 기준 활동 패턴입니다. 오실로스코프 실험은 [r05](../r05_20261211_0503_spike_check_runs/README.md)에 준비했습니다.
- 학습 수치(r03)는 1,845 MHz 고정, 이 decode 수치는 기본 클록에서 잰 것입니다. 연산 단계의 cycle은 비교할 수 있지만 대기 구간은 클록에 비례해 달라집니다.

## 파일

- 표 원문: `decode_steps.txt`
- 스크립트: `../../scripts/flash_attn_decode.py`
- 하니스와 분석: `../../fa_trace/dec.cu`, `../../fa_trace/an_dec.py`, `../../fa_trace/trd/`
