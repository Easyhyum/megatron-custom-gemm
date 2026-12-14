# r01 — flash attention 시간축 모식도 (추정)

| 항목 | 내용 |
|---|---|
| 시각 | 2026-12-09 09:57 |
| 질문 | flash attention의 load(G2S, S2R)와 compute(tensor core, CUDA core)를 시간축 모식도로 |
| 상태 | **일부 대체됨**: 빗금 친 구간의 폭은 추정값이었고 [r03](../r03_20261210_0851_training_steps_measured/README.md)의 실측으로 바뀜 |
| 근거 | 소스 읽기 + 커널 전체 시간 측정 (구간별 실측 아님) |

## 무엇을 했나

`flash_attn` 2.7.4 소스를 읽어 이 GPU에서 실제로 선택되는 커널과 한 반복의 순서를 정리하고, 그림 3장으로 그렸습니다.

## 확인된 사실 (이후에도 유효)

- Megatron의 기본 경로는 cuDNN fused attention(소스 비공개)이고, 수정 가능한 후보가 `flash_attn`입니다. `NVTE_FUSED_ATTN=0`으로 강제할 수 있을 것으로 보이나 시험하지 않았습니다.
- GPU 한도: SM당 shared memory 102,400 B, block당 101,376 B, SM당 register 65,536개, SM 188개.

| | forward | backward |
|---|---|---|
| 커널 | `flash_fwd_kernel` | `flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel` |
| 한 반복의 타일 | query 128행 × key 64개 | key 64개 × query 64행 |
| warp 수 | 4 | 8 |
| shared memory | 65,536 B | 81,920 B |
| register / thread | 255 | 255 |
| SM당 CTA | 1 | 1 |
| grid | [S/128, B, 16] | [S/64, B, 16] |
| 보조 커널 | 없음 | `flash_bwd_dot_do_o_kernel`, `flash_bwd_convert_dq_kernel` |

커널 시간 (1,845 MHz 고정, pip 패키지):

| B | S | forward | `dot_do_o` | backward | `convert_dq` |
|---|---|---|---|---|---|
| 4 | 2,048 | 354 µs | 44 µs | 733 µs | 48 µs |
| 4 | 8,192 | 4,242 µs | – | 9,989 µs | – |

## 틀렸던 것

- softmax 구간을 약 1,340 cycle, 반복 주기를 5,526 cycle로 추정했습니다. fast-math 없이 만든 micro-benchmark 값을 썼기 때문이고, 실제 패키지는 fast-math `exp2`라 훨씬 짧습니다. 실측은 softmax 470, 주기 5,090 cycle입니다([r03](../r03_20261210_0851_training_steps_measured/README.md)).

## 그림

전체 흐름:

![overview](overview.png)

forward 한 반복:

![fwd](fwd_iteration.png)

backward 한 반복:

![bwd](bwd_iteration.png)

## 파일

- 스크립트: `../../scripts/flash_attn_timeline.py`
- 원본 결과: `../../results/flash_attn_timeline_2026-12-09/`
