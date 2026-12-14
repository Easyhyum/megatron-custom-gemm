# r02 — 펼 수 있는 구간, softmax와 P·V 섞기

| 항목 | 내용 |
|---|---|
| 시각 | 2026-12-09 09:54 (tensor core micro-benchmark) ~ 2026-12-10 08:25 (섞기 micro-benchmark) |
| 질문 | ① attention에서 tensor core나 loading을 펼 수 있는 구간이 있는가 ② softmax가 일부만 끝났을 때 그 부분의 `P·V`를 먼저 할 수 있는가 |
| 상태 | 유효. 펼 수 있는 구간의 정확한 cycle은 [r03](../r03_20261210_0851_training_steps_measured/README.md)에 있음 |
| 근거 | micro-benchmark 2개 (`mma.cu`, `mma2.cu`). 실제 커널을 고쳐서 확인한 것은 아님 |

## 결론

- **softmax를 `P·V`와 섞을 수 있습니다.** `P·V`는 key 16개 단위(k-step)로 진행하므로, 그 16개 열의 `exp2`·합·bf16 변환만 끝나면 해당 k-step의 `mma`를 먼저 돌릴 수 있습니다. 행 최댓값 계산과 이전 출력의 rescale은 전체 타일이 필요해서 앞에 남습니다.
- **섞어도 총 시간은 늘지 않습니다** (아래 표: 연달아 실행과 섞어 실행이 같음).
- **tensor core는 SM당 `mma` 1개에 4.0 cycle이 한계**입니다. warp 4개면 이미 포화라, tensor core 구간 자체를 줄일 방법은 없고 사이의 빈틈을 옮기는 것만 가능합니다.

## 측정 1: tensor core 처리량 (`mma.cu`)

| SM당 warp 수 | warp 하나의 `mma` 1개당 cycle | SM 전체로 `mma` 1개당 cycle |
|---|---|---|
| 1 | 16.1 | 16.1 |
| 2 | 16.1 | 8.0 |
| 4 | 16.1 | 4.0 |
| 8 | 31.9 | 4.0 |
| 16 | 64.0 | 4.0 |

## 측정 2: `exp2`를 `mma` 사이에 섞기 (`mma2.cu`, fast-math 없이 빌드)

한 k-step 기준 cycle입니다.

| SM당 warp 수 | `mma` 32개만 | `exp2` 16개만 | 연달아 실행 | 섞어 실행 |
|---|---|---|---|---|
| 4 | 514 | 157 | 663 | 663 |
| 8 | 1,025 | 282 | 1,081 | 1,081 |

- warp 8개에서는 연달아 실행(1,081)이 단순 합(1,307)보다 짧습니다. `exp2`가 다른 warp의 `mma` 뒤에 숨기 때문입니다.
- 이 표의 `exp2` 값은 fast-math 없이 잰 것이라 실제 패키지보다 큽니다. r01의 softmax 추정이 틀린 원인입니다.

## 확인하지 못한 것

- 실제 `flash_fwd_kernel`에 섞기를 적용한 빌드는 만들지 않았습니다. register 255개를 이미 다 쓰고 있어 코드 생성이 나빠질 수 있습니다.

## 파일

- `../../microbench/mma.cu`, `../../microbench/mma2.cu`
