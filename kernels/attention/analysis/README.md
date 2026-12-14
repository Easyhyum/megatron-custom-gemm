# attention 전력 spike 분석 기록

attention 커널(`flash_attn` 2.7.4)에서 load와 연산이 시간축에서 어떻게 겹치는지, 어디를 펼 수 있는지를 분석한 기록입니다.
분석할 때마다 revision 폴더를 하나씩 추가합니다. 나중 revision이 앞의 내용을 고친 경우 "상태"에 적었습니다.

- 대상: NVIDIA RTX PRO 6000 Blackwell Server Edition (GPU 0, SM 188개), 16 head, head dim 128, BF16
- 최종 목표: 기본 클록에서 순간 전력 spike를 최소로
- HTML로 보기: 이 폴더의 `index.html` 하나에 모든 revision, 그림, 실험별 report가 들어 있어 이 파일만 내려받아 열면 됩니다 (다시 만들기: `python3 build_html.py`)

## revision 목록

| rev | 시각 | 주제 | 근거 | 상태 |
|---|---|---|---|---|
| [r01](r01_20261209_0957_timeline_schematic/README.md) | 2026-12-09 09:57 | 시간축 모식도 (forward, backward, 전체) | 소스 읽기, 커널 전체 시간 | 구간 폭은 추정 → r03으로 대체 |
| [r02](r02_20261210_0825_spread_and_interleave/README.md) | 2026-12-09 09:54 ~ 12-10 08:25 | 펼 수 있는 구간, softmax와 `P·V` 섞기 | micro-benchmark | 유효 |
| [r03](r03_20261210_0851_training_steps_measured/README.md) | 2026-12-10 08:51 | 학습 forward / backward 단계별 cycle 실측과 여지 | 추적 빌드, 1,845 MHz 고정 | 현재 기준값 |
| [r04](r04_20261210_0904_decode_sweep/README.md) | 2026-12-10 09:04 | decode: 길이 4종 × 배치 4종 단계별 cycle | 추적 빌드, 기본 클록 | 현재 기준값 |
| [r05](r05_20261211_0503_spike_check_runs/README.md) | 2026-12-11 03:26 ~ 05:03 이후 | 오실로스코프용 실험 세트와 첫 실행 (28개) | 실행 기록, NVML | 파형 미측정 |
| [r06](r06_20261211_0633_c0_late_v_wait/README.md) | 2026-12-11 06:33 | C0: V 대기를 softmax 뒤로 옮긴 후보 (C0a, C0b) | 원본과 A/B 3 round, 22개 크기 | 성능 향상 없음, 전력 미측정 |

## 지금까지의 결론

| 구분 | 한 반복 | tensor core | 대기 | load와 연산의 관계 | 펼 여지 |
|---|---|---|---|---|---|
| 학습 forward | 5,090 cycle (128×64) | 81% | 1% | load가 연산 뒤에 숨어 있음 | load 구간 2배까지, softmax 300 cycle 이동 |
| 학습 backward | 6,385 cycle (64×64) | 80% | 약 1% | 같음 | Q·dO load 구간을 반복 전체로, `atomicAdd` 분산 |
| decode (메모리 한계) | 약 18,300 cycle (64×128) | 22% | 65% | tensor core가 돌 때마다 load가 진행 중 | tensor core를 반복 전체로 (약 4배 구간) |

- 학습 커널은 tensor core가 속도를 정하고(SM당 `mma` 1개에 4.0 cycle로 포화), decode는 DRAM(약 1.5 TB/s)이 속도를 정합니다.
- 학습에서 펼 수 있는 것은 주로 load 쪽이고, decode에서 펼 수 있는 것은 tensor core 쪽입니다.
- backward 커널 시간은 forward의 약 2.5배입니다 (GEMM 2개 대 5개).
- V 대기를 softmax 뒤로 옮겨도 속도는 그대로입니다 (r06). 학습은 줄일 대기가 없고, decode는 DRAM이 속도를 정하기 때문입니다.

## 아직 확인하지 못한 것

| 항목 | 왜 필요한가 | 방법 |
|---|---|---|
| 실제 전력 파형 | 지금까지는 모두 cycle 기준 활동 패턴 | 오실로스코프 + `spike_check` (r05) |
| SM 간 위상 (decode) | SM들의 burst가 겹쳐야 spike가 됨 | `globaltimer` 추적 |
| softmax 섞기의 실제 효과 | micro-benchmark로만 확인 | `flash_fwd_kernel` 수정 빌드 |
| Megatron이 실제로 쓰는 cuDNN fused attention | 소스 비공개라 분석 대상에서 빠짐 | `NVTE_FUSED_ATTN=0` 시험 |

## 고친 내용 기록

| 시각 | 고친 것 |
|---|---|
| 2026-12-10 | r01의 softmax 약 1,340 cycle, 주기 5,526 cycle 추정 → 실측 470, 5,090 (fast-math `exp2`가 훨씬 짧음) |
| 2026-12-10 | 측정 도중 GPU 0의 1,850 MHz 고정이 풀려 있었음. r03은 고정 상태, r04 이후는 기본 클록 |
| 2026-12-11 | decode를 같은 KV cache로 반복하면 작은 크기에서 L2에 올라감 → r05 실험은 cache 8개를 번갈아 읽음 |

## 폴더 구조

| 경로 | 내용 |
|---|---|
| `analysis/` | 이 기록 (revision별 `README.md`와 그림, 전체를 합친 `index.html`) |
| `results/` | 그림·표 원본 |
| `scripts/` | 그림 그리는 스크립트 |
| `fa_trace/` | 추적 빌드, 하니스, 분석 스크립트 |
| `spike_check/` | 오실로스코프용 실험 세트와 실행 결과 |
| `C0/` | 후보 0: V 대기 위치를 옮긴 커널과 비교 실험 |
| `microbench/` | tensor core 처리량, `exp2` 섞기 micro-benchmark |
