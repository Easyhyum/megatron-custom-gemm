# spike_check — attention 전력 spike 오실로스코프 실험

attention 커널 3종(학습 forward, 학습 backward, decode)을 크기별로 반복 실행해서,
오실로스코프로 GPU 전원 레일의 순간 전력 변화를 볼 수 있게 한 실험 세트입니다.
prefill은 학습 forward와 같은 커널이라 따로 두지 않았습니다.

> **상태 (2026-12-11)**: 세 종류 모두 GPU에서 정상 동작을 확인했고, `sizes.txt`의 28개 크기를
> 각 10초씩 한 번 돌린 결과가 `results/`에 있습니다(오실로스코프 없이 실행).

## 빠른 시작

```bash
cd /workspace/kernels/attention/spike_check

./run_one.sh fwd 4 2048          # 학습 forward, B=4, S=2048, 20초
./run_one.sh bwd 4 2048          # 학습 backward
./run_one.sh dec 16 8192         # decode, B=16, KV cache 길이 8192

./run_all.sh fwd                 # sizes.txt의 forward 크기 전부 (크기마다 Enter 대기)
./run_all.sh bwd
./run_all.sh dec
./run_all.sh all                 # 세 종류 전부
```

실행하면 준비(메모리 할당, 1회 시간 측정) 후 **3초 동안 GPU를 쉬게 한 뒤** burst를 시작합니다.
이 3초가 오실로스코프의 유휴 기준선입니다.

## 실행 패턴

> **2026-12-16 변경**: 기본 패턴은 **4,000 ms 연속 켜짐 / 2,000 ms 꺼짐**입니다. NVML 전력은 부하가 걸린 뒤 수평이 되기까지
> RTX 5090에서 약 1.4초가 걸리므로(내려올 때도 같음), NVML 값을 쓰려면 켜짐을 2초 이상으로 둡니다. 아래의 50 ms / 50 ms 설명은
> 이전 기본값 기준이고, 인자로 주면 그대로 쓸 수 있습니다. 실행마다 `launches.log`에 모든 커널 launch의 시각이 남고,
> `SCOPE=1`이면 burst 시작에 맞춰 스코프를 한 번 받아 `scope_burst_analysis.png`를 만듭니다.

기본은 **50 ms 켜짐 / 50 ms 꺼짐**을 20초 반복합니다.

- 켜지는 순간과 꺼지는 순간: 유휴 ↔ 부하 전환(load step)에서의 전압 droop / overshoot
- 켜져 있는 50 ms 안: 커널 반복에서 생기는 ripple

```bash
./run_one.sh <fwd|bwd|dec> <B> <S> [초=20] [켜짐_ms=50] [꺼짐_ms=50]

./run_one.sh fwd 4 2048 30 50 50     # 기본 패턴, 30초
./run_one.sh fwd 4 2048 30 5 5       # 빠른 전환 (100 Hz)
./run_one.sh fwd 4 2048 30 1000 0    # 꺼짐 0 = 연속 실행 (ripple만 볼 때)
```

켜짐 구간 안에서는 커널 launch를 약 1 ms어치씩 미리 쌓아 두고 실행하므로 launch 사이에 빈틈이 거의 없습니다.

## 환경 변수

| 변수 | 기본 | 뜻 |
|---|---|---|
| `GPU` | 0 | 사용할 GPU 번호 |
| `FORCE` | 0 | 1이면 "GPU 사용 중" 검사를 건너뜀 |
| `LOCK_MHZ` | 없음 | 지정하면 그 실행 동안만 클록 고정, 끝나면 자동 해제. 기본은 고정 안 함 |
| `LAYERS` | 8 | decode 전용. 번갈아 읽을 KV cache 개수 |
| `MEM_GB` | GPU 메모리의 90% | decode 전용. KV cache 전체 메모리 한도 (GB). 기본값은 `nvidia-smi`로 읽은 해당 GPU 메모리의 90% |
| `SCOPE` | 0 | 1이면 실행 중간에 오실로스코프(DSOX1202A) 파형을 1회 받아 결과 폴더에 `scope_burst.npz`, `.png`, `scope.txt`로 저장 (스코프 설정은 바꾸지 않음) |
| `AUTO` | 0 | `run_all.sh` 전용. 1이면 Enter를 묻지 않고 `PAUSE`초(기본 5) 간격으로 진행 |

```bash
LOCK_MHZ=1850 ./run_one.sh fwd 4 2048     # 1,850 MHz 고정 상태로 한 번
AUTO=1 PAUSE=10 ./run_all.sh dec 15       # decode 전 크기를 15초씩 자동으로
```

## GPU 사용 중 보호

모든 스크립트는 시작 전에 `check_gpu.sh`를 부릅니다. GPU에 다른 프로세스가 있거나,
사용률이 5%를 넘거나, 메모리가 300 MiB를 넘으면 **실행하지 않고 끝납니다.**
`run_all.sh`는 크기마다 다시 검사하고, 사용 중이 되면 그 자리에서 멈춥니다.

## 세 가지 실험

모두 16 head, head dim 128, BF16이고, `flash_attn` 2.7.4가 이 GPU에서 고르는 커널 그대로입니다.

| 종류 | 실행되는 커널 | 한 반복의 모양 (실측) |
|---|---|---|
| `fwd` | `flash_fwd_kernel` (query 128행 × key 64개, 4 warp) | 5,090 cycle, tensor core 81% |
| `bwd` | `dot_do_o` → `flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel` → `convert_dq` | 6,385 cycle, tensor core 80% |
| `dec` | `flash_fwd_splitkv_kernel` (+ `combine`) | 메모리 한계일 때 약 18,300 cycle, tensor core 22%, 대기 65% |

- `fwd`, `bwd`는 causal mask 학습 경로입니다. `bwd`는 실제 backward처럼 커널 3개를 이어서 돕니다.
- `dec`는 Megatron이 decode에서 부르는 `flash_attn_with_kvcache`와 같은 구성입니다(query 토큰 1개, 새 K/V 추가).
- `dec`는 KV cache를 여러 개(`LAYERS`) 만들어 번갈아 읽습니다. 같은 cache만 반복해서 읽으면 작은 크기에서
  L2 cache에 올라가 실제 다층 모델보다 훨씬 빨라지기 때문입니다.

## 크기 목록 (`sizes.txt`)

한 줄에 `종류 B S` 형식이고, 자유롭게 고치면 됩니다.

| 종류 | 크기 |
|---|---|
| `fwd`, `bwd` | (B=16, S=512), (4, 2048), (16, 2048), (1, 8192), (4, 8192), (16, 8192) |
| `dec` | S ∈ {512, 2048, 8192, 32768} × B ∈ {1, 4, 16, 64} |

- `fwd`, `bwd`의 S는 128의 배수여야 합니다.
- (B=4, S=2048)이 Megatron smoke test 설정입니다.
- `dec`에서 B×S가 32,768 토큰 이상이면 메모리 한계 영역입니다.

## 오실로스코프 설정 제안

| 보려는 것 | 시간축 | 실행 패턴 |
|---|---|---|
| 부하 전환 edge | 10~100 µs/div, edge trigger | 기본 (50 ms / 50 ms) |
| burst 전체 모양 | 10~20 ms/div | 기본 |
| 커널 1회 단위 ripple | 50~500 µs/div | 연속 (`꺼짐_ms=0`) |
| 커널 안의 반복(2~8 µs) | 1~5 µs/div | 연속 |

커널 1회 시간은 실행할 때 `one step = ... us`로 출력됩니다. 참고값(1,845 MHz 고정, 측정값):

| 크기 | `fwd` | `bwd` (커널 3개 합) |
|---|---|---|
| B=4, S=2048 | 약 0.35 ms | 약 0.85 ms |
| B=4, S=8192 | 약 4.2 ms | 약 10.6 ms |

`dec`는 B×S에 비례하며 13 µs(B=1, S=512) ~ 11 ms(B=64, S=32768)입니다.

## 결과 폴더

실험 1회마다 시각이 붙은 폴더가 **GPU 모델별 폴더** `kernels/gpus/<gpu>/attention/spike_check/results/` 아래에 생깁니다
(`<gpu>`는 `nvidia-smi`의 GPU 이름에서 정해짐: RTX 5090 → `rtx5090`. `kernels/gpus/README.md` 참고).
이 폴더의 `results/`에는 2026-12-11의 RTX PRO 6000 Blackwell 결과가 그대로 있습니다.

```
results/20261211_050324_fwd_B4_S2048/
    report.md    설정, 실행 결과, NVML 요약, 오실로스코프 측정값 기록란
    run.log      실행 출력
    nvml.csv     nvidia-smi 100 ms 기록 (시각, 클록 MHz, 전력 W, 사용률 %, 온도 °C)
results/index.csv   모든 실험을 한 줄씩 모은 목록
```

- `report.md`의 "오실로스코프 측정값" 표는 비어 있고, 측정 후 직접 채우는 칸입니다.
- NVML 전력은 100 ms마다 갱신되고 약 25 ms 평균이라 **spike 판단에는 쓸 수 없습니다.**
  실행 중 클록과 평균 전력을 확인하는 용도입니다.
- `run_all.sh` 전체 출력은 `logs/`에 따로 남길 수 있습니다(`./run_all.sh all | tee logs/내이름.log`).

## 동작 확인 (짧게)

```bash
./check_gpu.sh                      # "GPU 0 is free"가 나와야 함
./run_one.sh fwd 4 2048 3           # 3초만
./run_one.sh bwd 4 2048 3
./run_one.sh dec 4 2048 3
```

`one step`이 위 참고값과 비슷하게 나오고 `done: ...` 줄로 끝나면 정상입니다.
`CUDA error`가 나오면 그 줄을 그대로 알려 주세요.

## 파일

| 파일 | 내용 |
|---|---|
| `spike_run` | 실험 실행 파일 |
| `spike.cu` | 소스. 커널은 `../fa_trace/src`(`flash_attn` 2.7.4 소스 사본, 계측 끔)를 그대로 씀. 이 사본은 git에 없고 `build.sh`가 `../fa_trace/make_src.sh`로 만듦 |
| `build.sh` | 다시 빌드 (CPU만 사용, 약 1분) |
| `check_gpu.sh` | GPU 사용 중 검사 |
| `run_one.sh` | 실험 1개 |
| `run_all.sh` | `sizes.txt`의 실험 전부 |
| `sizes.txt` | 크기 목록 |
| `make_report.py` | 실험 1회의 `report.md` 작성, `results/index.csv`에 한 줄 추가 |
| `results/` | 실험별 결과 폴더 |
| `logs/` | `run_all.sh` 전체 출력 등 |

단계별 cycle 실측과 그림은 `../results/flash_attn_steps_2026-12-10/`(학습)와
`../results/flash_attn_decode_2026-12-10/`(decode)에 있습니다.
