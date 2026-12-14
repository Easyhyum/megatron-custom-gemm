# N1 (wave 정렬 실험용 커널)

`include/N0/`의 2026-12-10 사본에 **CTA 시작 시점을 조절하는 코드 3개**를 더한 것이다. C0(`include/throttled/`)와 N0는 건드리지 않았다.
실험 설명과 실행 방법은 `test/scope_wave_align/README.md`에 있다.

| 파일 | 원본 | 클래스 |
|---|---|---|
| `mma_multistage_n1.h` | `../N0/mma_multistage_n0.h` | `MmaMultistageN1` |
| `gemm_kernel_n1.h` | `../N0/gemm_kernel_n0.h` | `GemmN1` |
| `output_iterator_hint.h` | `../N0/output_iterator_hint.h` (그대로) | |

kernel 소스는 `src/kernel_n1.cu`, 실행 파일은 `n1_bench`다. 드라이버(`src/main.cpp`)는 N0와 같은 것(`TG_N0=1`)을 쓴다.

    cmake -S . -B build_n1 -G Ninja && cmake --build build_n1 --target n1_bench -j2

## N0에 더한 것: `--stagger`의 1,000,000 자리

| 값 | 내용 | 위치 |
|---|---|---|
| 4 (N0 그대로) | 조절 없음. CTA 시작과 끝을 `%globaltimer`(ns)로 기록 | |
| 6 | **매 wave 정렬.** 모든 CTA가 prologue 뒤에 `%globaltimer`의 다음 눈금(주기의 배수)까지 기다렸다가 main loop에 들어간다 | `mma_multistage_n1.h`의 `set_wave_grid()`, `operator()`의 "N1, wave grid" |
| 7 | wave 0만 0 ~ 2,047 cycle(약 k-block 하나) 임의 지연 후 시작 | `gemm_kernel_n1.h`의 "N1, phase codes 7 / 8" |
| 8 | wave 0만 0 ~ 65,535 cycle(약 33 us) 임의 지연 후 시작 (N0의 5와 같은 지연, 기록만 `%globaltimer`) | 같은 곳 |
| 9 | **정렬 블록과 흩뜨린 블록을 번갈아.** 6과 같이 눈금에 맞추고, wave(= CTA 순번 / SM 수)를 N개씩 묶은 블록 중 홀수 번째 블록은 눈금 뒤에 0 ~ 2,047 cycle을 더 기다린다 | `gemm_kernel_n1.h`의 "phase code 9", `mma_multistage_n1.h`의 `tg_wave_scatter_` |

- 6과 9의 눈금 주기는 **`--sm-stagger-us`로 준다** (us 단위), 9의 블록 길이 N은 **`--sm-stagger-group`**이다.
  드라이버를 고치지 않으려고 기존 인자를 빌려 쓴 것이라, 6과 9에서는 SM stagger가 동작하지 않는다. 주기 0이면 기다리지 않는다.
- 6과 9에서 wave 0은 CTA 진입 시각 + 24 us 이후의 첫 눈금에 시작한다. prologue 뒤의 시각으로 고르면, 실행이 눈금 직전에
  시작됐을 때 SM들이 두 눈금으로 갈려 끝까지 어긋난다(2026-12-11에 실제로 발생).
- 6 ~ 9 모두 4와 같은 형식으로 기록한다(`ph_<stagger>.bin`, CTA당 시작 ns / k-block 16 끝 clock64 / k-block 48 끝 clock64 / 끝 ns).
  6과 9의 시작 시각은 눈금에서 풀려난(9의 홀수 블록은 추가 지연까지 끝난) 시각, 7과 8은 지연이 끝난 시각이다. 분석은 `scripts/wave_align.py`.
- 들어 있는 instance: `0`, `82003`, `4000000`, `6000000`, `7000000`, `8000000`, `9000000`과 각각에 `82003`을 더한 것 (tile 128x256x32, 4 stage).

## 상태 (2026-12-11)

GPU 0, default 클럭, up+gate(8192x16384x2048)에서 확인했다. 4, 6, 7, 8, 9 모두 `check: PASS`.
`%globaltimer`의 눈금은 32 ns였다. 눈금 주기는 72 us부터 동작하고 76 us를 쓴다 (71 us 이하는 CTA가 눈금을 놓친다).
정렬도: 6은 모든 wave에서 1.000, 9는 정렬 블록 1.000 / 흩뜨린 블록 0.03, 7과 8은 wave 0에서 0.02 ~ 0.03.
`82003`을 더한 instance는 9082003과 6082003만 클럭 측정에 썼고 `--check`는 돌리지 않았다.
클럭 고정 상태(2000, 1850 MHz)에서도 `check: PASS`와 같은 정렬도를 확인했다. 눈금 주기는 2000에서 90 us, 1850에서 94 us를 쓴다.
다른 shape은 확인하지 않았다. 측정값은 `results/wave_align_2026-12-11.txt`, `results/wave_align_locked_2026-12-11.txt`.
