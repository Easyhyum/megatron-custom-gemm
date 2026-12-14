# N0 (new 0)

`include/throttled/`(C0 = `--stagger 82003`까지의 코드)를 건드리지 않고 그 위의 실험을 담는 사본이다.
2026-12-09에 C0 시점의 fork를 복사하고 아래를 더했다. `--stagger`의 아래 자리(…82003)는 C0와 같은 뜻이다.

| 파일 | 원본 | 클래스 |
|---|---|---|
| `mma_multistage_n0.h` | `../throttled/mma_multistage_throttled.h` | `MmaMultistageN0` |
| `gemm_kernel_n0.h` | `../throttled/gemm_kernel_throttled.h` | `GemmN0` |
| `output_iterator_hint.h` | 새 파일 | `tg::HintOutputIterator`, `tg::HintEpilogue` |

kernel 소스는 `src/kernel_n0.cu`, 실행 파일은 `n0_bench`다 (`throttle_bench`는 `include/throttled/`만 쓴다).

    cmake -S . -B build_n0 -G Ninja -DCMAKE_CUDA_FLAGS=-DTG_ONLY=3
    cmake --build build_n0 --target n0_bench -j2

## C0에 더한 것

| 스위치 | 값 | 내용 |
|---|---|---|
| `--c-evict` | `off` `first` `last` `normal` | C store의 L2 eviction 우선순위 (`st.global.L2::cache_hint`) |
| stagger 10,000,000 자리 (비트) | 1 | stage의 조각 순서를 B, B, A로 (C0: A, B, B) |
| | 2 | A의 `cp.async`마다 앞에 `prefetch.global.L2::evict_last` |
| | 4 | stage 경계에서 조각 0을 내기 전에 commit (조각 0의 기한 1.0 -> 2.0 k-block) |
| stagger 100,000,000 자리 | a + 3b | main loop `cp.async`의 L2 우선순위. a = A, b = B: 0 stock, 1 evict_first, 2 evict_last |

예: `--stagger 600082003 --c-evict first` = C0 순서 + B evict_last + C evict_first.

hint가 붙은 `cp.async`는 SMEM 주소가 "레지스터 + uniform 레지스터"로 나오면 sm_120a에서 illegal instruction이 된다.
`tg_cp_hint`가 주소에 `threadIdx.z`를 XOR해서 피한다.

결과: `results/c_evict_2026-12-09.txt`, `results/bfirst_aprefetch_2026-12-09.txt`, `results/stage_commit_2026-12-09.txt`,
`results/evict_ab_2026-12-09.txt` (이 파일들의 측정은 폴더를 나누기 전 `build_tl/throttle_bench`로 했다. 코드는 같다).

## 2026-12-09 추가 (측정용)

| 스위치 | 값 | 내용 |
|---|---|---|
| stagger 1,000,000 자리 | 4 | CTA 시작과 끝을 `%globaltimer`(ns)로 기록 (SM 사이 비교용) |
| | 5 | wave 0(CTA 순번 < 188)만 0 ~ 65,535 tick 임의 지연 후 시작. 기록은 1과 같고 시작 시각은 지연 뒤의 값 |
| `--pre N` | 비트 | 매 실행 직전의 L2 상태: 1 = 1 GiB 임시 버퍼 읽기, 4 = B 읽기, 2 = A 읽기 (이 순서). 타이머에 읽기 커널이 포함되어 TFLOPS는 유효하지 않음 |
