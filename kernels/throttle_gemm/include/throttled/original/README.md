# CUTLASS 원본 (비교용)

`include/throttled/`의 fork가 어디서 왔는지 보기 위한 사본이다. 빌드에는 쓰이지 않는다.

| 원본 (이 폴더) | CUTLASS 경로 | fork |
|---|---|---|
| `mma_multistage.h` | `cutlass/gemm/threadblock/mma_multistage.h` | `../mma_multistage_throttled.h` |
| `gemm.h` | `cutlass/gemm/kernel/gemm.h` | `../gemm_kernel_throttled.h` |

CUTLASS 버전: v4.9.0-1-gfec108a5 (`/opt/cutlass`, 2026-12-09에 복사). BSD-3-Clause.

`*.diff`는 원본 → fork의 unified diff다. fork를 고친 뒤에는 `scripts/diff_original.sh`로 다시 만든다
(`--check`를 붙이면 사본이 설치된 CUTLASS와 같은지도 확인한다).
`../output_iterator_hint.h`는 fork가 아니라 새로 쓴 파일이라 원본이 없다.
