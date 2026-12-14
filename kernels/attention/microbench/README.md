# micro-benchmark

분석 기록 r02의 근거가 된 작은 시험 두 개입니다. 인자는 각 소스의 `main`을 보면 됩니다.

| 파일 | 재는 것 | 빌드 |
|---|---|---|
| `mma.cu` | SM당 warp 수에 따른 `mma.sync` 1개당 cycle | `nvcc -O3 -arch=sm_120 mma.cu -o mma` |
| `mma2.cu` | `mma`만 / `exp2`만 / 연달아 / 섞어 실행했을 때 k-step당 cycle | `nvcc -O3 -arch=sm_120 mma2.cu -o mma2` (fast-math 없이 잰 값이 r02의 표) |
