# Stage 1회(= k-block 1개)당 load량 · 연산량 · 시간

대상: tile 128x256x32, 4 stages, 8 warps(2x4, warp tile 64x64), `mma.sync` m16n8k16 BF16, SM당 CTA 1개, 188 SM.
측정: GPU 0 (RTX PRO 6000 Blackwell), up+gate 8192x16384x2048, 2026-12-09. 시간 환산은 2,298 MHz (1 cycle = 0.435 ns).
개수는 tile 구성에서 나온 값이고(`cp.async` 개수는 ncu의 `inst_executed_op_ldgsts` = CTA x k-block x 48 과 일치), 시간은 측정값이다.

## 1. 개수와 양 (stage 1회)

| 구간                | 항목                                 | warp 1개                    | SM 1개 (8 warps)                      | GPU (188 SM) |
|---------------------|--------------------------------------|-----------------------------|---------------------------------------|--------------|
| G2S (`cp.async`)    | 명령 수 (warp 단위, 32 lanes x 16 B) | 6 (A 2 + B 4)               | 48                                    | 9,024        |
|                     | 16 B 복사 수 (thread 단위)           | 192                         | 1,536                                 | 288,768      |
|                     | load량 global -> SMEM                | 3,072 B (A 1,024 + B 2,048) | 24,576 B (A 8,192 + B 16,384)         | 4.62 MB      |
| S2R (`ldmatrix.x4`) | 명령 수                              | 16 (step당 8 = A 4 + B 4)   | 128                                   | 24,064       |
|                     | load량 SMEM -> 레지스터              | 8,192 B (A 4,096 + B 4,096) | 65,536 B                              | 12.3 MB      |
| TC (`mma.sync`)     | 명령 수                              | 64 (step당 32)              | 512                                   | 96,256       |
|                     | 연산량 (4,096 FLOP / mma)            | 262,144 FLOP                | 2,097,152 FLOP (= 2 x 128 x 256 x 32) | 394.3 MFLOP  |

- thread 1개는 stage당 `cp.async` 6개 = 96 B를 복사한다. warp가 복사하는 3,072 B는 그 warp가 소비하는 데이터와 같지 않다(복사는 thread map 순서, 소비는 warp tile 순서).
- SMEM에 올라온 24,576 B는 S2R에서 65,536 B로 읽힌다: A tile은 N 방향 warp 4개가, B tile은 M 방향 warp 2개가 각각 읽는다 (평균 2.67회).
- tile 하나(K = 2,048)는 64 stage다. CTA당 G2S 1.57 MB, S2R 4.19 MB, mma 32,768개, 134.2 MFLOP.
- G2S 1 B당 85.3 FLOP, S2R 1 B당 32 FLOP.

## 2. 걸리는 시간 (stage 1회)

stage 주기: baseline 2,064.5 cycles (898 ns), `--stagger 82003` 2,072.1 cycles (902 ns). GEMM 안에서 CTA별 phase trace로 잰 중앙값.

| 구간 | 항목                                                         | cycles                | ns                | 출처                                         |
|------|--------------------------------------------------------------|-----------------------|-------------------|----------------------------------------------|
| TC   | mma 1개, warp 기준 (8 warps 동시)                            | 32.0                  | 13.9              | mma_time.cu                                  |
|      | mma 1개, warp 기준 (1~4 warps)                               | 16.1                  | 7.0               | mma_time.cu                                  |
|      | mma 1개, SM 기준 (8 warps)                                   | 4.0                   | 1.74              | mma_time.cu                                  |
|      | stage의 64 mma (warp), 512 mma (SM)                          | 2,048                 | 891               | 64 x 32.0; breakdown_time.cu 1,024.7 / step  |
| S2R  | ldmatrix 1개, warp 기준 (8 warps 동시, 단독 실행)            | 32.1                  | 14.0              | breakdown_time.cu 256.6 / 8                  |
|      | ldmatrix 1개, warp 기준 (1 warp)                             | 11.3                  | 4.9               | breakdown_time.cu 90.0 / 8                   |
|      | stage의 16 ldmatrix, 단독 실행 시                            | 513                   | 223               | 2 x 256.6                                    |
|      | stage에 실제로 더해지는 시간, baseline 순서 (S2R 후 MMA)     | 43                    | 19                | 2 x (1,046.2 - 1,024.7)                      |
|      | stage에 실제로 더해지는 시간, 82003 순서 (MMA 사이에 분산)   | 19                    | 8                 | 2 x (1,034.1 - 1,024.7)                      |
| G2S  | 발행 (6 cp.async + commit), warp 기준, GEMM형 loop 안        | 145 ~ 168             | 63 ~ 73           | g2s_time.cu section 2                        |
|      | 발행 후 wait_group 대기, GEMM형 loop 안 (L2 hit)             | 5 ~ 13                | 2 ~ 6             | g2s_time.cu section 2                        |
|      | stage 전체 착지, G2S만 단독 (1 SM / 188 SM)                  | 1,168 / 1,491         | 508 / 649         | g2s_time.cu section 1, drained               |
|      | 연속 발행 최대 속도의 stage 간격 (1 SM / 188 SM)             | 769 / 1,425           | 335 / 620         | g2s_time.cu section 1, pipelined             |
|      | GEMM 안 착지, baseline: 50 % / 90 % / 99 %                   | 1,094 / 1,734 / 2,643 | 476 / 755 / 1,150 | bw trace 102001 (0.53 / 0.84 / 1.28 k-block) |
|      | GEMM 안 착지, 82003 조각 0 / 1 / 2 의 90 % (각 조각 발행 후) | 1,223 / 1,347 / 1,015 | 532 / 586 / 442   | bw trace 182003 (0.59 / 0.65 / 0.49 k-block) |
|      | 발행부터 첫 읽기까지 여유 (baseline)                         | 4,129                 | 1,797             | 2.0 k-block                                  |

- TC가 stage의 99.2 % (2,048 / 2,064.5)를 차지한다. S2R과 G2S는 TC와 겹쳐 진행되고, stage에 더해지는 시간은 합쳐 16.5 cycles (baseline) 뿐이다.
- bw trace 빌드는 비-trace 빌드보다 5~8 % 느리다. g2s_time.cu는 GEMM이 아닌 단독 마이크로벤치이고 source가 L2에 있을 때의 값이다 (DRAM에서 오면 stage 간격이 5,400~6,900 cycles로 늘어난다).

## 3. 처리율 (stage 주기 기준 평균과 순간값)

| 구간 | 항목                                                                | SM 1개      | GPU (188 SM)                        |
|------|---------------------------------------------------------------------|-------------|-------------------------------------|
| TC   | main loop 연산 처리율                                               | 2.33 TFLOPS | 438.9 TFLOPS (커널 전체 실측 389.1) |
| G2S  | 평균 load 대역폭 (24,576 B / 898 ns)                                | 27.4 GB/s   | 5,143 GB/s                          |
|      | 단독 최대 (188 SM 동시, L2 hit)                                     | 39.4 GB/s   | 7,407 GB/s                          |
|      | 단독 최대 (1 SM만)                                                  | 73.3 GB/s   | -                                   |
|      | 가장 바쁜 1/4 k-block, baseline (stage의 70 %)                      | 76.6 GB/s   | 14,400 GB/s                         |
|      | 가장 바쁜 1/4 k-block, 82003 (stage의 31 %)                         | 33.8 GB/s   | 6,350 GB/s                          |
| S2R  | 평균 load 대역폭 (65,536 B / 898 ns)                                | 72.9 GB/s   | 13,720 GB/s                         |
|      | step 하나의 8 ldmatrix가 몰려 나갈 때 (단독 실행 256.6 cycles 기준) | 293 GB/s    | 55,200 GB/s                         |

- 커널 전체 TFLOPS가 main loop 처리율보다 낮은 것은 prologue(3 stage 채우기), epilogue(C 쓰기), tile 교체 시간이 포함되기 때문이다.
- GEMM의 평균 G2S 대역폭은 188 SM 동시 단독 최대의 69 %다.
- "가장 바쁜 1/4" 값은 trace의 1/4 k-block 구간별 착지 비율에서 환산했다. baseline의 76.6 GB/s는 마이크로벤치의 단독 최대(39.4 ~ 73.3 GB/s)보다 높아 두 측정이 서로 맞지 않는다. trace는 k-block당 한 번만 poll해서 구간 경계가 거칠고, 마이크로벤치는 source 배치가 GEMM과 다르다. 어느 쪽이 원인인지는 확인하지 않았다.

