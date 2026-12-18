NVIDIA GeForce RTX 5090  GEMM oproj: isolated launch (50 ms idle before it), 4 stagger cases

0-1000 us after the start; lines = 4 us moving average; markers = lowest voltage / highest current, power, dI/dt of each case; one launch per case (single shot)

| case | idle V | V min | drop mV | at us | I max A | at us | P max W | at us | dI/dt max A/us | at us |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 baseline | 12.112 | 11.893 | 219 | 66 | 47.4 | 156 | 567 | 158 | 0.456 | 36 |
| 2 G2S 3-way + S2R | 12.113 | 11.889 | 224 | 83 | 47.1 | 157 | 564 | 164 | 0.465 | 41 |
| 3a baseline + SM stagger | 12.114 | 11.893 | 222 | 74 | 46.8 | 150 | 561 | 150 | 0.454 | 40 |
| 3b G2S/S2R + SM stagger | 12.112 | 11.887 | 224 | 56 | 47.3 | 138 | 566 | 139 | 0.469 | 29 |
