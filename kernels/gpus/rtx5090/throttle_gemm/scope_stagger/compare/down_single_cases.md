NVIDIA GeForce RTX 5090  GEMM down: isolated launch (50 ms idle before it), 4 stagger cases

0-1000 us after the start; lines = 4 us moving average; markers = lowest voltage / highest current, power, dI/dt of each case; one launch per case (single shot)

| case | idle V | V min | drop mV | at us | I max A | at us | P max W | at us | dI/dt max A/us | at us |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 baseline | 12.112 | 11.869 | 243 | 68 | 57.1 | 999 | 684 | 999 | 0.521 | 37 |
| 2 G2S 3-way + S2R | 12.109 | 11.861 | 248 | 65 | 57.1 | 998 | 684 | 998 | 0.525 | 37 |
| 3a baseline + SM stagger | 12.114 | 11.865 | 249 | 63 | 55.6 | 1000 | 667 | 1000 | 0.526 | 40 |
| 3b G2S/S2R + SM stagger | 12.109 | 11.857 | 252 | 75 | 57.2 | 983 | 686 | 988 | 0.541 | 39 |
