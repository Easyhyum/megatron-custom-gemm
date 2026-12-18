NVIDIA GeForce RTX 5090  GEMM lmhead: isolated launch (50 ms idle before it), 4 stagger cases

0-1000 us after the start; lines = 4 us moving average; markers = lowest voltage / highest current, power, dI/dt of each case; one launch per case (single shot)

| case | idle V | V min | drop mV | at us | I max A | at us | P max W | at us | dI/dt max A/us | at us |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 baseline | 12.114 | 11.865 | 249 | 106 | 52.2 | 984 | 626 | 994 | 0.536 | 42 |
| 2 G2S 3-way + S2R | 12.120 | 11.866 | 254 | 100 | 52.4 | 611 | 629 | 610 | 0.540 | 34 |
| 3a baseline + SM stagger | 12.117 | 11.881 | 235 | 123 | 52.7 | 578 | 632 | 598 | 0.352 | 79 |
| 3b G2S/S2R + SM stagger | 12.115 | 11.871 | 243 | 115 | 52.3 | 1000 | 627 | 1000 | 0.369 | 75 |
