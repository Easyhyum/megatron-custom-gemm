NVIDIA GeForce RTX 5090  GEMM upgate: isolated launch (50 ms idle before it), 4 stagger cases

0-1000 us after the start; lines = 4 us moving average; markers = lowest voltage / highest current, power, dI/dt of each case; one launch per case (single shot)

| case | idle V | V min | drop mV | at us | I max A | at us | P max W | at us | dI/dt max A/us | at us |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 baseline | 12.110 | 11.882 | 228 | 69 | 52.6 | 498 | 631 | 510 | 0.477 | 42 |
| 2 G2S 3-way + S2R | 12.113 | 11.882 | 230 | 77 | 53.3 | 891 | 639 | 892 | 0.474 | 35 |
| 3a baseline + SM stagger | 12.110 | 11.882 | 227 | 98 | 53.0 | 705 | 636 | 706 | 0.468 | 41 |
| 3b G2S/S2R + SM stagger | 12.105 | 11.872 | 233 | 68 | 52.7 | 704 | 632 | 702 | 0.478 | 41 |
