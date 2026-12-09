# Oscilloscope test setups

Two configurations of the throttled GEMM kernel, each with the same two tests.

| folder | kernel | SM stagger |
|---|---|---|
| `g2s3_s2r/` | G2S 3-way split + S2R spread (`--stagger 82003`) | off |
| `g2s3_s2r_sm/` | same | on: O-proj 0.10 us, down 0.20 us, up+gate 1.0 us, LM head 12 us per group of 16 SMs |

Tests (per operation: `oproj`, `down`, `upgate`, `lmhead`):

- `single`: 5 s continuous warm-up, then 100 launches with 50 ms idle before each. Reports max / mean / median / min TFLOPS.
- `burst`: 80 s of continuous launches. Reports per-second TFLOPS, clock, power, temperature.

```
./g2s3_s2r/run.sh                    # all operations, both tests
./g2s3_s2r_sm/run.sh upgate single   # one operation, one test
RUNS=1000 IDLE_MS=50 ./g2s3_s2r_sm/run.sh lmhead single
BURST_SEC=30 PAUSE_SEC=20 ./g2s3_s2r/run.sh all burst
```

Logs go to `<folder>/logs/<timestamp>/<op>_<test>.log`. Each test is preceded by a cuBLAS check
(a few launches) and the bench's own short timing pass, and followed by `PAUSE_SEC` (default 10 s) of idle.
Uses `build/throttle_bench` and GPU 0 unless `BENCH` / `GPU` are set.
Shapes are M=8192 tokens (Llama-3.2-1B, hidden 2048); the LM-head vocab 128256 is an assumption.
