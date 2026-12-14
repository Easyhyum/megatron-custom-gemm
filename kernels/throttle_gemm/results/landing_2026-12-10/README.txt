G2S landing (arrival) distribution of 17 settings, 4 shapes, 3 clocks (default, 2000 MHz lock, 1850 MHz lock), 3 runs each.
GPU 0, 2026-12-10, build_n0/n0_bench (TG_ONLY=3), trace builds = --stagger + 100000.
data/<clock>/<M,N,K>/<stagger>_<c-evict>/<run>/bw_<stagger>.npz : F[part][48 bins of 1/16 k-block from -0.5], ti (issue time), per (k-block ticks)
  reduced from the raw bw_*.bin by reduce.py (scripts/bw_landing.py load()); raw files were deleted (up to 262 MB each).
run.sh : before every run waits until no other compute process is on GPU 0; a run during which another pid was seen
  (0.3 s sampling) was discarded and repeated (happened twice: see data/*/wait.log).
Figures and tables: results/report_2026-12-09/landing.html (generator scripts/report_2026-12-09/p5.py).
The GPU clock lock was released at the end (nvidia-smi -i 0 -rgc).
