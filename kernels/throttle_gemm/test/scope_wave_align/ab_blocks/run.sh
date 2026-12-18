#!/usr/bin/env bash
# A/B inside one launch: every CTA starts its main loop on a common time grid (one wave per GRID_US), and blocks of
# BLOCK waves alternate between aligned (R = 1.00: waves 0-3, 8-11, 16-19) and scattered by up to one k-block
# (R about 0.04: waves 4-7, 12-15, 20-21). The two kinds of block differ in nothing but the k-block phases.
# GRID_US measured 2026-12-11 on the RTX PRO 6000 Blackwell (shortest that works -> value to use):
#   default clock 72 -> 76,   locked 2000 MHz 84 -> 90,   locked 1850 MHz 88 -> 94
# Too short and CTAs miss their grid instant: confirm "late: 0" with the `align` test after any change.
STAGGER=9000000
# Another GPU model needs its own value: set GPU_GRID_US in kernels/gpus/<gpu>/config.sh (found with the `align` test).
source "$(dirname "${BASH_SOURCE[0]}")/../../../../common/gpu_env.sh"
GRID_US="${GRID_US:-${GPU_GRID_US:-76}}"   # override from the environment when the clock is locked
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
