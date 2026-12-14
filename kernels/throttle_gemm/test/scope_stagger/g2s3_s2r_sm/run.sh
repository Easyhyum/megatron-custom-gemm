#!/usr/bin/env bash
# G2S 3-way split (span 1.0 k-block) + S2R spread over the full MMA step, WITH SM stagger:
# first-wave CTAs start the main loop in groups of 16 SMs, one group per period (12 groups).
# Periods = largest with < 0.5 % loss (results/sm_stagger_fine_2026-12-08.txt); edit to try others.
STAGGER=82003
declare -A SM_US=( [oproj]=0.10 [down]=0.20 [upgate]=1.0 [lmhead]=12 )
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
