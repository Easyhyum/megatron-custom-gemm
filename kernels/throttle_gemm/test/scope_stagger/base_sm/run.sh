#!/usr/bin/env bash
# Baseline kernel (--stagger 0) WITH SM stagger: separates the effect of the SM stagger from G2S/S2R.
# Same periods as g2s3_s2r_sm; keep the two in step when editing.
STAGGER=0
declare -A SM_US=( [oproj]=0.10 [down]=0.20 [upgate]=1.0 [lmhead]=12 )
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
