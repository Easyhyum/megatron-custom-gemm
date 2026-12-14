#!/usr/bin/env bash
# Baseline: unmodified CUTLASS issue order (--stagger 0), NO SM stagger. Reference for every comparison.
STAGGER=0
declare -A SM_US=( [oproj]=0 [down]=0 [upgate]=0 [lmhead]=0 )
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
