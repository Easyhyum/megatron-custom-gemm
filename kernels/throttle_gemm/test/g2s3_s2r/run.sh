#!/usr/bin/env bash
# G2S 3-way split (span 1.0 k-block) + S2R spread over the full MMA step, NO SM stagger.
STAGGER=82003
declare -A SM_US=( [oproj]=0 [down]=0 [upgate]=0 [lmhead]=0 )
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
