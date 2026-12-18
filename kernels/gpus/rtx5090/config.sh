# RTX 5090 (170 SMs, 32 GB, 575 W): parameters that were tuned for this GPU model. Sourced by common/gpu_env.sh.
# Leave a value unset to use the default of the run script (those defaults were measured on the RTX PRO 6000 Blackwell).
#
# throttle_gemm/test/scope_wave_align: wave grid period of ab_blocks at the default clock, in us.
#   Find it with: test/scope_wave_align/run_all.sh align   (shortest value with "late: 0", plus about 5 %)
# GPU_GRID_US=            # not measured on this GPU yet
#
# throttle_gemm/test/scope_stagger: SM stagger period per operation, in us (base_sm, g2s3_s2r_sm).
# declare -A GPU_SM_US=( [oproj]=0.10 [down]=0.20 [upgate]=1.0 [lmhead]=12 )   # not measured on this GPU yet
