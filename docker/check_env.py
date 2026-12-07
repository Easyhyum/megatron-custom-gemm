#!/usr/bin/env python3
"""Quick sanity check: GPUs, SM120 support, build limits, TE / Megatron-Core."""
import os
import torch

print(f"torch            : {torch.__version__} (CUDA {torch.version.cuda})")
print(f"arch list        : {torch.cuda.get_arch_list()}")
n = torch.cuda.device_count()
print(f"GPUs             : {n}")
for i in range(n):
    p = torch.cuda.get_device_properties(i)
    print(f"  [{i}] {p.name}  sm_{p.major}{p.minor}  {p.total_memory/2**30:.1f} GiB  SMs={p.multi_processor_count}")
if n >= 2:
    print(f"P2P 0<->1        : {torch.cuda.can_device_access_peer(0, 1)}")

for k in ["MAX_JOBS", "NVTE_BUILD_THREADS_PER_JOB", "CMAKE_BUILD_PARALLEL_LEVEL", "MAKEFLAGS", "UV_CONCURRENT_BUILDS"]:
    print(f"{k:27s}: {os.environ.get(k)}")

try:
    import transformer_engine as te
    import transformer_engine.pytorch as tep
    print(f"TransformerEngine: {te.__version__}")
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    lin = tep.Linear(4096, 4096, params_dtype=torch.bfloat16).cuda()
    y = lin(x)
    print("TE BF16 Linear   : OK")
    try:
        from transformer_engine.common.recipe import DelayedScaling
        with tep.fp8_autocast(enabled=True, fp8_recipe=DelayedScaling()):
            y = lin(x)
        print("TE FP8 Linear    : OK")
    except Exception as e:
        print(f"TE FP8 Linear    : FAILED ({type(e).__name__}: {e})")
except Exception as e:
    print(f"TransformerEngine: import failed ({e})")

try:
    import megatron.core as mc
    print(f"megatron-core    : {getattr(mc, '__version__', 'unknown')}")
except Exception as e:
    print(f"megatron-core    : import failed ({e})")
