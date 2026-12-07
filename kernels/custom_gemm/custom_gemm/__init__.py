"""Custom GEMM hooks for Megatron-LM linear layers.

Environment switches (read on every call, so they can be toggled per run):
  CUSTOM_GEMM=0        -> plain torch.matmul (baseline, no extension needed)
  CUSTOM_GEMM_CHECK=1  -> compare against torch.matmul and warn on mismatch
  CUSTOM_GEMM_LOG=1    -> print each distinct (kind, M, N, K, layout) once
"""
import os
import torch

try:
    from . import _C
except ImportError:  # extension not built yet
    _C = None


@torch.library.custom_op("custom_gemm::mm", mutates_args=())
def _mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _C.gemm_bf16(a, b)


@_mm.register_fake
def _(a, b):
    return a.new_empty((a.shape[0], b.shape[1]))


_seen = set()


def _layout(t):
    return "R" if t.stride(-1) == 1 else "C"


def _mm2d(kind, a, b):
    """C = a @ b for 2-D a, b (either may be a transposed view)."""
    if os.environ.get("CUSTOM_GEMM", "1") == "0" or _C is None or a.dtype != torch.bfloat16:
        return torch.matmul(a, b)

    if os.environ.get("CUSTOM_GEMM_LOG") == "1":
        key = (kind, a.shape[0], b.shape[1], a.shape[1], _layout(a) + _layout(b))
        if key not in _seen:
            _seen.add(key)
            print(f"[custom_gemm] {kind:5s} M={key[1]} N={key[2]} K={key[3]} layout={key[4]}", flush=True)

    c = _mm(a, b)

    if os.environ.get("CUSTOM_GEMM_CHECK") == "1":
        ref = torch.matmul(a, b)
        err = (c.float() - ref.float()).abs().max().item()
        scale = ref.float().abs().max().item() + 1e-6
        if err / scale > 1e-2:
            print(f"[custom_gemm] WARNING {kind} rel max err {err/scale:.3e} shape {tuple(c.shape)}", flush=True)
    return c


def _flat(t):
    return t.reshape(-1, t.shape[-1])


# ---- the three Megatron GEMMs -------------------------------------------------
# Megatron weight W is [out, in]; activations are [s, b, h] or [T, h].

def fwd(x, w):
    """Y = X @ W^T   (replaces torch.matmul(input, weight.t()))"""
    y = _mm2d("fwd", _flat(x), w.t())
    return y.view(*x.shape[:-1], w.shape[0])


def dgrad(dy, w):
    """dX = dY @ W   (replaces grad_output.matmul(weight))"""
    dx = _mm2d("dgrad", _flat(dy), w)
    return dx.view(*dy.shape[:-1], w.shape[1])


def wgrad(dy, x):
    """dW = dY^T @ X (replaces grad_output.t().matmul(total_input))"""
    return _mm2d("wgrad", _flat(dy).t(), _flat(x))


def self_test():
    torch.manual_seed(0)
    T, din, dout = 4096, 2048, 8192
    x = torch.randn(T, din, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(dout, din, device="cuda", dtype=torch.bfloat16) * 0.02
    dy = torch.randn(T, dout, device="cuda", dtype=torch.bfloat16)
    for name, got, ref in [
        ("fwd", fwd(x, w), x @ w.t()),
        ("dgrad", dgrad(dy, w), dy @ w),
        ("wgrad", wgrad(dy, x), dy.t() @ x),
    ]:
        rel = ((got.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
        print(f"[custom_gemm] self_test {name:5s} shape={tuple(got.shape)} rel_err={rel:.2e} "
              f"{'OK' if rel < 1e-2 else 'FAIL'}")
    print(f"[custom_gemm] extension loaded: {_C is not None}")
