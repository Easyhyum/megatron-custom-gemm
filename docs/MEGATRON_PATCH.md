# Megatron-LM에 custom GEMM 연결하기

기준 커밋: `2d7060f44fc9e5726ba5756c5e24beb82b6ca233` (2026-07-08). 줄 번호는 이 커밋의 것이다. 다른 커밋에서는 `grep -n "matmul" megatron/core/tensor_parallel/layers.py`로 다시 찾는다.

## 1. 수정할 위치

파일: `megatron/core/tensor_parallel/layers.py`, 클래스 `LinearWithGradAccumulationAndAsyncCommunication` (464행부터).

파일 맨 위에 import를 추가한다.

```python
import custom_gemm
```

| GEMM | 줄 | 원래 코드 | 바꿀 코드 |
|---|---|---|---|
| fwd | 509 | `output = torch.matmul(total_input, weight.t())` | `output = custom_gemm.fwd(total_input, weight)` |
| dgrad | 552 | `grad_input = grad_output.matmul(weight)` | `grad_input = custom_gemm.dgrad(grad_output, weight)` |
| wgrad | 651 | `grad_weight = grad_output.t().matmul(total_input)` | `grad_weight = custom_gemm.wgrad(grad_output, total_input)` |

- QKV, O-proj, MLP up/gate/down, LM head는 모두 `ColumnParallelLinear`나 `RowParallelLinear`를 거쳐 이 클래스로 온다. 위 세 줄만 바꾸면 학습의 linear GEMM 전체가 custom kernel을 거친다.
- 같은 파일의 367, 381, 384행에도 `matmul`이 있다. 이것은 weight를 고정한 채 쓰는 `LinearWithFrozenWeight`의 것이라 사전학습에서는 실행되지 않는다. 바꾸지 않는다.
- 603행의 `torch.matmul(..., out=weight.main_grad)`와 606, 610행의 `wgrad_gemm_accum_fp32/fp16`은 gradient accumulation fusion이 켜졌을 때의 경로다. 아래 옵션으로 끄므로 지금은 바꾸지 않는다.
- attention 내부 연산과 MoE grouped GEMM은 다른 경로라서 여기에 포함되지 않는다.

## 2. 학습할 때 꼭 넣어야 할 옵션

```
--transformer-impl local            # TE Linear(cuBLASLt) 대신 Megatron Column/RowParallelLinear 사용
--no-gradient-accumulation-fusion   # wgrad가 651행(plain matmul)으로 가도록
--disable-bias-linear               # Llama 계열 (bias 없음)
```

- **`--transformer-impl local`이 없으면** linear 레이어가 Transformer Engine 모듈로 만들어진다. 그러면 layers.py를 수정해도 효과가 없다.
- **gradient accumulation fusion이 켜져 있으면** wgrad가 `wgrad_gemm_accum_fp32`로 간다. 이 함수는 FP32 `main_grad`에 바로 누적한다.
  - 나중에 실제 운영 환경과 같은 경로를 재현하려면, C를 FP32로 받아 누적하는 wgrad kernel을 만들어 606행의 호출을 바꾼다.
- **local 구현은 attention도 unfused다.** flash attention이 아니어서 attention 시간이 늘어난다.
  - GEMM만 바꾸고 attention은 Transformer Engine 것을 쓰려면 custom layer spec을 만든다. linear는 local, `core_attention`은 `TEDotProductAttention`으로 지정한다.

## 3. 확인 순서

1. `CUSTOM_GEMM=0`으로 baseline을 돌리고 loss를 기록한다.
2. `CUSTOM_GEMM=1 CUSTOM_GEMM_LOG=1`로 돌려서 모든 (M, N, K, layout)이 출력되는지 본다. 출력되면 모든 GEMM이 hook을 거친 것이다.
3. `CUSTOM_GEMM_CHECK=1`로 몇 스텝을 돌려서 cuBLAS 결과와 오차를 비교한다. 이 모드는 느리므로 검증할 때만 쓴다.
4. `nsys`로 kernel 이름을 확인한다. cuBLAS kernel(`*gemm*`, `cutlass*`)이 남아 있으면 해당 layout을 아직 fallback으로 처리하고 있는 것이다.

## 4. kernel이 받아야 하는 layout (A @ B)

| 종류 | A | B | 예: Llama-3.2-1B, T=8192, MLP down |
|---|---|---|---|
| fwd | X [T,in] row-major | Wᵀ (W [out,in]의 transposed view) | M=8192, N=2048, K=8192 |
| dgrad | dY [T,out] row-major | W [out,in] row-major | M=8192, N=8192, K=2048 |
| wgrad | dYᵀ (transposed view) | X [T,in] row-major | M=2048, N=8192, K=8192 |

`gemm_sm120.cu`의 `launch_custom_gemm()`은 아직 구현하지 않은 layout이면 `false`를 반환하고, 그 경우 cuBLAS로 넘어간다. layout 하나씩 구현해 나가면서 바로 학습에 넣어 볼 수 있다.
