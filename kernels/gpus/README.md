# gpus/: GPU 모델별 폴더

코드(커널, bench, 실행 스크립트)는 모든 GPU가 같이 쓰고, GPU마다 다른 값(SM 수, 메모리 크기)은 실행할 때 장치에서 읽는다.
이 폴더에는 **GPU 모델 하나에만 해당하는 것**만 둔다. 실행 스크립트가 `common/gpu_env.sh`를 불러 `nvidia-smi`의 GPU 이름에서
폴더 이름을 정하고(`NVIDIA GeForce RTX 5090` → `rtx5090`), 없으면 만든다.

```
gpus/<tag>/
    config.sh                                  이 GPU에서 맞춘 값 (없으면 스크립트 기본값)
    attention/spike_check/results/             spike_check 실험 결과와 스코프 파형
    attention/spike_check/sizes.txt            (선택) 이 GPU 전용 크기 목록. 없으면 spike_check/sizes.txt
    throttle_gemm/scope_stagger/<설정>/logs/    scope_stagger 로그
    throttle_gemm/scope_wave_align/<설정>/logs/ scope_wave_align 로그
```

| 공통 파일 | 역할 |
|---|---|
| `common/gpu_env.sh` | GPU 이름, 폴더 이름(`GPU_TAG`), 메모리, `GPU_DIR`를 정하고 `config.sh`를 읽는다 |
| `common/dsox_capture.py` | Keysight DSOX1202A 파형 1회 캡처 (CH1 전압, CH2 전류) |

2026-12-11까지의 RTX PRO 6000 Blackwell 결과는 옮기지 않았고 원래 자리(`attention/spike_check/results/`, `throttle_gemm/results/`)에 있다.
