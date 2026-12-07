# megatron-custom-gemm

Megatron-LM 학습에서 linear layer GEMM(fwd / dgrad / wgrad)을 SM120(RTX PRO 6000 Blackwell)용 custom kernel로 교체하는 실험 환경.

## 구성

| 경로 | 내용 |
|---|---|
| `Megatron-LM/` | git submodule (`Easyhyum/Megatron-LM` fork). `layers.py` 수정은 fork의 `custom-gemm` 브랜치에 커밋 |
| `kernels/custom_gemm/` | custom GEMM PyTorch extension (CUTLASS / CUDA) |
| `docker/` | Dockerfile, 컨테이너 내부 스크립트 (`check_env.py`, `dev_setup.sh`) |
| `scripts/` | 호스트 스크립트 (`build.sh`, `run.sh`) |
| `experiments/` | 실험 실행 스크립트·설정 (결과물은 git 제외) |
| `docs/SETUP.md` | 처음부터 따라 하는 설치 순서 |
| `docs/MEGATRON_PATCH.md` | Megatron에 hook을 거는 방법 |
| `docs/HANDOFF_throttled_gemm.md` | 배율 조절 GEMM 커널 작업 지시서 (profile → 구현) |

데이터와 체크포인트는 repo 밖(`~/megatron/data`, `~/megatron/checkpoints`)에 둔다.

## 환경

- 호스트: Driver 595.99.02 (CUDA 13.2), Docker 29.2.1, NVIDIA Container Toolkit 1.19.1
- 이미지: `nvcr.io/nvidia/pytorch:26.04-py3` (CUDA 13.2.x)
- Megatron-LM: `2d7060f44` (2026-07-08, 개발 기준 이미지가 26.04였던 마지막 커밋) 위의 `custom-gemm` 브랜치
- 빌드/컴파일 병렬도는 항상 4 이하 (`MAX_JOBS=4`, `NVTE_BUILD_THREADS_PER_JOB=1`, `CMAKE_BUILD_PARALLEL_LEVEL=4`, `MAKEFLAGS=-j4`, `UV_CONCURRENT_BUILDS=1`)

## 사용법

```bash
git clone --recurse-submodules https://github.com/Easyhyum/megatron-custom-gemm.git
cd megatron-custom-gemm
scripts/build.sh                    # 이미지 빌드 (Megatron 의존성 = submodule commit)
scripts/run.sh                      # GPU 3번으로 dev 컨테이너 진입 (재실행 시 재접속)

# 컨테이너 안
python /usr/local/bin/check_env.py
dev_setup.sh                        # dataset helpers + custom_gemm 빌드 (C++/CUDA 수정 후 재실행)
bash /workspace/experiments/smoke_test.sh
```

## Megatron 수정 관리

```bash
cd Megatron-LM
git checkout -b custom-gemm         # fork 안의 작업 브랜치
# layers.py 수정 (docs/MEGATRON_PATCH.md)
git commit -am "Route linear GEMMs through custom_gemm"
git push origin custom-gemm
cd .. && git add Megatron-LM && git commit -m "Bump Megatron-LM"   # 상위 repo에 commit 고정
```
