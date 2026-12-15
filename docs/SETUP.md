# 설치 순서 (처음부터)

대상: Ubuntu 서버, RTX PRO 6000 Blackwell × 4, GitHub 계정 `Easyhyum`.
모든 빌드와 컴파일은 병렬도 4 이하로 돈다. 이미지와 스크립트에 이미 설정되어 있다.

## 0. 호스트 확인 (완료된 상태)

| 항목 | 확인된 값 (2026-12-03) |
|---|---|
| NVIDIA 드라이버 | 595.99.02 (CUDA 13.2까지 지원) |
| Docker | 29.2.1 |
| NVIDIA Container Toolkit | 1.19.1 |

호스트에는 CUDA 툴킷을 설치하지 않는다. 툴킷, PyTorch, Transformer Engine은 이미지 안의 것을 쓴다.

컨테이너에서 GPU가 보이는지 한 번 확인한다.

```bash
docker run --rm --gpus '"device=0"' ubuntu nvidia-smi
```

## 1. GitHub 준비 (웹에서)

1. `NVIDIA/Megatron-LM`을 fork해서 `Easyhyum/Megatron-LM`을 만든다.
2. 빈 repo `Easyhyum/megatron-custom-gemm`을 만든다. README, .gitignore, license는 추가하지 않는다.

서버에서 push하려면 인증이 필요하다. SSH 키를 GitHub에 등록했다면 아래 URL을 `git@github.com:Easyhyum/...` 형태로 바꾼다. HTTPS를 쓰면 personal access token을 입력한다.

## 2. repo 만들기 (서버에서)

```bash
git config --global user.name  "<이름>"
git config --global user.email "<GitHub 이메일>"

mkdir -p ~/megatron && cd ~/megatron
unzip ~/megatron-custom-gemm.zip          # zip을 둔 경로에 맞게 수정
cd megatron-custom-gemm
git init -b main

# Megatron-LM fork를 submodule로 연결
git submodule add https://github.com/Easyhyum/Megatron-LM.git Megatron-LM
git -C Megatron-LM remote add upstream https://github.com/NVIDIA/Megatron-LM.git
```

### Megatron 버전 고르기

드라이버(CUDA 13.2)로 쓸 수 있는 이미지는 26.03 ~ 26.05이다. Megatron의 개발 기준 이미지(`docker/.ngc_version.dev`)는 26.04에서 바로 26.06으로 넘어갔으므로, 이미지는 26.04로 하고 Megatron은 기준 이미지가 26.04였던 마지막 커밋을 쓴다.

| Megatron 커밋 | 날짜 | 기준 이미지 |
|---|---|---|
| `5fe3f0665` | 2026-05-07 | 26.04로 변경 |
| `2d7060f44` | 2026-07-08 | 26.04 (마지막) ← 이 커밋을 쓴다 |
| `64bee49c9` | 2026-07-08 | 26.06으로 변경 |

```bash
cd Megatron-LM
git checkout 2d7060f44fc9e5726ba5756c5e24beb82b6ca233
git checkout -b custom-gemm
git push -u origin custom-gemm            # 이미지 빌드가 remote에서 clone하므로 반드시 push
cd ..
```

fork의 `main`(2026-12-05 기준 26.11 이미지 대상)은 CUDA 13.5 계열이라 현재 드라이버에서는 쓰지 않는다. 드라이버를 올리면 이 표를 다시 확인한다 (`git log -p -- docker/.ngc_version.dev`).

### 첫 커밋

```bash
chmod +x scripts/*.sh docker/dev_setup.sh experiments/*.sh
git add .
git commit -m "Initial Megatron custom GEMM dev environment"
git remote add origin https://github.com/Easyhyum/megatron-custom-gemm.git
git push -u origin main
```

## 3. 이미지 빌드

```bash
scripts/build.sh
```

- submodule이 가리키는 커밋으로 Megatron 의존성을 설치한다. 그 커밋이 remote에 없으면 빌드 전에 멈추고 push하라고 알려준다.
- 베이스 이미지가 수십 GB라서 첫 pull이 오래 걸린다.
- 기본으로 `training` extra만 설치해서 이미지에 들어 있는 Transformer Engine을 그대로 쓴다. `dev` extra가 필요하면 `MCORE_EXTRAS=training,dev scripts/build.sh`. 이때 패키지가 많이 추가되고 Transformer Engine을 새로 빌드할 수 있다 (4 job으로 20분 이상).
- CUTLASS는 기본이 upstream `main`이다. 버전을 고정하려면 `CUTLASS_REF=<태그> scripts/build.sh`. v4.3.4와 CUDA 13.1 조합에서 79a 예제가 죽은 적이 있으니, 쓰는 태그를 README에 적어 둔다.

## 4. 컨테이너 실행

먼저 쓸 GPU가 비어 있는지 본다. 2026-12-03에는 1번과 3번이 다른 작업에 쓰이고 있었다.

```bash
nvidia-smi
scripts/run.sh                                         # 기본: GPU 3번
GPUS='"device=2"' NAME=easyhyum-megatron-gemm-g2 scripts/run.sh  # 다른 GPU를 쓸 때
```

- 컨테이너는 지워지지 않는다. 같은 명령을 다시 실행하면 기존 컨테이너에 붙는다.
- `Megatron-LM/`, `kernels/`, `experiments/`는 호스트의 repo가 그대로 연결된다. 수정과 git 작업은 호스트에서 한다.
- 컨테이너 안에서는 고른 GPU가 `cuda:0`으로 보인다.
- 데이터와 체크포인트는 repo 밖의 `~/megatron/data`, `~/megatron/checkpoints`에 둔다.
- Hugging Face 모델은 개인 `~/.cache/huggingface`가 아니라 서버 공용 폴더 `/data/models`에 받는다.
  `scripts/run.sh`가 이 폴더를 컨테이너의 같은 경로에 마운트하고 `HF_HUB_CACHE=/data/models`를 설정한다 (다른 폴더는 `MODEL_DIR=...`).
  로그인 토큰은 공용 폴더에 쓰이지 않도록 `~/.cache/huggingface`에 그대로 둔다.
  이미 만든 컨테이너에는 적용되지 않으므로 `docker rm <이름>` 후 다시 실행한다.
- GPU나 마운트를 바꾸려면 `docker rm easyhyum-megatron-gemm`로 지우고 다시 만든다.

## 5. 컨테이너 안에서 초기 설정

```bash
python /usr/local/bin/check_env.py     # GPU, sm_120, 빌드 제한, TE BF16/FP8, megatron-core 확인
dev_setup.sh                           # dataset helper와 custom_gemm 확장 빌드 (4 job)
```

`dev_setup.sh` 끝의 self_test에서 fwd, dgrad, wgrad가 모두 OK여야 한다. 커널 자리가 아직 cuBLAS fallback이라 지금은 OK가 정상이다.

## 6. Megatron에 custom GEMM 연결

호스트에서 `Megatron-LM/megatron/core/tensor_parallel/layers.py`의 세 줄을 바꾼다. 정확한 위치와 바꿀 코드는 `docs/MEGATRON_PATCH.md`에 있다.

컨테이너에서 확인한다.

```bash
CUSTOM_GEMM=0 bash /workspace/experiments/smoke_test.sh        # baseline, loss 기록
bash /workspace/experiments/smoke_test.sh                      # custom_gemm 경로, [custom_gemm] 로그 확인
CUSTOM_GEMM_CHECK=1 bash /workspace/experiments/smoke_test.sh  # cuBLAS와 오차 비교
```

`[custom_gemm] fwd/dgrad/wgrad ...` 로그가 찍히고 loss가 baseline과 같으면 연결된 것이다. 인자 조합은 Megatron 버전에 따라 다를 수 있으니, 에러가 나면 `experiments/smoke_test.sh`의 인자를 그 버전에 맞게 고친다.

호스트에서 두 repo에 순서대로 커밋한다.

```bash
git -C Megatron-LM commit -am "Route linear GEMMs through custom_gemm"
git -C Megatron-LM push origin custom-gemm
git add Megatron-LM && git commit -m "Bump Megatron-LM: custom_gemm hook" && git push
```

## 7. 커널 작업

`docs/HANDOFF_throttled_gemm.md`를 따른다.

1. **1단계 profile**: `throttle_bench`의 `g2s`, `s2r`, `mma`, `gemm` 모드로 구간별 대역폭과 꺾이는 배율을 재서 `results/slack.json`을 만든다.
2. **2단계 구현**: `--k1`, `--k2` 인자로 배율을 받는 GEMM. sweep으로 처리율과 전력을 기록한다.
3. **3단계 (선택)**: weight 사전 shuffle. 1단계 결과가 도입 조건에 해당할 때만 한다.
4. sweep 결과가 나오면 `kernels/custom_gemm/csrc/gemm_sm120.cu`의 `launch_custom_gemm()`에서 이 커널을 부른다.

## 8. 평소 작업 순서

| 바꾼 것 | 할 일 |
|---|---|
| 커널 C++/CUDA | 컨테이너에서 `dev_setup.sh` 다시 실행 |
| `custom_gemm`의 Python | 바로 반영됨 |
| Megatron 코드 | `Megatron-LM`에서 커밋과 push, 그다음 상위 repo에서 `git add Megatron-LM` 커밋 |
| Megatron 버전 (의존성이 바뀜) | push한 뒤 `scripts/build.sh`, `docker rm easyhyum-megatron-gemm`, `scripts/run.sh` |
| 베이스 이미지나 CUTLASS 버전 | `BASE_IMAGE=... CUTLASS_REF=... scripts/build.sh` 뒤 컨테이너 다시 만들기 |

다른 서버에서 받을 때:

```bash
git clone --recurse-submodules https://github.com/Easyhyum/megatron-custom-gemm.git
```

## 드라이버를 바꿨을 때

`nvidia-smi`의 "CUDA Version" 이하의 CUDA를 쓰는 이미지 태그를 고른다.

| `nvidia-smi`의 CUDA Version | 이미지 태그 |
|---|---|
| 13.2 (현재) | 26.03 ~ 26.05 (26.04 사용) |
| 13.3 | 26.06 ~ 26.07 |
| 13.4 이상 | 26.08 ~ 26.09 |

`sm_120a` 기능은 CUDA 12.9 이상이 필요하므로 25.04보다 낮은 태그는 쓰지 않는다. 태그를 바꾸면 Megatron 버전도 그 시기에 맞춰 다시 고른다.
