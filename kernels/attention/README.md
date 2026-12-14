# attention 전력 spike 분석

`flash_attn` 2.7.4의 attention 커널(학습 forward, 학습 backward, decode)에서 load와 연산이 시간축에서 어떻게 겹치는지 측정하고,
순간 전력 spike를 줄일 여지를 찾는 작업입니다. 대상은 NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120)입니다.

**먼저 볼 것**: `analysis/index.html` 하나에 모든 분석, 그림, 실험별 report가 들어 있습니다 (내려받아 브라우저로 열면 됨).
Markdown으로는 `analysis/README.md`가 목차입니다.

| 폴더 | 내용 |
|---|---|
| `analysis/` | 분석 기록. revision(r01~)별 `README.md`와 그림, 전체를 합친 `index.html` |
| `results/`, `scripts/` | 그림·표 원본과 그리는 스크립트 |
| `fa_trace/` | 커널에 `clock64` 시각을 심은 추적 빌드, 하니스(`main.cu`, `dec.cu`), 분석 스크립트 |
| `spike_check/` | 오실로스코프용 실험 세트 (세 커널을 크기별로 켜짐/꺼짐 반복) |
| `C0/` | 후보 0: V 대기를 softmax 뒤로 옮긴 커널과 원본 대비 비교 실험 |
| `microbench/` | tensor core 처리량, `exp2` 섞기 micro-benchmark |

## 빌드에 필요한 것

- `flash_attn` 2.7.4의 커널 소스는 이 저장소에 넣지 않았고, 원본과의 차이(`fa_trace/trace.diff`, `C0/changes_a.diff`, `C0/changes_b.diff`)만 있습니다.
  각 `build.sh`가 `make_src.sh`를 불러 원본을 복사하고 diff를 적용합니다.
- 원본 위치는 환경 변수 `FLASH_SRC`로 지정합니다 (기본값: `/opt/pytorch/pytorch/third_party/flash-attention/csrc/flash_attn/src`).
- CUTLASS와 PyTorch 헤더 경로는 빌드 스크립트에 NVIDIA PyTorch 컨테이너 기준으로 적혀 있어, 다른 환경에서는 고쳐야 합니다.
- 10 GB가량의 추적 원본 데이터(`fa_trace/tr/`, `fa_trace/trd/*.bin`)와 실행 파일은 저장소에 없습니다.

`flash_attn`은 BSD 3-Clause 라이선스입니다 (https://github.com/Dao-AILab/flash-attention). diff에는 그 소스의 일부 줄이 포함되어 있습니다.
