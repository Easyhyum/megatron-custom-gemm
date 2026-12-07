# Megatron-LM dev image for RTX PRO 6000 Blackwell (SM120)
# All builds/compiles are capped at 4 parallel jobs.
#
# Build:  scripts/build.sh   (pins Megatron to the submodule commit)
# Run:    scripts/run.sh

# Host driver 595.99 reports CUDA 13.2 -> 26.03~26.05 (CUDA 13.2.x).
# 26.04 is the image Megatron-LM itself was developed against at the pinned commit.
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.04-py3
FROM ${BASE_IMAGE}

# Parallel build jobs for every compile step (must stay <= 4)
ARG BUILD_JOBS=4

ARG MEGATRON_REPO=https://github.com/NVIDIA/Megatron-LM.git
# Branch, tag or commit SHA; build.sh passes the submodule commit
ARG MEGATRON_REF=main
# 'training' keeps the Transformer Engine that ships in the NGC image.
# Adding 'dev' or 'te' pulls many extra packages and may rebuild TE (20+ min at 4 jobs).
ARG MCORE_EXTRAS=training
# CUTLASS headers for custom SM120 kernels (pin to a version verified with this CUDA)
ARG CUTLASS_REPO=https://github.com/NVIDIA/cutlass.git
ARG CUTLASS_REF=main

# ---------------------------------------------------------------------------
# Parallel build limits (<= 4 everywhere)
#  - MAX_JOBS                    : torch cpp_extension / ninja, TE, flash-attn, apex
#  - NVTE_BUILD_THREADS_PER_JOB  : nvcc --threads per TE job (1 -> total stays 4)
#  - CMAKE_BUILD_PARALLEL_LEVEL  : cmake --build
#  - MAKEFLAGS                   : make (e.g. Megatron dataset helpers)
#  - UV_CONCURRENT_BUILDS        : uv builds one source package at a time
# Arch is restricted to SM120 only, which also shortens any compile.
# ---------------------------------------------------------------------------
ENV MAX_JOBS=${BUILD_JOBS} \
    NVTE_BUILD_THREADS_PER_JOB=1 \
    CMAKE_BUILD_PARALLEL_LEVEL=${BUILD_JOBS} \
    MAKEFLAGS=-j${BUILD_JOBS} \
    UV_CONCURRENT_BUILDS=1 \
    UV_CONCURRENT_INSTALLS=${BUILD_JOBS} \
    TORCH_CUDA_ARCH_LIST=12.0 \
    NVTE_CUDA_ARCHS=120 \
    UV_SYSTEM_PYTHON=1 \
    UV_BREAK_SYSTEM_PACKAGES=1 \
    UV_LINK_MODE=copy \
    PIP_CONSTRAINT= \
    PYTHONUNBUFFERED=1 \
    CUDA_DEVICE_MAX_CONNECTIONS=1 \
    CUTLASS_PATH=/opt/cutlass \
    PYTHONPATH=/workspace/Megatron-LM

# Basic tools for interactive work
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        git vim tmux htop less wget curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

# CUTLASS (header-only use; nothing is compiled here)
RUN git clone ${CUTLASS_REPO} /opt/cutlass && git -C /opt/cutlass checkout ${CUTLASS_REF}

# Megatron-LM from source (editable) so you can modify kernels/configs in place
WORKDIR /workspace
RUN git clone ${MEGATRON_REPO} Megatron-LM \
    && cd Megatron-LM \
    && git checkout ${MEGATRON_REF}

WORKDIR /workspace/Megatron-LM
# Transformer Engine etc. are prebuilt in NGC; if uv decides to rebuild anything,
# the limits above keep it to 4 jobs.
RUN uv pip install --group build \
    && uv pip install --no-build-isolation -e ".[${MCORE_EXTRAS}]"

# Pre-build Megatron's C++ dataset helpers (otherwise compiled at first run)
RUN if [ -f megatron/core/datasets/Makefile ]; then make -C megatron/core/datasets -j${MAX_JOBS}; fi

# The host's Megatron-LM checkout is bind-mounted over /workspace/Megatron-LM at run time
# (see run.sh). The editable install above only pins the dependencies; keep the host
# checkout on the same MEGATRON_REF.

# Helper scripts
COPY check_env.py /usr/local/bin/check_env.py
COPY dev_setup.sh /usr/local/bin/dev_setup.sh
RUN chmod +x /usr/local/bin/dev_setup.sh

WORKDIR /workspace
CMD ["/bin/bash"]
