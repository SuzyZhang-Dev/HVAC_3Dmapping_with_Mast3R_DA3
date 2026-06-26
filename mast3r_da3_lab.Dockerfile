# IML HVAC Duct Mapping — self-contained backend image (MASt3R + DA3 + Open3D)
# ----------------------------------------------------------------------------
# Builds the whole environment from scratch: it clones MASt3R and DA3 at pinned
# commits, applies our IMU-prior patch to MASt3R, installs all dependencies, and
# bakes in the MASt3R checkpoint. A consumer only needs to clone THIS repo and run
# `docker build`; no local `third_party/` is required.
#
# Requirements: an NVIDIA GPU + nvidia-container-toolkit (MASt3R and DA3 are CUDA).
#   build:  docker build -f mast3r_da3_lab.Dockerfile -t iml-hvac-mapping .
#   run:    docker run --gpus all -it -v /path/to/data:/data iml-hvac-mapping
#
# IMU rotation prior: the patch + my_imu.py are baked in but INERT by default.
# Enable per run with env vars (R_IC is the IMU->camera extrinsic, mandatory):
#   -e MY_IMU=1 -e MY_IMU_EXP=<seg exp dir> -e MY_IMU_RIC=<R_ic.npy>
# ----------------------------------------------------------------------------

# Base image: NVIDIA PyTorch + CUDA. Update the tag to match the host driver if needed.
FROM nvcr.io/nvidia/pytorch:24.01-py3

ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    MAST3R_ROOT=/app/third_party/mast3r \
    DA3_ROOT=/app/third_party/da3 \
    HF_HOME=/cache/huggingface \
    PIP_NO_CACHE_DIR=1

# Pinned dependency versions (the commits this project was validated against)
ARG MAST3R_COMMIT=f5209af
ARG DA3_COMMIT=2c21ea8
ARG MAST3R_CKPT_URL=https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth

# System dependencies
RUN apt-get update && apt-get install -y \
    git wget \
    libglib2.0-0 \
    libgl1-mesa-glx \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Clone vendored deps at pinned commits ────────────────────────────────────
# MASt3R (+ its dust3r/croco submodules), then apply our IMU rotation-prior hooks.
RUN git clone https://github.com/naver/mast3r.git third_party/mast3r \
    && git -C third_party/mast3r checkout ${MAST3R_COMMIT} \
    && git -C third_party/mast3r submodule update --init --recursive

COPY docker/mast3r-imu-prior.patch /tmp/mast3r-imu-prior.patch
RUN git -C third_party/mast3r apply /tmp/mast3r-imu-prior.patch \
    && grep -q "Path-3 IMU rotation-prior hook" third_party/mast3r/mast3r/cloud_opt/sparse_ga.py

# DA3 — pinned upstream + a one-line dependency tweak (drop xformers from pyproject;
# it is installed separately below).
RUN git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git third_party/da3 \
    && git -C third_party/da3 checkout ${DA3_COMMIT}
COPY docker/da3-no-xformers.patch /tmp/da3-no-xformers.patch
RUN git -C third_party/da3 apply /tmp/da3-no-xformers.patch

# ── Python dependencies ──────────────────────────────────────────────────────
# torch ships in the base image; filter it (and a few CUDA pkgs) out of the
# requirement files and install those separately below.
RUN grep -iv "^torch" third_party/mast3r/dust3r/requirements.txt | pip install -r /dev/stdin
RUN grep -iv "^torch" third_party/mast3r/requirements.txt        | pip install -r /dev/stdin
RUN grep -iv "^torch\|^xformers\|^pycolmap\|^faiss-gpu" third_party/da3/requirements.txt \
    | pip install -r /dev/stdin
RUN grep -iv "^torch\|^xformers\|^pycolmap\|^faiss-gpu" third_party/da3/da3_streaming/requirements.txt \
    | pip install -r /dev/stdin

# CUDA-dependent packages
RUN pip install xformers faiss-gpu pycolmap
# Pipeline + IMU-prior dependencies (roma is required by my_imu.py)
RUN pip install open3d matplotlib roma

# ── Build MASt3R CUDA extensions ─────────────────────────────────────────────
WORKDIR /app/third_party/mast3r/dust3r/croco/models/curope
RUN python setup.py build_ext --inplace
WORKDIR /app

# Install vendored libraries in editable mode
ENV PYTHONPATH="/app/third_party/mast3r/dust3r:${PYTHONPATH}"
RUN pip install -e third_party/mast3r
RUN pip install -e third_party/da3

# ── MASt3R checkpoint (baked in, ~2.6 GB) ────────────────────────────────────
# DA3 weights are pulled from Hugging Face on first use (needs network at run).
# INCLUDE_CHECKPOINT=0 skips the download (useful for a fast CI build-check); the
# checkpoint can then be mounted or downloaded at run time instead.
ARG INCLUDE_CHECKPOINT=1
RUN mkdir -p third_party/mast3r/checkpoints \
    && if [ "$INCLUDE_CHECKPOINT" = "1" ]; then \
         wget -q ${MAST3R_CKPT_URL} \
           -O third_party/mast3r/checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth ; \
       else echo "INCLUDE_CHECKPOINT=0 — skipping MASt3R checkpoint download" ; fi

# ── This repository's code ───────────────────────────────────────────────────
# Copied last so edits here don't invalidate the dependency layers above.
# script/ holds my_imu.py; put it on PYTHONPATH so MASt3R's patched sparse_ga.py
# can `import my_imu` from any working directory.
COPY . /app/code
ENV PYTHONPATH="/app/code/script:${PYTHONPATH}"
WORKDIR /app/code

CMD ["bash"]
