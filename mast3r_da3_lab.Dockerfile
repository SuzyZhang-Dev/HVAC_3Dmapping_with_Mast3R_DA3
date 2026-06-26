# Base image: Official NVIDIA image with PyTorch + CUDA pre-installed
# Check CUDA version with nvidia-smi and update the tag if needed
# Available tags: https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch
FROM nvcr.io/nvidia/pytorch:24.01-py3

ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    MAST3R_ROOT=/app/third_party/mast3r \
    DA3_ROOT=/app/third_party/da3 \
    HF_HOME=/cache/huggingface

# System dependencies
RUN apt-get update && apt-get install -y \
    git \
    libglib2.0-0 \
    libgl1-mesa-glx \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install mast3r + dust3r dependencies
# Filter out torch, already provided by base image
COPY third_party/mast3r/dust3r/requirements.txt /tmp/dust3r_req.txt
COPY third_party/mast3r/requirements.txt /tmp/mast3r_req.txt
RUN grep -iv "^torch" /tmp/dust3r_req.txt | pip install --no-cache-dir -r /dev/stdin
RUN grep -iv "^torch" /tmp/mast3r_req.txt | pip install --no-cache-dir -r /dev/stdin

# Install da3 dependencies
# Filter out torch, xformers, pycolmap, faiss-gpu — installed separately below
COPY third_party/da3/requirements.txt /tmp/da3_req.txt
COPY third_party/da3/da3_streaming/requirements.txt /tmp/da3_streaming_req.txt
RUN grep -iv "^torch\|^xformers\|^pycolmap\|^faiss-gpu" /tmp/da3_req.txt \
    | pip install --no-cache-dir -r /dev/stdin
RUN grep -iv "^torch\|^xformers\|^pycolmap\|^faiss-gpu" /tmp/da3_streaming_req.txt \
    | pip install --no-cache-dir -r /dev/stdin

# Install CUDA-dependent packages
RUN pip install --no-cache-dir xformers
RUN pip install --no-cache-dir faiss-gpu
RUN pip install --no-cache-dir pycolmap

# Pipeline dependencies (back-projection + evaluation)
RUN pip install --no-cache-dir open3d matplotlib

# Copy source code
COPY third_party/ /app/third_party/
COPY HVAC_Mapping/ /app/HVAC_Mapping/

# Build MASt3R CUDA extensions
WORKDIR /app/third_party/mast3r/dust3r/croco/models/curope
RUN python setup.py build_ext --inplace

# Install third_party libraries in editable mode
ENV PYTHONPATH="/app/third_party/mast3r/dust3r:${PYTHONPATH}"
RUN pip install --no-cache-dir -e /app/third_party/mast3r
RUN pip install --no-cache-dir -e /app/third_party/da3

WORKDIR /app/HVAC_Mapping

CMD ["bash"]