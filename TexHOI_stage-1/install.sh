#!/usr/bin/env bash
# Build the CUDA/C++ dependencies of stage 1 inside the texhoi_stage1 env.
# Needs a CUDA 11.1 toolkit (nvcc) matching torch==1.9.1+cu111; set CUDA_HOME if it is not found.
set -euo pipefail
cd "$(dirname "$0")"

python -c "import torch; assert torch.__version__.startswith('1.9.1'), torch.__version__"

# Built from source against the installed torch (no prebuilt wheels for this torch/CUDA pair).
pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.4"
IGNORE_TORCH_VER=1 pip install --no-build-isolation "git+https://github.com/NVIDIAGameWorks/kaolin.git@v0.10.0"

# libmise (mesh extraction, from Occupancy Networks via HOLD)
cd code
python setup.py build_ext --inplace

python -c "import pytorch3d, kaolin; from src.libmise import mise; print('stage-1 environment OK')"
