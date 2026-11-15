#!/usr/bin/env bash
# Run only inside a CPU allocation on the selected compute node.
set -euo pipefail
test "$(hostname -s)" = arwen
RUN_ROOT=/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z
NODE_ROOT=/local_storage/users/hongen/infraocc-prosdocc/prosd_20261115T015944Z
ENV_PREFIX=/Midgard/home/hongen/miniforge3/envs/infraocc-prosdocc
MAMBA=/Midgard/home/hongen/miniforge3/bin/mamba
mkdir -p "$NODE_ROOT/tmp" "$NODE_ROOT/pip-cache" "$NODE_ROOT/build"
export TMPDIR="$NODE_ROOT/tmp" PIP_CACHE_DIR="$NODE_ROOT/pip-cache"
export CUDA_HOME="$ENV_PREFIX" CUDACXX="$ENV_PREFIX/bin/nvcc"
export TORCH_CUDA_ARCH_LIST=8.6 MAX_JOBS=4
if [[ ! -x "$ENV_PREFIX/bin/python" ]]; then
  test ! -e "$ENV_PREFIX" || { printf '%s\n' 'Unexpected existing environment'; exit 2; }
  "$MAMBA" create -y -p "$ENV_PREFIX" -c conda-forge -c nvidia \
    python=3.9 pip 'cuda-nvcc=12.8' 'cuda-cudart-dev=12.8' 'cuda-driver-dev=12.8' 'cuda-cccl=12.8' 'gxx_linux-64=12'
fi
export PATH="$ENV_PREFIX/bin:$PATH"
export CC="$ENV_PREFIX/bin/x86_64-conda-linux-gnu-cc"
export CXX="$ENV_PREFIX/bin/x86_64-conda-linux-gnu-c++"
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install numpy==1.26.4 numba==0.60.0 ninja setuptools==59.5.0 wheel \
  yapf==0.40.1 addict packaging Pillow pyyaml termcolor tqdm scipy \
  networkx==2.8.8 pyquaternion pycocotools einops tensorboard prettytable \
  terminaltables scikit-image scikit-learn plyfile shapely trimesh==3.23.5 'opencv-python<4.12' \
  'nuscenes-devkit==1.1.11' lyft_dataset_sdk mmengine spconv-cu124
# pip CUDA component headers are outside CUDA_HOME/include. ATen includes
# cuSPARSE/cuBLAS headers even when compiling unrelated MMCV CUDA operators.
CUDA_COMPONENT_INCLUDE=$(python - <<'PY'
from pathlib import Path
import sys
root=Path(sys.prefix)/'lib/python3.9/site-packages/nvidia'
paths=sorted(str(p) for p in root.glob('*/include'))
paths.append(str(Path(sys.prefix)/'targets/x86_64-linux/include'))
print(':'.join(paths))
PY
)
export CPATH="$CUDA_COMPONENT_INCLUDE${CPATH:+:$CPATH}"
if [[ ! -d "$NODE_ROOT/build/mmcv/.git" ]]; then
  git clone --branch v1.7.0 --depth 1 https://github.com/open-mmlab/mmcv.git "$NODE_ROOT/build/mmcv"
fi
cd "$NODE_ROOT/build/mmcv"
# PyTorch 2.7 requires C++17; this changes compilation compatibility only.
python - <<'PY'
from pathlib import Path
p=Path('setup.py')
s=p.read_text().replace('-std=c++14', '-std=c++17')
p.write_text(s)
PY
MMCV_WITH_OPS=1 FORCE_CUDA=1 python setup.py build_ext --inplace
MMCV_WITH_OPS=1 FORCE_CUDA=1 python -m pip install -v -e . --no-build-isolation --no-deps
python -m pip install mmdet==2.28.2 mmsegmentation==0.30.0 mmcls==0.25.0 --no-deps
python -m pip freeze > "$RUN_ROOT/artifacts/environment_initial.txt"
python -m pip check
printf '%s\n' 'ENVIRONMENT_BOOTSTRAP_COMPLETE'
