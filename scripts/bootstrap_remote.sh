#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="${1:-$HOME/brep_feature_recognizer}"
mkdir -p "$PROJECT_DIR/.runtime"
cd "$PROJECT_DIR/.runtime"
if [ ! -x bin/micromamba ]; then
  curl --fail --location --retry 3 https://micro.mamba.pm/api/micromamba/linux-64/latest -o micromamba.tar.bz2
  tar -xjf micromamba.tar.bz2 bin/micromamba
fi
export MAMBA_ROOT_PREFIX="$PROJECT_DIR/.runtime/mamba"
bin/micromamba create -y -p "$PROJECT_DIR/.runtime/env" -c conda-forge python=3.11 pythonocc-core pip numpy scipy pytest
"$PROJECT_DIR/.runtime/env/bin/python" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
"$PROJECT_DIR/.runtime/env/bin/python" -m pip install torch-geometric PyYAML trimesh gdown
"$PROJECT_DIR/.runtime/env/bin/python" -c 'import torch; from OCC.Core import STEPControl; print(torch.__version__, torch.cuda.get_device_name())'
