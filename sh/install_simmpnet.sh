#!/usr/bin/env bash
set -euo pipefail
# 作者 torch 2.6.0 / numpy 1.24.4 / scipy 1.15.3 / sklearn 1.7.0；Python 3.10 是共同支持区间。
# 3090Ti 支持 cu124；驱动必须满足 CUDA 12.4 wheel 要求。原活跃聚类路径使用 sklearn CPU KMeans。
CONDA_BASE="${CONDA_BASE:-}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
CONDA_CHANNEL="${CONDA_CHANNEL:-https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
if [[ "${1:-}" != "--worker" ]]; then
  mkdir -p "$PROJECT_DIR/logs"
  log="$PROJECT_DIR/logs/install_$(date +%Y%m%d%H%M%S)_$$.log"
  export CONDA_BASE CONDA_ENV_PREFIX PIP_INDEX_URL TORCH_INDEX_URL CONDA_CHANNEL
  nohup bash "$SCRIPT_DIR/install_simmpnet.sh" --worker > "$log" 2>&1 < /dev/null &
  echo "$!" > "$log.pid"
  echo "INSTALL_PID=$! LOG=$log"
  exit 0
fi
source "$SCRIPT_DIR/_conda_env.sh"
if [[ ! -d "$CONDA_ENV_PREFIX/conda-meta" ]]; then
  conda create -y --prefix "$CONDA_ENV_PREFIX" --override-channels -c "$CONDA_CHANNEL" python=3.10 pip
fi
activate_simmpnet
python -m pip install --index-url "$TORCH_INDEX_URL" torch==2.6.0 torchvision==0.21.0
python -m pip install --index-url "$PIP_INDEX_URL" -r "$PROJECT_DIR/requirements.txt"
python -m pip check
cd "$PROJECT_DIR"
python -c 'import torch, faiss, sklearn, ptflops; from lib.networks import SimMPNet; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
