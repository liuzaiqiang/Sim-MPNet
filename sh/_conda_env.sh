#!/usr/bin/env bash
# 公共环境解析；显式配置优先，其次利用 conda info --base 识别当前服务器。
# 不依赖某个用户名或固定目录；训练和测试共享同一个环境，防止误用 base。
CONDA_BASE="${CONDA_BASE:-}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-}"
if [[ -z "$CONDA_BASE" ]]; then
  if command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
  else
    for candidate in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/lzqEnvs/miniconda3" /opt/conda /root/miniconda3; do
      if [[ -f "$candidate/etc/profile.d/conda.sh" ]]; then CONDA_BASE="$candidate"; break; fi
    done
  fi
fi
[[ -n "$CONDA_BASE" && -f "$CONDA_BASE/etc/profile.d/conda.sh" ]] || { echo 'Set CONDA_BASE explicitly' >&2; exit 2; }
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-$CONDA_BASE/envs/simmpnet}"
# conda.sh 某些版本访问尚未定义的环境变量，临时关闭 nounset 后再恢复。
set +u
source "$CONDA_BASE/etc/profile.d/conda.sh"
set -u
export CONDA_BASE CONDA_ENV_PREFIX PYTHONNOUSERSITE=1
activate_simmpnet() {
  [[ -d "$CONDA_ENV_PREFIX/conda-meta" ]] || { echo "Missing environment: $CONDA_ENV_PREFIX" >&2; exit 2; }
  set +u
  conda activate "$CONDA_ENV_PREFIX"
  set -u
  echo "Python: $(command -v python); CONDA_ENV_PREFIX=$CONDA_ENV_PREFIX"
}
