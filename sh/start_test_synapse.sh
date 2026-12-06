#!/usr/bin/env bash
set -euo pipefail
# 明确指定待测试权重；默认从该权重旁边的 config.json 恢复数据路径。
CONDA_BASE="${CONDA_BASE:-}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
CHECKPOINT="${CHECKPOINT:-${1:-}}"
[[ -f "$CHECKPOINT" ]] || { echo "Set CHECKPOINT to an existing .pth file" >&2; exit 2; }
CHECKPOINT="$(realpath "$CHECKPOINT")"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
source "$SCRIPT_DIR/_conda_env.sh"
activate_simmpnet
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"
cd "$PROJECT_DIR"
mkdir -p logs
LOG_FILE="logs/test_$(date +%Y%m%d%H%M%S)_$$.log"
SAVE_PNG="${SAVE_PNG:-1}" # 与 EMCAD 同款 overlay；磁盘不足时设0，仅保留 NPZ。
SAVE_NIFTI="${SAVE_NIFTI:-0}" # 1额外导出无真实物理空间元数据的 NIfTI。
args=(--checkpoint "$CHECKPOINT" --save_png "$SAVE_PNG" --save_nifti "$SAVE_NIFTI")
[[ -z "${VOLUME_PATH:-}" ]] || args+=(--volume_path "$VOLUME_PATH")
[[ -z "${LIST_DIR:-}" ]] || args+=(--list_dir "$LIST_DIR")
nohup python -u test_synapse.py "${args[@]}" > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$LOG_FILE.pid"
echo "PID=$PID LOG_FILE=$LOG_FILE"
