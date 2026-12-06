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
args=(--checkpoint "$CHECKPOINT")
[[ -z "${VOLUME_PATH:-}" ]] || args+=(--volume_path "$VOLUME_PATH")
[[ -z "${LIST_DIR:-}" ]] || args+=(--list_dir "$LIST_DIR")
nohup python -u test_synapse.py "${args[@]}" > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$LOG_FILE.pid"
echo "PID=$PID LOG_FILE=$LOG_FILE"
