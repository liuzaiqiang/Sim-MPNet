#!/usr/bin/env bash
set -euo pipefail
# 允许重复种子，同卡不同队列不加锁；单条队列严格等待上一个真实子进程退出。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
if [[ "${1:-}" != "--worker" ]]; then
  [[ "${1:-}" == synapse && $# -ge 2 ]] || { echo 'Usage: bash sh/run_seed_queue.sh synapse 2222 2222 3407'; exit 2; }
  shift
  for seed in "$@"; do [[ "$seed" =~ ^[0-9]+$ ]] || exit 2; done
  mkdir -p "$PROJECT_DIR/logs"
  log="$PROJECT_DIR/logs/queue_$(date +%Y%m%d%H%M%S)_$$.log"
  nohup bash "$SCRIPT_DIR/run_seed_queue.sh" --worker "$@" > "$log" 2>&1 < /dev/null &
  echo "$!" > "$log.pid"
  echo "QUEUE_PID=$! LOG=$log"
  exit 0
fi
shift
ACTIVE_PID=""
trap 'if [[ -n "$ACTIVE_PID" ]]; then kill -TERM "$ACTIVE_PID" 2>/dev/null || true; wait "$ACTIVE_PID" || true; fi; exit 130' TERM INT
for requested_seed in "$@"; do
  export SEED="$requested_seed"
  echo "Starting seed=$SEED at $(date)"
  source "$SCRIPT_DIR/start_train_synapse.sh"
  ACTIVE_PID="$PID"
  if wait "$ACTIVE_PID"; then
    echo "Completed seed=$SEED at $(date)"
  else
    rc=$?
    echo "Failed seed=$SEED exit=$rc"
    exit "$rc"
  fi
  ACTIVE_PID=""
done
