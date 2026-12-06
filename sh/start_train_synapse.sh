#!/usr/bin/env bash
set -euo pipefail
# 参数都允许通过命令前的环境变量覆盖；默认使用作者 256/20/300/1e-4/2222。
# 注意 3090Ti 的真实显存需求尚未测量，BATCH_SIZE=20 是作者代码默认而非保证。
CONDA_BASE="${CONDA_BASE:-}"
CONDA_ENV_PREFIX="${CONDA_ENV_PREFIX:-}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"
SEED="${SEED:-2222}"
IMG_SIZE="${IMG_SIZE:-256}" # 第一编码器固定 256，第二编码器固定 224；入口主动拒绝不兼容尺寸。
BATCH_SIZE="${BATCH_SIZE:-20}" # 单 GPU 每步训练切片数；降低会改变训练统计及 warmup 跨越轮次。
MAX_EPOCHS="${MAX_EPOCHS:-300}" # 完整训练轮数，不改变作者固定学习率机制。
BASE_LR="${BASE_LR:-0.0001}" # AdamW 固定学习率，不擅自启用余弦或多项式衰减。
NUM_WORKERS="${NUM_WORKERS:-8}" # 训练数据加载进程数，测试固定为0以避免反复加载整病例的共享内存压力。
DETERMINISTIC="${DETERMINISTIC:-1}" # cuDNN 确定性配置，不能承诺所有 GPU 算子严格位级复现。
SYNAPSE_TOPK_ENABLED="${SYNAPSE_TOPK_ENABLED:-1}" # 1开启动态前N，0保留 best 策略。
SYNAPSE_TOPK_SIZE="${SYNAPSE_TOPK_SIZE:-5}" # 当前榜单容量，历史入榜权重保留。
SYNAPSE_TOPK_DICE_THRESHOLD="${SYNAPSE_TOPK_DICE_THRESHOLD:-75}" # 百分数门槛，75表示75%。
SAVE_LAST="${SAVE_LAST:-1}" # 作者原本保存末轮；0关闭，1保存含完整指标的末轮。
PROFILE="${PROFILE:-1}" # 作者 ptflops 复杂度统计；0仅跳过统计。
MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-0}" # 0正式训练；非零仅允许 SMOKE 输出路径。
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SHARED_ROOT="$(cd "$PROJECT_DIR/../../../.." && pwd)"
ROOT_PATH="${ROOT_PATH:-$SHARED_ROOT/data/Synapse/train_npz}"
VOLUME_PATH="${VOLUME_PATH:-$SHARED_ROOT/data/Synapse/test_vol_h5}"
LIST_DIR="${LIST_DIR:-$SHARED_ROOT/data/Synapse/lists/lists_Synapse}"
PRETRAINED_DIR="${PRETRAINED_DIR:-$SHARED_ROOT/pretrained_pth/maxvit}"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_DIR/model_pth}"
source "$SCRIPT_DIR/_conda_env.sh"
activate_simmpnet
cd "$PROJECT_DIR"
export CUDA_VISIBLE_DEVICES="$CUDA_DEVICE"
for path in "$ROOT_PATH" "$VOLUME_PATH" "$LIST_DIR"; do [[ -d "$path" ]] || { echo "Missing $path" >&2; exit 2; }; done
for name in train test_vol; do [[ -s "$LIST_DIR/$name.txt" ]] || { echo "Missing $LIST_DIR/$name.txt" >&2; exit 2; }; done
[[ -f "$PRETRAINED_DIR/maxxvit_rmlp_small_rw_256_sw-37e217ff.pth" ]] || { echo "Missing MaxViT pretrained weight" >&2; exit 2; }
[[ "$MAX_EPOCHS" =~ ^[1-9][0-9]*$ && "$BATCH_SIZE" =~ ^[1-9][0-9]*$ && "$SEED" =~ ^[0-9]+$ && "$MAX_TRAIN_BATCHES" =~ ^[0-9]+$ ]] || exit 2
if [[ "$MAX_TRAIN_BATCHES" != 0 && "$(basename "$OUTPUT_DIR")" != SMOKE ]]; then OUTPUT_DIR="$OUTPUT_DIR/SMOKE"; fi
mkdir -p "$PROJECT_DIR/logs"
TS="$(date +%Y%m%d%H%M%S)"
RUN_ID="synapse_seed${SEED}_${TS}_${RANDOM}_$"
RUN_DIR="$OUTPUT_DIR/Synapse/encoder_small/img_$IMG_SIZE/batch_$BATCH_SIZE/epochs_$MAX_EPOCHS/lr_$BASE_LR/seed_$SEED/$RUN_ID"
LOG_FILE="$PROJECT_DIR/logs/train_$RUN_ID.log"
# nohup 子进程与终端分离；队列通过 source 本文件取得真实子进程 PID，再 wait 获得退出状态。
nohup python -u train_synapse.py --root_path "$ROOT_PATH" --volume_path "$VOLUME_PATH" --list_dir "$LIST_DIR" --pretrained_dir "$PRETRAINED_DIR" --run_dir "$RUN_DIR" --output_dir "$OUTPUT_DIR" --seed "$SEED" --img_size "$IMG_SIZE" --batch_size "$BATCH_SIZE" --max_epochs "$MAX_EPOCHS" --base_lr "$BASE_LR" --num_workers "$NUM_WORKERS" --deterministic "$DETERMINISTIC" --synapse_topk_enabled "$SYNAPSE_TOPK_ENABLED" --synapse_topk_size "$SYNAPSE_TOPK_SIZE" --synapse_topk_dice_threshold "$SYNAPSE_TOPK_DICE_THRESHOLD" --save_last "$SAVE_LAST" --profile "$PROFILE" --max_train_batches "$MAX_TRAIN_BATCHES" > "$LOG_FILE" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$LOG_FILE.pid"
echo "PID=$PID LOG_FILE=$LOG_FILE RUN_DIR=$RUN_DIR"
