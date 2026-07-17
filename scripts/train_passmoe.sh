#!/usr/bin/env bash
# PASs-MoE 训练入口（相对路径，从 configs/paths.env 读取一切）。
# 用法: bash scripts/train_passmoe.sh <CL_METHOD> [EXPERT_NUM] [GATE_RANK] [ORTH_LAMBDA] [TASKS]
#   CL_METHOD ∈ {moelora(=PASs-MoE), none, ewc, mas, lwf, freeze, replay, der, l2p}
#   TASKS 默认 = paths.env 的 TASK_ORDER（7 个推理任务，无 CoT）
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/configs/paths.env"

METHOD="${1:?need cl_method, e.g. moelora}"
EXPERT_NUM="${2:-2}"; GATE_RANK="${3:-16}"; ORTH_LAMBDA="${4:-1e-4}"
TASKS="${5:-$TASK_ORDER}"
OUT="$OUTPUT_ROOT/${METHOD}_E${EXPERT_NUM}_gr${GATE_RANK}"
mkdir -p "$OUT"
LR=2e-5; [ "$METHOD" = "eproj" ] && LR=1e-3

export WANDB_MODE=offline TOKENIZERS_PARALLELISM=False
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
port=$(shuf -i25000-30000 -n1)

cd "$HERE"
deepspeed --include="localhost:$GPUS" --master_port "$port" llava/train/train_cl_lora.py \
  --lora_enable True --lora_r 128 --lora_alpha 256 --mm_projector_lr 2e-5 \
  --expert_num "$EXPERT_NUM" --gate_rank "$GATE_RANK" --moelora_orth_lambda "$ORTH_LAMBDA" \
  --moelora_importance_top_p 0.4 --moelora_B_reg_scale 0.1 \
  --deepspeed ./scripts/zero2.json \
  --model_name_or_path "$LLAVA_BASE" --version v1 \
  --initial_tasks "$TASKS" --tasks "$TASKS" \
  --data_dir "$TRAIN_DIR" --image_folder "$IMAGE_ROOT" --vision_tower "$VISION_TOWER" \
  --mm_projector_type mlp2x_gelu --mm_vision_select_layer -2 \
  --mm_use_im_start_end False --mm_use_im_patch_token False --image_aspect_ratio pad \
  --group_by_modality_length True --bf16 True --output_dir "$OUT" \
  --num_train_epochs 10 --per_device_train_batch_size 12 --gradient_accumulation_steps 1 \
  --evaluation_strategy no --save_strategy no --learning_rate "$LR" --weight_decay 0. \
  --warmup_ratio 0.03 --lr_scheduler_type cosine --logging_steps 1 --tf32 True \
  --model_max_length 1536 --gradient_checkpointing True --dataloader_num_workers 4 \
  --lazy_preprocess True --report_to none --cl "$METHOD" \
  --eproj_lbd 1 --eproj_key_lr 5e-3 --seed 42 --replay_ratio 0
# 冒烟：加 `--max_steps 3 --train_ratio 0.02` 快速验证链路
