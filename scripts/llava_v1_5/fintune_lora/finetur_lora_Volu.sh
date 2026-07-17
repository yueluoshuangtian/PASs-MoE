#!/bin/bash
set -o pipefail

export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=False
export PYTHONPATH=/home/houzhiyan/CLMM:$PYTHONPATH
export $(cat .env | xargs -d '\r\n')

# ==== 基本配置 ====
initial_tasks="numglue,art,math,fomc,medical,OCR,science"

order="$1"
method="$2"
hyperparam="$3"
train_ratio=$4

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <order{order1|order2|order3}> <method> <hyperparam>"
  exit 1
fi

eproj_key_lr=5e-3
ewc_lbd=1e8
replay_ratio=0

# ==== 任务顺序 ====
if [[ $order == order1 ]]; then
    tasks="numglue,art,math,fomc,medical,OCR,science"
elif [[ $order == order2 ]]; then
    tasks="science,OCR,medical,fomc,math,art,numglue"
elif [[ "$order" == order3 ]]; then
  tasks="ScienceQA,TextVQA,ImageNet,GQA,VizWiz,Grounding,VQAv2,OCRVQA"
elif [[ "$order" == order4 ]]; then
  tasks="ScienceQA,ImageNet,VizWiz,Grounding,TextVQA,GQA,VQAv2,OCRVQA"
elif [[ $order == order5 ]]; then
    tasks="fomc,art,math,science,numglue,OCR,medical"
elif [[ $order == order6 ]]; then
    tasks="science,medical,fomc,art,math,numglue,OCR"
else
    echo "Unknown order: $order"
    exit 1
fi

# ==== 根据 CL 方法修改超参 ====
if [[ "$method" == eproj ]]; then
  eproj_key_lr="$hyperparam"
elif [[ "$method" == ewc ]] || [[ "$method" == mas ]] || [[ "$method" == *"tir"* ]]; then
  ewc_lbd="$hyperparam"
elif [[ "$method" == replay || "$method" == replay_fixed || "$method" == replay_fixed_same ]]; then
  replay_ratio="$hyperparam"
elif [[ "$method" == lota ]]; then
  lota_ratio="$hyperparam"
fi

# ==== 不论什么 method，都统一设定 output_dir ====
base_output_root="./without_reasoning/llava-v1.5-7b"
output_dir="${base_output_root}/${order}/train_ratio${train_ratio}_${method}_${hyperparam}"
echo "[INFO] output_dir = ${output_dir}"

# 防御：output_dir 为空就直接退出，避免操作根目录
if [[ -z "$output_dir" ]]; then
  echo "[FATAL] output_dir is empty, abort." >&2
  exit 1
fi

# ==== 学习率 ====
if [[ "$method" == eproj ]]; then
  lr=1e-3
else
  lr=2e-5
fi

# ==== 创建输出目录 ====
mkdir -p "$output_dir"
mkdir -p "$output_dir/predictions"

retVal=1

# ==== 训练循环（为处理 OOM 重试）====
while [[ $retVal -ne 0 ]]; do
  port=$(shuf -i25000-30000 -n1)
  echo "Hello,world! (port=$port)"

  deepspeed  --include=localhost:0,1,2,3,4,5,6,7 --master_port "$port" llava/train/train_cl_lora.py \
    --lora_enable True --lora_r 128 --lora_alpha 256 --mm_projector_lr 2e-5 \
    --train_ratio ${train_ratio} \
    --deepspeed ./scripts/zero2.json \
    --model_name_or_path /home/houzhiyan/llava-v1.5-7b \
    --version v1 \
    --initial_tasks "$initial_tasks" \
    --tasks "$tasks" \
    --image_folder /home/houzhiyan/dataset/images \
    --vision_tower /home/houzhiyan/clip-vit-large-patch14-336 \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --image_aspect_ratio pad \
    --group_by_modality_length True \
    --bf16 True \
    --output_dir "$output_dir" \
    --num_train_epochs 3 \
    --per_device_train_batch_size 12 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --evaluation_strategy "no" \
    --save_strategy "no" \
    --save_total_limit 2 \
    --learning_rate "$lr" \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 1536 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --lazy_preprocess True \
    --report_to wandb \
    --cl "$method" \
    --eproj_lbd 1 \
    --eproj_key_lr "$eproj_key_lr" \
    --seed 42 \
    --replay_ratio "$replay_ratio" \
    2>&1 | tee >(sed -r 's/\x1B\[[0-9;]*[mK]//g' >> "$output_dir/log.txt")

  retVal=$?
done

# ==== 清理 CL 状态（按你原来的逻辑）====
if [[ -f "$output_dir/cl_states.bin" ]]; then
  rm "$output_dir/cl_states.bin"
fi
