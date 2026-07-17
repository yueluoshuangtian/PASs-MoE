# PASs-MoE

**Mitigating Misaligned Co-drift among Router and Experts via Pathway Activation Subspaces for Continual Learning**

PASs-MoE addresses router–expert **co-drift** in MoE-based continual instruction tuning of MLLMs,
via **Pathway Activation Subspaces**: multiple full-rank LoRA experts with a subspace-gated router,
plus rank-energy importance + stabilization to keep the router and experts aligned across tasks.
Built on LLaVA-1.5-7B; evaluated on 7 continual tasks over 6 domains.

> **This repo uses the no-CoT (direct-answer) version of the data** — training target is
> question→final answer without `<think>` reasoning. (The CoT version is used by the sister
> benchmark MLLM-CTBench.) See [`data/README.md`](data/README.md).

## Repository layout
```
PASs-MoE/
├── configs/paths.env       # ★ 唯一路径配置（全为仓库相对默认，可用环境变量覆盖）
├── data/                   # 无CoT QA(已附带) + 图片下载说明(data/README.md)
├── requirements/llava.txt  # 环境依赖
├── scripts/train_passmoe.sh# 训练入口（source paths.env）
├── cl_learner/             # CL 方法：moelora(=PASs-MoE) / ewc / mas / lwf / der / l2p / …
├── CoIN/peft/tuners/coinmoelora.py   # MoE-LoRA 层 + 子空间门控路由（Pathway Activation Subspaces）
├── llava/                  # LLaVA-1.5 训练/模型/数据（train/train_cl_lora.py 为主程序）
└── eval_tool/              # LLaVA 逐任务评测（按 `answer:` 抽取；勿与 Qwen 的 <think>/<answer> 混用）
```

## 1. 环境
```bash
conda create -n llava python=3.10 -y && conda activate llava
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install -e .
pip install flash-attn==2.5.* --no-build-isolation
pip install -r requirements/llava.txt
```

## 2. 数据
无 CoT QA 已随仓库附带（`data/llava_train_nocot` / `llava_eval` / `infer_answers`）；
**图片**需从 HuggingFace 下载解压（见 [`data/README.md`](data/README.md)）：
```bash
huggingface-cli download yueluoshuangtian/MLLM-CITBench --repo-type dataset \
  --local-dir data --include "img.zip" && unzip -q data/img.zip -d data/images
```

## 3. 配置路径（★ 唯一入口）
```bash
$EDITOR configs/paths.env      # 只需填 LLAVA_BASE / VISION_TOWER；数据/输出默认已是仓库相对路径
```

## 4. 训练
```bash
# PASs-MoE（moelora）；也可换 none/ewc/mas/lwf/der/l2p
bash scripts/train_passmoe.sh moelora 2 16 1e-4          # <method> <expert_num> <gate_rank> <orth_lambda>
# 冒烟验证链路（0.5%数据/3步）：train_passmoe.sh 里加 --max_steps 3 --train_ratio 0.02

# 一次性跑多个方法的完整顺序 CL（order1 正序 / order2 逆序）：
bash scripts/run_all_methods.sh order1 "moelora none ewc mas lwf der l2p"
```
单次训练为**单启动、进程内顺序过全部任务**（训练→逐任务评测一气呵成，无需在任务/方法间 kill，
不会有 deepspeed 重启卡顿）。任务序 = `configs/paths.env` 的 `TASK_ORDER`（可传第 5 个参数或用 order1/order2 覆盖）。

## 5. 评测
训练脚本在每个任务训练完后自动做逐任务推理 + 评测（LLaVA `eval_tool`，按 `answer:` 抽取，
准确率/ROUGE-L）。产物在 `OUTPUT_ROOT`（已 .gitignore）。

## 说明
- 核心方法 = `cl_learner/moelora.py` + `CoIN/peft/tuners/coinmoelora.py`（子空间门控 MoE-LoRA）。
- CoIN 顺序（order3/4：ScienceQA/TextVQA/… ）依赖额外数据与 `llava/eval` 里的评测器，本仓库默认不包含，需自备。
- 全部路径已参数化为仓库相对（`configs/paths.env`），clone 后填两个 base 模型路径即可跑。
