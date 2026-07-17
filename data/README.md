# 数据说明（PASs-MoE）

PASs-MoE 使用 **无 CoT（no Chain-of-Thought）版本**的持续学习数据：训练目标是
**问题→直接答案**（不含 `<think>` 推理过程），这与 MLLM-CTBench 论文用的 CoT 版本不同。

## 仓库已附带（无 CoT，可直接用）
```
data/
├── llava_train_nocot/<task>.json   # 训练：无CoT QA（conversations，答案为直接短答案），7任务共 62,702 条
├── llava_eval/<task>.jsonl         # 推理问句：{question_id, text, image}
└── infer_answers/<task>/...        # 评测金标（逐任务答案）
```
7 个任务：`numglue(MathQA) · art · math(MathVQA) · fomc(EconQA) · medical · OCR · science`。
纯文本任务（numglue/fomc）无图。

> 无 CoT 训练数据由完整 CoT 数据剥离 `<think>…</think>`、仅保留最终答案得到。

## 图片（需自行从 HuggingFace 下载）
图片体积大，未随仓库分发。完整数据集（含 `img.zip`）在 HuggingFace：

**https://huggingface.co/datasets/yueluoshuangtian/MLLM-CITBench**

```bash
huggingface-cli download yueluoshuangtian/MLLM-CITBench --repo-type dataset \
  --local-dir data --include "img.zip"
unzip -q data/img.zip -d data/images     # -> data/images/（image 字段相对此根）
```
下载后 `configs/paths.env` 的 `IMAGE_ROOT` 默认已指向 `data/images`，无需再改。

## 完整 CoT 版本（可选）
若需 CoT 版本训练数据，同样在上面 HF 数据集的 `reasoning_train/` 下（含 `<think>`）。
PASs-MoE 默认用**无 CoT**，如要切换把 `TRAIN_DIR` 指到 CoT 目录即可。

## 路径对接
所有路径在 `configs/paths.env`（均为仓库相对默认，可用环境变量覆盖）：
`TRAIN_DIR`(=data/llava_train_nocot) · `QUESTION_DIR`(=data/llava_eval) ·
`INFER_ANN_DIR`(=data/infer_answers) · `IMAGE_ROOT`(=data/images)。
