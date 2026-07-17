"""
Unified evaluation script (robust version)

目标：
- 适配持续学习/任务序列实验的统一评测
- 支持任务目录不连续（如 1,2,4,5...）
- 支持缺失预测文件（缺失则保持 NaN，而不是 0）
- tasks_list 由全局扫描预测文件名得到（避免只看某一轮）
- 可用 pandas 美观打印 accuracy 矩阵

目录约定（示例）：
exp_root/
  1/
    predictions/
      1-scienceqa.jsonl
      2-textvqa.jsonl
    evaluations/   # 自动生成，与 predictions 同结构
  2/
    predictions/
      ...
"""

import os
import sys
import glob
import re
import json
from tqdm import tqdm
import numpy as np

# 可选：用 pandas 更好看地打印矩阵
try:
    import pandas as pd
except Exception:
    pd = None

# =============================================================================
# 1) Import evaluators：把旧评测工具/CoIN评测工具加入 sys.path 并 import
# =============================================================================
OLD_EVAL_DIR = "/home/houzhiyan/dataset/llava/new_eval_tool"
if OLD_EVAL_DIR not in sys.path:
    sys.path.insert(0, OLD_EVAL_DIR)

import evaluate_art_long_sentences
import evaluate_FOMC
import evaluate_math
import evaluate_numglue
import evaluate_object
import evaluate_science
import evaluate_medical_long_sentences
import evaluate_ocr

COIN_EVAL_DIR = "/home/houzhiyan/dataset/CoIN/eval"
if COIN_EVAL_DIR not in sys.path:
    sys.path.insert(0, COIN_EVAL_DIR)

import eval_science_qa
import eval_textvqa
import eval_ImagetNet
import eval_gqa
import eval_vizwiz
import eval_grounding
import eval_vqav2
import eval_ocrvqa


# =============================================================================
# 2) Annotation dict：任务名 -> 标注文件路径
#    注意：后面会统一转成小写 key：ANN_PATH
# =============================================================================
annotation_file_dict = {
    "numglue": "/home/houzhiyan/dataset/llava/infer_answers/numglue/NumGLUE_test_answer.json",
    "art": "/home/houzhiyan/dataset/llava/infer_answers/art/test_infer_answer.json",
    "math": "/home/houzhiyan/dataset/llava/infer_answers/math/test_infer_answer.json",
    "fomc": "/home/houzhiyan/dataset/llava/infer_answers/fomc/test_infer_answer.json",
    "medical": "/home/houzhiyan/dataset/llava/infer_answers/medical/test_infer_answer.json",
    "OCR": "/home/houzhiyan/dataset/llava/infer_answers/ocr/test_infer_use_reasoning.json",
    "science": "/home/houzhiyan/dataset/llava/infer_answers/science/test_ann_infer_answer.json",
    "ScienceQA": "/home/houzhiyan/dataset/CoIN/Instructions_10Type/ScienceQA/test.json",
    "TextVQA": "/home/houzhiyan/dataset/CoIN/Instructions_10Type/TextVQA/test.json",
    "ImageNet": "/home/houzhiyan/dataset/CoIN/Instructions_10Type/ImageNet/test.json",
    "GQA": "/home/houzhiyan/dataset/CoIN/Instructions_10Type/GQA/test.json",
    "VizWiz": "/home/houzhiyan/dataset/CoIN/Instructions_10Type/VizWiz/test.json",
    "Grounding": "/home/houzhiyan/dataset/CoIN/Instructions_10Type/Grounding/test.json",
    "VQAv2": "/home/houzhiyan/dataset/CoIN/Instructions_10Type/VQAv2/test.json",
    "OCRVQA": "/home/houzhiyan/dataset/CoIN/Instructions_10Type/OCRVQA/test.json",
}

# 统一小写：保证预测文件名里的 task_key 不区分大小写
ANN_PATH = {k.lower(): v for k, v in annotation_file_dict.items()}

# =============================================================================
# 3) Evaluator registry：task_key -> (module, default_kwargs)
#    - old 一批 evaluator 需要 is_reasoning 参数
#    - coin 一批 evaluator 不需要
# =============================================================================
EVAL_REGISTRY = {
    # old
    "art": (evaluate_art_long_sentences, {"is_reasoning": False}),
    "fomc": (evaluate_FOMC, {"is_reasoning": False}),
    "medical": (evaluate_medical_long_sentences, {"is_reasoning": False}),
    "ocr": (evaluate_ocr, {"is_reasoning": False}),
    "math": (evaluate_math, {"is_reasoning": False}),
    "numglue": (evaluate_numglue, {"is_reasoning": False}),
    "science": (evaluate_science, {"is_reasoning": False}),

    # coin
    "scienceqa": (eval_science_qa, {}),
    "textvqa": (eval_textvqa, {}),
    "imagenet": (eval_ImagetNet, {}),
    "gqa": (eval_gqa, {}),
    "vizwiz": (eval_vizwiz, {}),
    "grounding": (eval_grounding, {}),
    "vqav2": (eval_vqav2, {}),
    "ocrvqa": (eval_ocrvqa, {}),
}

# =============================================================================
# 4) Utilities：文件名解析、jsonl清洗、目录扫描、评测调用封装
# =============================================================================

# 预测文件名格式要求："{eval_idx}-{task_key}.jsonl"
# 例如： "3-ScienceQA.jsonl"、"2-textvqa.jsonl"
PRED_PATTERN = re.compile(r"^(\d+)-([a-zA-Z0-9_]+)\.jsonl$")


def call_eval(module, ann, pred, out=None, **kwargs):
    """
    兼容不同 evaluator 的调用接口：
    - module.eval_results(ann, pred, out, **kwargs)
    - module.eval_results(ann, pred, **kwargs)
    - module.eval_single(ann, pred, **kwargs)

    返回：一个可转 float 的 accuracy/score
    """
    if hasattr(module, "eval_results"):
        try:
            return module.eval_results(ann, pred, out, **kwargs)
        except TypeError:
            # 某些实现不接受 out 参数
            return module.eval_results(ann, pred, **kwargs)
    if hasattr(module, "eval_single"):
        return module.eval_single(ann, pred, **kwargs)
    raise AttributeError(
        f"[EVAL] {getattr(module, '__name__', str(module))} has neither eval_results nor eval_single"
    )


def _sanitize_jsonl_inplace(path, verbose=True):
    """
    清洗 jsonl：删除空行/坏行，防止 JSONDecodeError。
    - 读取每行 -> strip -> json.loads
    - 成功的行重新 json.dumps 写回
    """
    if (not os.path.isfile(path)) or os.path.getsize(path) == 0:
        return

    good_lines = []
    bad_cnt = 0
    empty_cnt = 0

    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, start=1):
            s = line.strip()
            if not s:
                empty_cnt += 1
                continue
            try:
                obj = json.loads(s)
            except Exception:
                bad_cnt += 1
                if verbose:
                    print(f"[sanitize][WARN] drop bad json line {ln}: {s[:120]}")
                continue
            good_lines.append(json.dumps(obj, ensure_ascii=False))

    with open(path, "w", encoding="utf-8") as f:
        for s in good_lines:
            f.write(s + "\n")

    if verbose and (empty_cnt > 0 or bad_cnt > 0):
        print(f"[sanitize] cleaned {path}: drop empty={empty_cnt}, bad={bad_cnt}, keep={len(good_lines)}")


def is_non_empty_dir(path: str) -> bool:
    """
    判断目录是否“非空可访问”：
    - os.scandir 能 next(it) 说明至少有一个条目
    - PermissionError 视为不可用
    """
    try:
        with os.scandir(path) as it:
            next(it)
            return True
    except StopIteration:
        return False
    except PermissionError:
        return False


def list_train_dirs(exp_root: str):
    """
    返回 exp_root 下存在且非空的“数字目录”，比如 [1,2,4,...]
    这使得脚本不依赖目录连续存在。
    """
    train_ids = []
    with os.scandir(exp_root) as it:
        for e in it:
            if e.is_dir(follow_symlinks=False) and e.name.isdigit():
                if is_non_empty_dir(e.path):
                    train_ids.append(int(e.name))
    train_ids.sort()
    return train_ids


def parse_pred_filename(pred_path: str):
    """
    解析预测文件名：
    - "3-ScienceQA.jsonl" -> (eval_idx=3, task_key='scienceqa')
    若不匹配格式，返回 (None, None)
    """
    base = os.path.basename(pred_path)
    m = PRED_PATTERN.match(base)
    if not m:
        return None, None
    eval_idx = int(m.group(1))
    task_key = m.group(2).lower()
    return eval_idx, task_key


def build_tasks_map_from_all_preds(exp_root: str, train_dirs):
    """
    全局扫描所有 predictions/*.jsonl，建立 eval_idx -> task_key 映射。
    同一个 eval_idx 如果出现不同 task_key，会记录 conflicts 并警告。
    """
    idx2task = {}
    conflicts = []

    for train_id in train_dirs:
        pred_dir = os.path.join(exp_root, str(train_id), "predictions")
        for pred_path in glob.glob(os.path.join(pred_dir, "*.jsonl")):
            eval_idx, task_key = parse_pred_filename(pred_path)
            if eval_idx is None:
                continue

            if eval_idx in idx2task and idx2task[eval_idx] != task_key:
                conflicts.append((eval_idx, idx2task[eval_idx], task_key, pred_path))
            else:
                idx2task[eval_idx] = task_key

    if conflicts:
        print("[WARN] Conflicting eval_idx -> task mappings detected:")
        for eval_idx, a, b, p in conflicts[:20]:
            print(f"  eval_idx={eval_idx}: {a} vs {b} (e.g., {p})")
        print("[WARN] Using the first-seen mapping; please fix filename conventions if needed.")

    return idx2task


def evaluate_one_file(pred_path: str) -> float:
    """
    对单个预测文件 pred_path 做评测：
    1) 清洗 jsonl
    2) 从文件名解析 task_key
    3) 查 EVAL_REGISTRY 找 evaluator + 默认 kwargs
    4) 查 ANN_PATH 找标注文件
    5) 输出保存到 evaluations/ 目录（和 predictions 对齐）
    6) 返回 acc(float)
    """
    _sanitize_jsonl_inplace(pred_path, verbose=True)

    _, task_key = parse_pred_filename(pred_path)
    if task_key is None:
        raise ValueError(f"Cannot parse filename (expect 'idx-task.jsonl'): {os.path.basename(pred_path)}")
    if task_key not in EVAL_REGISTRY:
        raise ValueError(f"Unknown task_key={task_key} for file={pred_path}")
    if task_key not in ANN_PATH:
        raise ValueError(f"Missing annotation path for task={task_key} (check annotation_file_dict)")

    ann_path = ANN_PATH[task_key]
    module, kwargs = EVAL_REGISTRY[task_key]

    # 输出路径：把 predictions 替换成 evaluations
    save_path = pred_path.replace("predictions", "evaluations")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    print(f"\n[EVAL] task={task_key}")
    print(f"  ann : {ann_path}")
    print(f"  pred: {pred_path}")
    print(f"  out : {save_path}")

    acc = call_eval(module, ann_path, pred_path, save_path, **kwargs)
    return float(acc)


# =============================================================================
# 5) Metrics（NaN-robust 的持续学习指标）
# =============================================================================
def cl_metrics_nanrobust(R):
    """
    输入：
      R: (T,T) ndarray，R[train_row, eval_col]
         允许缺失项为 NaN

    输出：
      AA: 最后一行平均（最终模型对所有任务的平均性能）
      BWT: mean(final - diagonal) over i=0..T-2
      F_mean/F_median: forgetting = (col best over time) - (final)
    """
    T = R.shape[0]

    # Average Accuracy (final row)
    AA = float(np.nanmean(R[-1]))

    # Forgetting per task i: best over time - last
    F = []
    for i in range(T):
        col = R[:, i]
        if np.all(np.isnan(col)):
            F.append(np.nan)
            continue
        best = np.nanmax(col)
        last = R[-1, i]
        F.append(best - last)
    F = np.array(F, dtype=float)

    # Backward Transfer: average(final - diagonal) except last task
    if T > 1:
        diffs = []
        for i in range(T - 1):
            if np.isnan(R[-1, i]) or np.isnan(R[i, i]):
                diffs.append(np.nan)
            else:
                diffs.append(R[-1, i] - R[i, i])
        BWT = float(np.nanmean(diffs))
    else:
        BWT = 0.0

    return dict(
        AA=AA,
        BWT=BWT,
        F_mean=float(np.nanmean(F)),
        F_median=float(np.nanmedian(F)),
    )


# =============================================================================
# 6) Build matrix：扫描目录 -> 评测所有文件 -> 构建 R
# =============================================================================
def get_matrix(exp_root: str):
    """
    构建 accuracy 矩阵（鲁棒版）：
    - train_dirs: 实际存在的非空数字目录（可能不连续）
    - tasks_list: 由全局文件名映射 eval_idx->task_key 得到
    - R: 用 NaN 初始化，缺失项保持 NaN
    """
    train_dirs = list_train_dirs(exp_root)
    if len(train_dirs) == 0:
        raise ValueError(f"No valid digit task dirs found under: {exp_root}")

    T = len(train_dirs)

    # 全局 eval_idx -> task_key
    idx2task = build_tasks_map_from_all_preds(exp_root, train_dirs)

    # 列名：按 eval_idx=1..T 顺序构建，缺失则用 task{idx} 占位
    tasks_list = []
    missing_taskname = []
    for eval_idx in range(1, T + 1):
        tk = idx2task.get(eval_idx, None)
        if tk is None:
            tasks_list.append(f"task{eval_idx}")
            missing_taskname.append(eval_idx)
        else:
            tasks_list.append(tk)

    if missing_taskname:
        print(f"[WARN] Missing task name for eval_idx={missing_taskname}. "
              f"Columns will be labeled as task{id} unless filenames are fixed.")

    # Accuracy matrix：NaN 初始化
    R = np.full((T, T), np.nan, dtype=float)

    # 实际 train_id -> row index（因为 train_dirs 可能是 [1,2,4,...]）
    trainid_to_row = {tid: i for i, tid in enumerate(train_dirs)}

    # 遍历每个训练阶段目录
    for train_id in train_dirs:
        row = trainid_to_row[train_id]
        pred_dir = os.path.join(exp_root, str(train_id), "predictions")
        pred_files = sorted(glob.glob(os.path.join(pred_dir, "*.jsonl")))

        if len(pred_files) == 0:
            print(f"[WARN] no prediction files in: {pred_dir}")
            continue

        # 遍历该阶段的所有预测文件并评测
        for pred_path in tqdm(pred_files, desc=f"Eval train_id={train_id}"):
            eval_idx, _ = parse_pred_filename(pred_path)
            if eval_idx is None:
                print(f"[WARN] skip (bad filename): {pred_path}")
                continue
            if not (1 <= eval_idx <= T):
                print(f"[WARN] eval_idx={eval_idx} out of range [1,{T}] for {pred_path}")
                continue

            try:
                acc = evaluate_one_file(pred_path)
            except Exception as e:
                # 评测失败则写 NaN，不让脚本整体崩
                print(f"[EVAL][ERROR] failed on {pred_path}: {repr(e)}")
                acc = float("nan")

            # 写入矩阵：row=训练阶段，col=评测任务 idx
            R[row, eval_idx - 1] = acc

    # 打印矩阵
    print("\n[ACC_MATRIX]")
    if pd is not None:
        df = pd.DataFrame(
            R,
            index=[f"after_{tid}" for tid in train_dirs],
            columns=[f"{i+1}:{tasks_list[i]}" for i in range(T)],
        )
        print(df.to_string(float_format=lambda x: f"{x:8.2f}"))
    else:
        np.set_printoptions(linewidth=220, suppress=True)
        print(R)

    return R, tasks_list, train_dirs

# =============================================================================
# 7) Main：指定实验目录，跑评测 + 打印 CL 指标
# =============================================================================
if __name__ == "__main__":
    fixed_filepath = "/home/houzhiyan/CLMM/without_reasoning/llava-v1.5-7b/moelora_forget/order1/moeloramlprouter_E6_gr16_seed2"

    R, tasks_list, train_dirs = get_matrix(fixed_filepath)
    print("\n[CL_METRICS]", cl_metrics_nanrobust(R))

    # 如果需要画 heatmap，可以基于 tasks_list/train_dirs 来画
    # 这里不包含作图代码，避免额外依赖
