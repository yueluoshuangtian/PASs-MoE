#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MoE 专家使用频率可视化（增强版 + Soft-only / Hard-only + 拼接大图）

支持两种输入：
  A) moeloraLearner 输出：moelora_stats/stats_*.json（含 soft_freq/hard_freq）
  B) 旧口径：任意 JSON 中包含路由点 {"count": [E]}，对同层多个路由点先各自归一化，再层内等权均值（作为 soft）。
     若只有该口径，hard 将与 soft 相同（用于绘图统一口径）。

输出（每个 ROOT_DIR 下的 expert_show/）：
- heatmaps_soft/heatmaps_hard/：8 张专家热力图（X=epoch, Y=layer，色值=份额）
- layer_lines_soft_hard/：每层一张折线图（每个专家两条：soft 实线、hard 虚线）
- layer_lines_soft_only/：每层仅 soft 折线图
- layer_lines_hard_only/：每层仅 hard 折线图
- layer_stack_soft/：每层一张 soft 面积堆叠图
- all_layers_grid_soft_hard.png：所有层折线的网格大图（双口径）
- all_layers_grid_soft_only.png：所有层折线网格（仅 soft）
- all_layers_grid_hard_only.png：所有层折线网格（仅 hard）
- csv_per_layer/：每层一个 CSV（每个 epoch 的 soft/hard 份额）

注意：
- 不使用 argparse，配置在 main() 顶部。
"""

import json
import re
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import glob
import os
import math
import csv

import numpy as np
import matplotlib.pyplot as plt


# ---------------------- IO 工具 ----------------------

def load_json(p: str) -> Dict[str, Any]:
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def sorted_snapshots_moelora(stats_files: List[str]) -> List[str]:
    """
    对 moelora_stats 的文件按 epoch 排序；若 epoch 为 None，则按文件名排序。
    """
    metas = []
    for p in stats_files:
        try:
            d = load_json(p)
            ep = d.get("epoch", None)
            metas.append((p, ep))
        except Exception:
            metas.append((p, None))
    # 先按 epoch 是否存在，再按 epoch 值，再按文件名
    metas.sort(key=lambda x: (x[1] is None, x[1] if x[1] is not None else float("inf"), x[0]))
    return [m[0] for m in metas]


# ---------------------- 旧口径工具（count → 层内均值） ----------------------

def is_router_key(k: str, v: Dict[str, Any], key_regex: re.Pattern) -> Tuple[bool, int]:
    """
    判断是否为路由统计键，并返回层编号；否则 (False, -1)
    条件：包含 'count'，且键名匹配 key_regex，并捕获层号为 group(1)
    """
    if not isinstance(v, dict) or "count" not in v:
        return (False, -1)
    m = key_regex.search(k)
    if not m:
        return (False, -1)
    layer_id = int(m.group(1))
    return (True, layer_id)

def infer_E_from_counts(all_datas: List[Dict[str, Any]], key_regex: re.Pattern) -> int:
    for d in all_datas:
        for k, v in d.items():
            ok, _ = is_router_key(k, v, key_regex)
            if ok:
                return len(v["count"])
    raise RuntimeError("未在 JSON 中找到包含 'count' 的路由统计键，无法推断专家数 E。")

def infer_L_from_counts(all_datas: List[Dict[str, Any]], key_regex: re.Pattern) -> int:
    max_layer = -1
    for d in all_datas:
        for k, v in d.items():
            ok, layer = is_router_key(k, v, key_regex)
            if ok:
                max_layer = max(max_layer, layer)
    if max_layer < 0:
        raise RuntimeError("未提取到任何层编号。")
    return max_layer + 1  # 层索引为 0..max_layer

def aggregate_layer_expert_share_mean_from_counts(
    epoch_files: List[str],
    router_key_regex: str
) -> Tuple[np.ndarray, np.ndarray, int, int, int]:
    """
    旧口径：将多 epoch 的路由统计聚合为 (L, E, T) 的“层内均值份额”矩阵（作为 soft）；
    hard 与 soft 相同（用于绘图统一口径）。
    """
    key_regex = re.compile(router_key_regex, re.IGNORECASE)
    all_epoch_data = [load_json(p) for p in epoch_files]
    T = len(all_epoch_data)
    E = infer_E_from_counts(all_epoch_data, key_regex)
    L = infer_L_from_counts(all_epoch_data, key_regex)

    sum_pr = np.zeros((L, E, T), dtype=float)
    router_cnt = np.zeros((L, T), dtype=int)

    for t, d in enumerate(all_epoch_data):
        for k, v in d.items():
            ok, layer = is_router_key(k, v, key_regex)
            if not ok:
                continue
            cnt = np.array(v["count"], dtype=float)
            if cnt.shape[0] != E:
                cnt = cnt[:E] if cnt.shape[0] > E else np.pad(cnt, (0, E - cnt.shape[0]))
            s = cnt.sum()
            if s <= 0:
                continue
            pr = cnt / s
            sum_pr[layer, :, t] += pr
            router_cnt[layer, t] += 1

    soft = np.zeros_like(sum_pr, dtype=float)
    for l in range(L):
        for t in range(T):
            if router_cnt[l, t] > 0:
                soft[l, :, t] = sum_pr[l, :, t] / float(router_cnt[l, t])
            else:
                soft[l, :, t] = 0.0

    hard = soft.copy()  # 没有 hard 口径时，用 soft 代替，便于统一绘图
    return soft, hard, L, E, T


# ---------------------- moelora_stats 工具（soft/hard 直接读取） ----------------------

_LAYER_INDEX_RE = re.compile(r"layers\.(\d+)\.")

def collect_soft_hard_from_moelora(epoch_files: List[str]) -> Tuple[np.ndarray, np.ndarray, int, int, int]:
    """
    从 moelora_stats/stats_*.json 中读取每层的 soft_freq/hard_freq，聚为 (L, E, T)。
    需要 by_layer[name]['soft_freq'/'hard_freq']，并从层名解析层号。
    """
    datas = [load_json(p) for p in epoch_files]
    # 推断 L/E/T
    T = len(datas)
    layer_ids = set()
    E_candidate = None
    # 先遍历一遍推断
    for d in datas:
        by_layer = d.get("by_layer", {})
        for name, slot in by_layer.items():
            m = _LAYER_INDEX_RE.search(name)
            if not m:
                continue
            lid = int(m.group(1))
            layer_ids.add(lid)
            if E_candidate is None and isinstance(slot.get("soft_freq"), list):
                E_candidate = len(slot["soft_freq"])
    if E_candidate is None or len(layer_ids) == 0:
        raise RuntimeError("未在 moelora_stats 中找到 soft_freq/hard_freq 或层号解析失败。")

    L = max(layer_ids) + 1
    E = E_candidate

    soft = np.zeros((L, E, T), dtype=float)
    hard = np.zeros((L, E, T), dtype=float)

    for t, d in enumerate(datas):
        by_layer = d.get("by_layer", {})
        for name, slot in by_layer.items():
            m = _LAYER_INDEX_RE.search(name)
            if not m:
                continue
            l = int(m.group(1))
            sf = slot.get("soft_freq")
            hf = slot.get("hard_freq")
            if isinstance(sf, list):
                v = np.array(sf, dtype=float)
                if v.shape[0] != E:
                    v = v[:E] if v.shape[0] > E else np.pad(v, (0, E - v.shape[0]))
                soft[l, :, t] = v
            if isinstance(hf, list):
                v = np.array(hf, dtype=float)
                if v.shape[0] != E:
                    v = v[:E] if v.shape[0] > E else np.pad(v, (0, E - v.shape[0]))
                hard[l, :, t] = v

    return soft, hard, L, E, T


# ---------------------- 可视化 ----------------------

def _layer_ylim_from_share(layer_share: np.ndarray, threshold: float = 0.5) -> Tuple[float, float]:
    layer_max = float(np.max(layer_share)) if layer_share.size else 0.0
    return 0.0, (threshold if layer_max <= threshold else 1.0)

def plot_heatmaps(share: np.ndarray, L: int, E: int, T: int, out_dir: Path, tag: str):
    """
    X=epoch (1..T), Y=layer (0..L-1)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for e in range(E):
        mat = share[:, e, :]  # (L, T)
        fig, ax = plt.subplots(figsize=(8, 8))
        im = ax.imshow(mat, aspect="auto", origin="lower")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Layer")
        ax.set_title(f"[{tag}] Expert {e} — share")
        ax.set_xticks(np.arange(T))
        ax.set_xticklabels([str(i) for i in range(1, T + 1)])
        tick_step = max(1, L // 16)
        ax.set_yticks(np.arange(0, L, tick_step))
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Share (0..1)")
        plt.tight_layout()
        out_path = out_dir / f"{tag}_expert_{e}_heatmap.png"
        plt.savefig(out_path, dpi=150)
        plt.close()

def plot_layer_lines_soft_hard(soft: np.ndarray, hard: np.ndarray, L: int, E: int, T: int, out_dir: Path):
    """
    每层：每个专家两条线（soft 实线、hard 虚线）
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, T + 1)
    for l in range(L):
        fig, ax = plt.subplots(figsize=(10, 5))
        # 画 1/E 参考线
        if E > 0:
            ax.axhline(1.0 / E, linestyle="--", linewidth=1, alpha=0.6)

        for e in range(E):
            ax.plot(epochs, soft[l, e, :], marker="o", linewidth=2, label=f"exp{e}-soft")
            ax.plot(epochs, hard[l, e, :], linestyle="--", marker=".", linewidth=1.8, label=f"exp{e}-hard")

        y_min, y_max = _layer_ylim_from_share(np.maximum(soft[l, :, :], hard[l, :, :]), threshold=0.5)
        ax.set_xlim(epochs.min(), epochs.max())
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Share (soft vs hard)")
        ax.set_title(f"Layer {l} — Expert Share (soft=solid, hard=dashed)")
        ax.legend(loc="best", ncol=4, fontsize=8)
        ax.grid(True, axis="x", linestyle=":", linewidth=1)
        plt.tight_layout()
        out_path = out_dir / f"layer_{l}_soft_hard_lines.png"
        plt.savefig(out_path, dpi=150)
        plt.close()

def plot_layer_lines_soft_only(soft: np.ndarray, L: int, E: int, T: int, out_dir: Path):
    """每层仅画 soft (实线)"""
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, T + 1)
    for l in range(L):
        fig, ax = plt.subplots(figsize=(10, 5))
        if E > 0:
            ax.axhline(1.0 / E, linestyle="--", linewidth=1, alpha=0.6, color="gray")
        for e in range(E):
            ax.plot(epochs, soft[l, e, :], marker="o", linewidth=2, label=f"exp{e}")
        y_min, y_max = _layer_ylim_from_share(soft[l, :, :], threshold=0.5)
        ax.set_xlim(epochs.min(), epochs.max())
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Soft Share")
        ax.set_title(f"Layer {l} — Soft Expert Share (only soft)")
        ax.legend(loc="best", ncol=4, fontsize=8)
        ax.grid(True, axis="x", linestyle=":", linewidth=1)
        plt.tight_layout()
        out_path = out_dir / f"layer_{l}_soft_only.png"
        plt.savefig(out_path, dpi=150)
        plt.close()

def plot_layer_lines_hard_only(hard: np.ndarray, L: int, E: int, T: int, out_dir: Path):
    """每层仅画 hard (虚线)"""
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, T + 1)
    for l in range(L):
        fig, ax = plt.subplots(figsize=(10, 5))
        if E > 0:
            ax.axhline(1.0 / E, linestyle="--", linewidth=1, alpha=0.6, color="gray")
        for e in range(E):
            ax.plot(epochs, hard[l, e, :], linestyle="--", marker=".", linewidth=2, label=f"exp{e}")
        y_min, y_max = _layer_ylim_from_share(hard[l, :, :], threshold=0.5)
        ax.set_xlim(epochs.min(), epochs.max())
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Hard Share")
        ax.set_title(f"Layer {l} — Hard Expert Share (only hard)")
        ax.legend(loc="best", ncol=4, fontsize=8)
        ax.grid(True, axis="x", linestyle=":", linewidth=1)
        plt.tight_layout()
        out_path = out_dir / f"layer_{l}_hard_only.png"
        plt.savefig(out_path, dpi=150)
        plt.close()

def plot_layer_stack_soft(soft: np.ndarray, L: int, E: int, T: int, out_dir: Path):
    """
    每层一个 soft 面积堆叠图（直观看份额在各专家间的“流动”）
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, T + 1)
    for l in range(L):
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.stackplot(epochs, [soft[l, e, :] for e in range(E)])
        ax.set_xlim(epochs.min(), epochs.max())
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Soft share (stacked)")
        ax.set_title(f"Layer {l} — Soft share (stacked by experts)")
        plt.tight_layout()
        out_path = out_dir / f"layer_{l}_soft_stack.png"
        plt.savefig(out_path, dpi=150)
        plt.close()

def plot_all_layers_grid_soft_hard(soft: np.ndarray, hard: np.ndarray, L: int, E: int, T: int, outfile: Path):
    """
    折线网格（所有层）。每个子图里专家 soft（实线）与 hard（虚线）。
    """
    cols = int(math.ceil(math.sqrt(L)))
    rows = int(math.ceil(L / cols))
    epochs = np.arange(1, T + 1)

    fig, axes = plt.subplots(rows, cols, figsize=(3.2*cols, 2.4*rows), squeeze=False)
    for idx in range(rows * cols):
        r = idx // cols
        c = idx % cols
        ax = axes[r, c]
        if idx >= L:
            ax.axis("off")
            continue
        l = idx
        if E > 0:
            ax.axhline(1.0 / E, linestyle="--", linewidth=0.8, alpha=0.5)
        for e in range(E):
            ax.plot(epochs, soft[l, e, :], linewidth=1.3)
            ax.plot(epochs, hard[l, e, :], linestyle="--", linewidth=1.0)
        y_min, y_max = _layer_ylim_from_share(np.maximum(soft[l, :, :], hard[l, :, :]), threshold=0.5)
        ax.set_xlim(epochs.min(), epochs.max())
        ax.set_ylim(y_min, y_max)
        ax.set_title(f"L{l}", fontsize=9)
        if r == rows - 1:
            ax.set_xlabel("Epoch", fontsize=8)
        else:
            ax.set_xticklabels([])
        if c == 0:
            ax.set_ylabel("Share", fontsize=8)
        else:
            ax.set_yticklabels([])
        ax.grid(True, axis="x", linestyle=":", linewidth=0.8)

    fig.suptitle("All Layers — Expert Share (soft=solid, hard=dashed)", fontsize=12)
    plt.tight_layout(rect=[0.02, 0.02, 0.98, 0.95])
    plt.savefig(outfile, dpi=150)
    plt.close()

def plot_all_layers_grid_soft_only(soft: np.ndarray, L: int, E: int, T: int, outfile: Path):
    """
    折线网格（所有层，only soft）
    """
    cols = int(math.ceil(math.sqrt(L)))
    rows = int(math.ceil(L / cols))
    epochs = np.arange(1, T + 1)

    fig, axes = plt.subplots(rows, cols, figsize=(3.2*cols, 2.4*rows), squeeze=False)
    for idx in range(rows * cols):
        r = idx // cols
        c = idx % cols
        ax = axes[r, c]
        if idx >= L:
            ax.axis("off")
            continue
        l = idx
        if E > 0:
            ax.axhline(1.0 / E, linestyle="--", linewidth=0.8, alpha=0.5, color="gray")
        for e in range(E):
            ax.plot(epochs, soft[l, e, :], linewidth=1.3)
        y_min, y_max = _layer_ylim_from_share(soft[l, :, :], threshold=0.5)
        ax.set_xlim(epochs.min(), epochs.max())
        ax.set_ylim(y_min, y_max)
        ax.set_title(f"L{l}", fontsize=9)
        if r == rows - 1:
            ax.set_xlabel("Epoch", fontsize=8)
        else:
            ax.set_xticklabels([])
        if c == 0:
            ax.set_ylabel("Soft Share", fontsize=8)
        else:
            ax.set_yticklabels([])
        ax.grid(True, axis="x", linestyle=":", linewidth=0.8)

    fig.suptitle("All Layers — Soft Expert Share (only soft)", fontsize=12)
    plt.tight_layout(rect=[0.02, 0.02, 0.98, 0.95])
    plt.savefig(outfile, dpi=150)
    plt.close()

def plot_all_layers_grid_hard_only(hard: np.ndarray, L: int, E: int, T: int, outfile: Path):
    """
    折线网格（所有层，only hard）
    """
    cols = int(math.ceil(math.sqrt(L)))
    rows = int(math.ceil(L / cols))
    epochs = np.arange(1, T + 1)

    fig, axes = plt.subplots(rows, cols, figsize=(3.2*cols, 2.4*rows), squeeze=False)
    for idx in range(rows * cols):
        r = idx // cols
        c = idx % cols
        ax = axes[r, c]
        if idx >= L:
            ax.axis("off")
            continue
        l = idx
        if E > 0:
            ax.axhline(1.0 / E, linestyle="--", linewidth=0.8, alpha=0.5, color="gray")
        for e in range(E):
            ax.plot(epochs, hard[l, e, :], linestyle="--", linewidth=1.2)
        y_min, y_max = _layer_ylim_from_share(hard[l, :, :], threshold=0.5)
        ax.set_xlim(epochs.min(), epochs.max())
        ax.set_ylim(y_min, y_max)
        ax.set_title(f"L{l}", fontsize=9)
        if r == rows - 1:
            ax.set_xlabel("Epoch", fontsize=8)
        else:
            ax.set_xticklabels([])
        if c == 0:
            ax.set_ylabel("Hard Share", fontsize=8)
        else:
            ax.set_yticklabels([])
        ax.grid(True, axis="x", linestyle=":", linewidth=0.8)

    fig.suptitle("All Layers — Hard Expert Share (only hard)", fontsize=12)
    plt.tight_layout(rect=[0.02, 0.02, 0.98, 0.95])
    plt.savefig(outfile, dpi=150)
    plt.close()


# ---------------------- 导出 CSV ----------------------

def export_csv_per_layer(soft: np.ndarray, hard: np.ndarray, L: int, E: int, T: int, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, T + 1))
    for l in range(L):
        csv_path = out_dir / f"layer_{l}.csv"
        # 构造列名：epoch, exp0_soft, exp0_hard, exp1_soft, ...
        headers = ["epoch"]
        for e in range(E):
            headers.append(f"exp{e}_soft")
            headers.append(f"exp{e}_hard")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for t in range(T):
                row = [epochs[t]]
                for e in range(E):
                    row.append(float(soft[l, e, t]))
                    row.append(float(hard[l, e, t]))
                writer.writerow(row)


# ---------------------- 主流程 ----------------------

def process_one_root(ROOT_DIR: str, router_key_regex: str):
    root = Path(ROOT_DIR)
    # 优先找 moelora_stats；若没有则回退到旧口径
    moelora_files = sorted_snapshots_moelora(sorted(glob.glob(str(root / "moelora_stats" / "stats_*epoch*.json"))))
    # 也兼容 step 或 final
    if not moelora_files:
        alt = sorted(glob.glob(str(root / "moelora_stats" / "stats_*.json")))
        if alt:
            moelora_files = sorted_snapshots_moelora(alt)

    out_dir = root / "expert_show"
    out_dir.mkdir(parents=True, exist_ok=True)

    if moelora_files:
        print(f"[Info] Using moelora_stats in: {ROOT_DIR}")
        soft, hard, L, E, T = collect_soft_hard_from_moelora(moelora_files)
    else:
        # 回退到旧口径 snapshots/*epoch*.json
        print(f"[Warn] moelora_stats not found in {ROOT_DIR}, fallback to 'count' snapshots")
        epoch_files = sorted(glob.glob(str(root / "snapshots" / "*epoch*.json")))
        if not epoch_files:
            raise RuntimeError(f"No valid json files found in {ROOT_DIR}.")
        soft, hard, L, E, T = aggregate_layer_expert_share_mean_from_counts(epoch_files, router_key_regex)

    print(f"[Info] Matrix shapes: soft={soft.shape}, hard={hard.shape} (L={L}, E={E}, T={T})")

    # --- 绘图与导出 ---
    plot_heatmaps(soft, L, E, T, out_dir / "heatmaps_soft", tag="soft")
    plot_heatmaps(hard, L, E, T, out_dir / "heatmaps_hard", tag="hard")

    plot_layer_lines_soft_hard(soft, hard, L, E, T, out_dir / "layer_lines_soft_hard")
    plot_layer_lines_soft_only(soft, L, E, T, out_dir / "layer_lines_soft_only")
    plot_layer_lines_hard_only(hard, L, E, T, out_dir / "layer_lines_hard_only")

    plot_layer_stack_soft(soft, L, E, T, out_dir / "layer_stack_soft")

    plot_all_layers_grid_soft_hard(soft, hard, L, E, T, out_dir / "all_layers_grid_soft_hard.png")
    plot_all_layers_grid_soft_only(soft, L, E, T, out_dir / "all_layers_grid_soft_only.png")
    plot_all_layers_grid_hard_only(hard, L, E, T, out_dir / "all_layers_grid_hard_only.png")

    export_csv_per_layer(soft, hard, L, E, T, out_dir / "csv_per_layer")

    print(f"[Done] Outputs written to: {out_dir}")

def main():
    # ===== 配置区（按需修改） =====
    # 1) 连续编号：
    ROOT_DIRS = [f"/home/houzhiyan/CLMM/without_reasoning/llava-v1.5-7b/order1/moelora_6/{i}" for i in range(1, 8)]
    # 2) 或者手动列出：
    # ROOT_DIRS = [
    #     "/path/to/runA",
    #     "/path/to/runB",
    # ]

    # 旧口径时用于匹配“带层号的路由键”的正则（与原脚本一致）
    ROUTER_KEY_REGEX = r"layers\.(\d+)\.(self_attn|mlp)\."

    for rd in ROOT_DIRS:
        try:
            process_one_root(rd, ROUTER_KEY_REGEX)
        except Exception as e:
            print(f"[Error] {rd}: {e}")

if __name__ == "__main__":
    main()
