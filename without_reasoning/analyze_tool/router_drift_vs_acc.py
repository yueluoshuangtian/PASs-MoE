#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
MoE-LoRA Router Drift Analysis (offline)

Input:
  - run_root/<k>/router/<eval_idx>-<task_name>.jsonl  (merged router files)
  - tasks list (comma-separated)
  - final accuracies list (length == num_tasks), e.g. [49.52, 43.22, ...]

Output:
  - per-task drift metrics (JS, L1, ΔEntropy, top1_switch optional)
  - plots (default only for first T-1 tasks, since last task has no forgetting):
      1) drift_bar.png
      2) accuracy_bar.png
      3) accuracy_vs_drift_scatter.png
      4) accuracy_bar_vs_drift_line.png          (NO normalization, dual y-axis)
      5) accuracy_vs_drift_trend_dual_axis.png   (NO normalization, dual y-axis)
  - a text table router_drift_table.txt

Notes:
  - drift(task j) compares:
      early: model after training task j, eval j on task j
      late : final model after training task T, eval j on task j
  - for j == T, early == late, drift is 0 by definition.
  - By default, we visualize only tasks 1..T-1 (exclude last task) because there is no forgetting.
"""

import os
import json
import argparse
from typing import Dict, List, Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.stats import spearmanr, pearsonr


# -------------------------
# Basic metrics for distributions
# -------------------------

def _safe_np(a):
    return np.asarray(a, dtype=np.float64)

def entropy(p: np.ndarray, eps: float = 1e-12) -> float:
    p = _safe_np(p)
    p = np.clip(p, eps, 1.0)
    s = float(np.sum(p))
    if s <= 0:
        return 0.0
    p = p / s
    return float(-np.sum(p * np.log(p)))

def js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """
    Jensen-Shannon divergence (natural log).
    Bounded in [0, ln(2)] for 2 distributions (when using ln).
    """
    p = _safe_np(p); q = _safe_np(q)
    p = np.clip(p, eps, 1.0); q = np.clip(q, eps, 1.0)
    p = p / np.sum(p); q = q / np.sum(q)
    m = 0.5 * (p + q)

    def kl(a, b):
        a = np.clip(a, eps, 1.0); b = np.clip(b, eps, 1.0)
        return float(np.sum(a * (np.log(a) - np.log(b))))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)

def l1_distance(p: np.ndarray, q: np.ndarray) -> float:
    p = _safe_np(p); q = _safe_np(q)
    if p.shape != q.shape:
        raise ValueError(f"L1 shape mismatch: {p.shape} vs {q.shape}")
    return float(np.sum(np.abs(p - q)))

def top1_switch(p: np.ndarray, q: np.ndarray) -> float:
    """1 if argmax differs else 0."""
    p = _safe_np(p); q = _safe_np(q)
    return 1.0 if int(np.argmax(p)) != int(np.argmax(q)) else 0.0


# -------------------------
# Router file IO
# -------------------------

def load_router_jsonl(path: str) -> Dict[str, Any]:
    """
    Returns dict:
      sample_map[question_id] = router_dict
    router_dict can be either:
      (A) dict: router[layer_name] -> dict with keys like "G_mean"
      (B) list: router is a list aligned with some implicit layer order
    We keep it raw here; downstream code will robustly parse per-layer G.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    sample_map: Dict[str, Any] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            qid = obj.get("question_id", None)
            if qid is None:
                continue
            qid = str(qid)
            router = obj.get("router", {})
            sample_map[qid] = router
    return sample_map


def router_file(run_root: str, model_k: int, eval_idx: int, task_name: str) -> str:
    # merged file produced by your evaluate(): <output_dir>/router/<eval_idx>-<task_name>.jsonl
    return os.path.join(run_root, str(model_k), "router", f"{eval_idx}-{task_name}.jsonl")


# -------------------------
# Robust parser: extract per-layer gate vector G from router payload
# -------------------------

def _extract_layer_gates(router_obj: Any) -> Dict[str, np.ndarray]:
    """
    Normalize different router json formats to:
      layer_g[layer_id] = np.ndarray shape [E]
    Supported:
      1) router_obj is dict:
         - router_obj[layer_name] is dict with "G_mean" OR directly list
      2) router_obj is list:
         - each element is dict with "layer"/"name" or falls back to index
         - each element provides "G_mean" or "G" or "gate" etc.
    """
    out: Dict[str, np.ndarray] = {}

    def as_gate(v) -> np.ndarray:
        g = _safe_np(v)
        if g.ndim != 1:
            return None
        return g

    if isinstance(router_obj, dict):
        for layer, payload in router_obj.items():
            if isinstance(payload, dict):
                g = payload.get("G_mean", None)
                if g is None:
                    g = payload.get("G", None)
                if g is None:
                    g = payload.get("gate", None)
                if g is None:
                    g = payload.get("router_full", None)
                if g is None:
                    continue
                gg = as_gate(g)
                if gg is not None:
                    out[str(layer)] = gg
            elif isinstance(payload, (list, tuple, np.ndarray)):
                gg = as_gate(payload)
                if gg is not None:
                    out[str(layer)] = gg
        return out

    if isinstance(router_obj, list):
        for i, payload in enumerate(router_obj):
            layer_id = str(i)
            if isinstance(payload, dict):
                layer_id = str(payload.get("layer", payload.get("name", payload.get("layer_name", i))))
                g = payload.get("G_mean", None)
                if g is None:
                    g = payload.get("G", None)
                if g is None:
                    g = payload.get("gate", None)
                if g is None:
                    g = payload.get("router_full", None)
                if g is None:
                    continue
                gg = as_gate(g)
                if gg is not None:
                    out[layer_id] = gg
            elif isinstance(payload, (list, tuple, np.ndarray)):
                gg = as_gate(payload)
                if gg is not None:
                    out[layer_id] = gg
        return out

    # unknown
    return out


# -------------------------
# Drift computation
# -------------------------

def compute_task_router_drift(
    run_root: str,
    tasks: List[str],
    j: int,
    compute_top1: bool = True,
) -> Dict[str, float]:
    """
    Compute drift for task j (1-based):
      early: model j, eval j on task j
      late : model T, eval j on task j
    Returns aggregate metrics across samples and layers:
      mean_js, mean_l1, mean_delta_entropy, top1_switch_rate, n_pairs
    """
    T = len(tasks)
    task_name = tasks[j - 1]

    # last task: early==late
    if j == T:
        return {
            "mean_js": 0.0,
            "mean_l1": 0.0,
            "mean_delta_entropy": 0.0,
            "top1_switch_rate": 0.0,
            "n_pairs": 0,
        }

    p_early = router_file(run_root, model_k=j, eval_idx=j, task_name=task_name)
    p_late  = router_file(run_root, model_k=T, eval_idx=j, task_name=task_name)

    early_map = load_router_jsonl(p_early)
    late_map  = load_router_jsonl(p_late)

    common_qids = sorted(set(early_map.keys()).intersection(set(late_map.keys())))
    if len(common_qids) == 0:
        raise ValueError(f"No common question_id between:\n  {p_early}\n  {p_late}")

    js_vals, l1_vals, dH_vals, top1_vals = [], [], [], []
    n_pairs = 0

    for qid in common_qids:
        rE_raw = early_map[qid]
        rL_raw = late_map[qid]

        rE = _extract_layer_gates(rE_raw)
        rL = _extract_layer_gates(rL_raw)

        common_layers = set(rE.keys()).intersection(set(rL.keys()))
        if not common_layers:
            continue

        for layer in common_layers:
            ge = rE.get(layer, None)
            gl = rL.get(layer, None)
            if ge is None or gl is None:
                continue

            ge = _safe_np(ge)
            gl = _safe_np(gl)

            if ge.ndim != 1 or gl.ndim != 1 or ge.shape != gl.shape:
                continue

            js = js_divergence(ge, gl)
            l1 = l1_distance(ge, gl)

            He = entropy(ge)
            Hl = entropy(gl)
            dH = (Hl - He)

            js_vals.append(js)
            l1_vals.append(l1)
            dH_vals.append(dH)

            if compute_top1:
                top1_vals.append(top1_switch(ge, gl))

            n_pairs += 1

    if n_pairs == 0:
        raise ValueError(f"Found common qids but no valid layer pairs for task {j} ({task_name}).")

    return {
        "mean_js": float(np.mean(js_vals)) if js_vals else 0.0,
        "mean_l1": float(np.mean(l1_vals)) if l1_vals else 0.0,
        "mean_delta_entropy": float(np.mean(dH_vals)) if dH_vals else 0.0,
        "top1_switch_rate": float(np.mean(top1_vals)) if top1_vals else 0.0,
        "n_pairs": int(n_pairs),
    }


# -------------------------
# Plotting
# -------------------------

def plot_bar(x_labels: List[str], y: np.ndarray, title: str, ylabel: str, out_path: str):
    x = np.arange(len(x_labels))
    fig, ax = plt.subplots(figsize=(max(7, 1.05 * len(x_labels) + 3), 5.6))
    ax.bar(x, y, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=30, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.7, alpha=0.35)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def plot_scatter_accuracy_vs_drift(
    tasks: List[str],
    acc: np.ndarray,
    drift: np.ndarray,
    out_path: str,
    acc_is_percent: bool = True,
    use_spearman: bool = True,
):
    # remove NaN
    mask = np.isfinite(acc) & np.isfinite(drift)
    acc2 = acc[mask]
    drift2 = drift[mask]
    tasks2 = [t for t, m in zip(tasks, mask) if m]

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    ax.scatter(drift2, acc2)

    for x, y, t in zip(drift2, acc2, tasks2):
        ax.annotate(t, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=9)

    if len(acc2) >= 2:
        if use_spearman:
            rho, pval = spearmanr(drift2, acc2)
            corr_text = f"Spearman rho={rho:.3f}, p={pval:.3g}"
        else:
            r, pval = pearsonr(drift2, acc2)
            corr_text = f"Pearson r={r:.3f}, p={pval:.3g}"
    else:
        corr_text = "Not enough points for correlation"

    ax.set_title(f"Accuracy vs Router Drift\n{corr_text}")
    ax.set_xlabel("Router drift (mean JS)")
    ax.set_ylabel("Accuracy (%)" if acc_is_percent else "Accuracy")
    ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.35)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def plot_accuracy_bar_and_drift_line(
    tasks: List[str],
    acc: np.ndarray,
    drift_js: np.ndarray,
    out_path: str,
    acc_is_percent: bool = True,
    invert_drift_axis: bool = True,
    title: str = "Final Accuracy (bar) vs Router Drift JS (line) by Task",
):
    x = np.arange(len(tasks))

    fig, ax1 = plt.subplots(figsize=(max(7, 1.05 * len(tasks) + 3), 5.6))

    # accuracy bars (left y)
    bar_width = 0.55
    ax1.bar(x, acc, width=bar_width, alpha=0.88, zorder=1)
    ax1.set_ylabel("Accuracy (%)" if acc_is_percent else "Accuracy")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, rotation=30, ha="right")
    ax1.grid(True, axis="y", linestyle="--", linewidth=0.7, alpha=0.35, zorder=0)

    if np.all(np.isfinite(acc)) and len(acc) > 0:
        ax1.set_ylim(0, float(np.max(acc)) * 1.15)

    # drift line (right y)
    ax2 = ax1.twinx()
    ax2.plot(x, drift_js, marker="o", linewidth=2.2, zorder=3)

    if np.all(np.isfinite(drift_js)) and len(drift_js) > 0:
        mn, mx = float(np.min(drift_js)), float(np.max(drift_js))
        if abs(mx - mn) < 1e-12:
            mn -= 1e-3
            mx += 1e-3
        pad = 0.15 * (mx - mn)
        ax2.set_ylim(mn - pad, mx + pad)

    if invert_drift_axis:
        ax2.invert_yaxis()
        ax2.set_ylabel("Router stability (inverted JS axis)  ↑ better")
    else:
        ax2.set_ylabel("Router drift (Mean JS)  ↓ better")

    ax1.set_title(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def plot_accuracy_and_drift_trends_dual_axis(
    tasks: List[str],
    acc: np.ndarray,
    drift_js: np.ndarray,
    out_path: str,
    acc_is_percent: bool = True,
    invert_drift_axis: bool = True,
    title: str = "Accuracy trend (left) vs Router Drift trend (right) by Task",
):
    x = np.arange(len(tasks))

    fig, ax1 = plt.subplots(figsize=(max(7, 1.05 * len(tasks) + 3), 5.6))

    # accuracy line (left)
    ax1.plot(x, acc, marker="o", linewidth=2.2, label="Final accuracy", zorder=3)
    ax1.set_ylabel("Accuracy (%)" if acc_is_percent else "Accuracy")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, rotation=30, ha="right")
    ax1.grid(True, axis="y", linestyle="--", linewidth=0.7, alpha=0.35)

    if np.all(np.isfinite(acc)) and len(acc) > 0:
        ax1.set_ylim(0, float(np.max(acc)) * 1.15)

    # drift line (right)
    ax2 = ax1.twinx()
    ax2.plot(x, drift_js, marker="o", linewidth=2.2, label="Mean JS drift", zorder=2)

    if np.all(np.isfinite(drift_js)) and len(drift_js) > 0:
        mn, mx = float(np.min(drift_js)), float(np.max(drift_js))
        if abs(mx - mn) < 1e-12:
            mn -= 1e-3
            mx += 1e-3
        pad = 0.15 * (mx - mn)
        ax2.set_ylim(mn - pad, mx + pad)

    if invert_drift_axis:
        ax2.invert_yaxis()
        ax2.set_ylabel("Router stability (inverted JS axis)  ↑ better")
    else:
        ax2.set_ylabel("Router drift (Mean JS)  ↓ better")

    ax1.set_title(title)

    # combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# -------------------------
# CLI parsing for accuracy list
# -------------------------

def parse_num_list(s: str) -> List[float]:
    """
    Accept formats:
      "[49.52,43.22,...]" or "49.52,43.22,..." or "49.52 43.22 ..."
    """
    s = s.strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    s = s.replace(",", " ")
    parts = [p for p in s.split() if p]
    return [float(p) for p in parts]


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser("Router drift vs final accuracy (offline)")
    ap.add_argument("--run_root", type=str, required=True)
    ap.add_argument("--tasks", type=str, required=True, help="comma-separated, e.g. numglue,art,math,...")
    ap.add_argument(
        "--final_acc",
        type=str,
        required=True,
        help="list/str of final accuracies, len must equal num_tasks. e.g. '[49.52,43.22,...]'",
    )
    ap.add_argument("--out_dir", type=str, default=None)
    ap.add_argument("--acc_is_percent", action="store_true", help="treat accuracies as percentages (0-100)")
    ap.add_argument("--use_top1", action="store_true", help="also compute top1 switch rate")
    ap.add_argument(
        "--exclude_last",
        action="store_true",
        help="exclude last task in plots/table (recommended; last task has no forgetting and drift=0).",
    )
    ap.add_argument(
        "--invert_drift_axis",
        action="store_true",
        help="invert JS axis so visually higher means more stable (smaller drift).",
    )
    args = ap.parse_args()

    run_root = os.path.abspath(args.run_root)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    T = len(tasks)

    final_acc = parse_num_list(args.final_acc)
    if len(final_acc) != T:
        raise ValueError(f"final_acc length {len(final_acc)} != num_tasks {T}")

    out_dir = os.path.join(run_root, "router_drift_analysis") if args.out_dir is None else os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # compute drift per task
    drift_js = np.zeros(T, dtype=np.float64)
    drift_l1 = np.zeros(T, dtype=np.float64)
    drift_dH = np.zeros(T, dtype=np.float64)
    drift_top1 = np.zeros(T, dtype=np.float64)
    n_pairs = np.zeros(T, dtype=np.int64)

    for j in range(1, T + 1):
        stats = compute_task_router_drift(run_root, tasks, j, compute_top1=args.use_top1)
        drift_js[j - 1] = stats["mean_js"]
        drift_l1[j - 1] = stats["mean_l1"]
        drift_dH[j - 1] = stats["mean_delta_entropy"]
        drift_top1[j - 1] = stats["top1_switch_rate"]
        n_pairs[j - 1] = stats["n_pairs"]
        print(
            f"[Task {j}/{T}] {tasks[j-1]}: "
            f"JS={drift_js[j-1]:.6f}, L1={drift_l1[j-1]:.6f}, dH={drift_dH[j-1]:.6f}, "
            f"top1={drift_top1[j-1]:.4f}, pairs={n_pairs[j-1]}"
        )

    acc_arr = np.asarray(final_acc, dtype=np.float64)

    # view slice: exclude last task by default if requested
    if args.exclude_last and T >= 2:
        view_T = T - 1
    else:
        view_T = T

    tasks_v = tasks[:view_T]
    acc_v = acc_arr[:view_T]
    drift_js_v = drift_js[:view_T]
    drift_l1_v = drift_l1[:view_T]
    drift_dH_v = drift_dH[:view_T]
    drift_top1_v = drift_top1[:view_T]
    n_pairs_v = n_pairs[:view_T]

    # Save table
    table_path = os.path.join(out_dir, "router_drift_table.txt")
    with open(table_path, "w", encoding="utf-8") as f:
        f.write("Task\tFinalAcc\tMeanJS\tMeanL1\tMeanDeltaEntropy\tTop1Switch\tPairs\n")
        for t, a, js, l1, dH, tp, npair in zip(tasks_v, acc_v, drift_js_v, drift_l1_v, drift_dH_v, drift_top1_v, n_pairs_v):
            f.write(f"{t}\t{a:.4f}\t{js:.6f}\t{l1:.6f}\t{dH:.6f}\t{tp:.6f}\t{int(npair)}\n")
    print(f"[Saved] {table_path}")

    # Basic plots (no normalization)
    plot_bar(
        tasks_v, drift_js_v,
        "Router drift per task (early=j vs late=T)",
        "Mean JS divergence",
        os.path.join(out_dir, "drift_bar.png"),
    )
    plot_bar(
        tasks_v, acc_v,
        "Final accuracy per task (user-provided)",
        "Accuracy (%)" if args.acc_is_percent else "Accuracy",
        os.path.join(out_dir, "accuracy_bar.png"),
    )
    plot_scatter_accuracy_vs_drift(
        tasks_v, acc_v, drift_js_v,
        os.path.join(out_dir, "accuracy_vs_drift_scatter.png"),
        acc_is_percent=args.acc_is_percent,
    )

    # Optional: L1 and ΔH
    plot_bar(
        tasks_v, drift_l1_v,
        "Router drift per task (L1)",
        "Mean L1 distance",
        os.path.join(out_dir, "drift_l1_bar.png"),
    )
    plot_bar(
        tasks_v, drift_dH_v,
        "Router shape change per task (ΔEntropy = H_late - H_early)",
        "Mean ΔEntropy",
        os.path.join(out_dir, "delta_entropy_bar.png"),
    )

    if args.use_top1:
        plot_bar(
            tasks_v, drift_top1_v,
            "Top-1 expert switch rate (only meaningful if routing is sharp)",
            "Top1 switch rate",
            os.path.join(out_dir, "top1_switch_bar.png"),
        )

    # New “good-looking” dual-axis plots (NO normalization)
    plot_accuracy_bar_and_drift_line(
        tasks_v, acc_v, drift_js_v,
        out_path=os.path.join(out_dir, "accuracy_bar_vs_drift_line.png"),
        acc_is_percent=args.acc_is_percent,
        invert_drift_axis=args.invert_drift_axis,
        title="Final Accuracy (bar) vs Router Drift JS (line) by Task",
    )
    plot_accuracy_and_drift_trends_dual_axis(
        tasks_v, acc_v, drift_js_v,
        out_path=os.path.join(out_dir, "accuracy_vs_drift_trend_dual_axis.png"),
        acc_is_percent=args.acc_is_percent,
        invert_drift_axis=args.invert_drift_axis,
        title="Accuracy trend (left) vs Router Drift trend (right) by Task",
    )

    print(f"[Done] outputs in: {out_dir}")
    print(f"       plotted tasks: 1..{view_T} (exclude_last={args.exclude_last})")


if __name__ == "__main__":
    main()
