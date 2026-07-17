#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import re
import argparse
from typing import Dict, Tuple, Optional, List

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

try:
    from safetensors.torch import load_file as safe_load
except Exception:
    safe_load = None


# -------------------------
# 1) key parsing
# -------------------------
KEY_PATTERNS = [
    re.compile(
      r"^(?P<prefix>.*?)(?P<module>.+?)\.lora_A\.(?P<adapter>[^.]+)\.loraA\.(?P<e>\d+)\.weight$"
    ),
    re.compile(
      r"^(?P<prefix>.*?)(?P<module>.+?)\.lora_B\.(?P<adapter>[^.]+)\.loraB\.(?P<e>\d+)\.weight$"
    ),
]

def parse_lora_key(k: str):
    for pat in KEY_PATTERNS:
        m = pat.match(k)
        if m is None:
            continue
        module = m.group("module")
        adapter = m.group("adapter")
        e = int(m.group("e"))
        if ".lora_A." in k:
            return module, adapter, "A", e
        if ".lora_B." in k:
            return module, adapter, "B", e
    return None


# -------------------------
# 2) IO helpers
# -------------------------
def load_state_dict(path: str) -> Dict[str, torch.Tensor]:
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    if path.endswith(".safetensors"):
        if safe_load is None:
            raise RuntimeError("safetensors not available, please pip install safetensors")
        return safe_load(path, device="cpu")
    # fallback torch
    return torch.load(path, map_location="cpu")


def find_adapter_model(run_root: str, task_id: int, adapter_dirname: str, prefer_safetensors: bool = True) -> str:
    """
    默认匹配你的保存结构：
      <run_root>/<task_id>/<adapter_dirname>/adapter_model.safetensors
    """
    base = os.path.join(run_root, str(task_id), adapter_dirname)
    cand1 = os.path.join(base, "adapter_model.safetensors")
    cand2 = os.path.join(base, "adapter_model.bin")

    if prefer_safetensors and os.path.isfile(cand1):
        return cand1
    if os.path.isfile(cand2):
        return cand2
    if os.path.isfile(cand1):
        return cand1

    raise FileNotFoundError(f"Cannot find adapter_model in: {base}")


def load_Iagg(run_root: str, task_id: int) -> Dict[str, torch.Tensor]:
    """
    读取 moelora_cl_state_task_{task_id}.pt 里的 I_agg dict:
      I_agg[module_name] = [E, r]
    """
    p = os.path.join(run_root, f"moelora_cl_state_task_{task_id}.pt")
    if not os.path.isfile(p):
        raise FileNotFoundError(p)
    state = torch.load(p, map_location="cpu")
    I_agg = state.get("I_agg", None)
    if I_agg is None:
        raise ValueError(f"'I_agg' not found in {p}")
    return I_agg


def resolve_module_name(Iagg: Dict[str, torch.Tensor], module_name_from_keys: str) -> Optional[str]:
    """
    优先 exact match；否则用 suffix match（防止 'base_model.model.' 之类前缀差异）。
    """
    if module_name_from_keys in Iagg:
        return module_name_from_keys

    # suffix candidates
    keys = list(Iagg.keys())
    cand = [k for k in keys if k.endswith(module_name_from_keys)]
    if len(cand) == 1:
        return cand[0]
    if len(cand) > 1:
        # 选更短（更贴近真实模块名）或更长都行，这里选最短避免过度前缀
        cand = sorted(cand, key=len)
        return cand[0]

    # 反过来：keys 里的可能更短
    cand2 = [k for k in keys if module_name_from_keys.endswith(k)]
    if len(cand2) == 1:
        return cand2[0]
    if len(cand2) > 1:
        cand2 = sorted(cand2, key=len)
        return cand2[0]

    return None


# -------------------------
# 3) Compute update magnitude u(e,j)
# -------------------------
def compute_rank_update_magnitude(
    sd_prev: Dict[str, torch.Tensor],
    sd_cur: Dict[str, torch.Tensor],
    target_module: str,
    target_adapter: str,
) -> Tuple[Dict[int, torch.Tensor], Dict[int, torch.Tensor]]:
    """
    返回：
      uA_by_e[e] = [r]   where uA[e,j] = ||ΔA[e,j,:]||_2
      uB_by_e[e] = [r]   where uB[e,j] = ||ΔB[e,:,j]||_2
    """
    uA_by_e: Dict[int, torch.Tensor] = {}
    uB_by_e: Dict[int, torch.Tensor] = {}

    common_keys = set(sd_prev.keys()).intersection(set(sd_cur.keys()))

    for k in common_keys:
        parsed = parse_lora_key(k)
        if parsed is None:
            continue
        mod, adapter, branch, e = parsed
        if mod != target_module:
            continue
        if adapter != target_adapter:
            continue

        W0 = sd_prev[k].to(torch.float32)
        W1 = sd_cur[k].to(torch.float32)
        dW = (W1 - W0)

        if branch == "A":
            # A: [r, d_in] => row-wise norm over d_in
            if dW.dim() != 2:
                continue
            u = torch.linalg.vector_norm(dW, ord=2, dim=1)  # [r]
            uA_by_e[e] = u
        else:
            # B: [d_out, r] => col-wise norm over d_out
            if dW.dim() != 2:
                continue
            u = torch.linalg.vector_norm(dW, ord=2, dim=0)  # [r]
            uB_by_e[e] = u

    return uA_by_e, uB_by_e


def stack_to_matrix(u_by_e: Dict[int, torch.Tensor], E: int, r: int) -> torch.Tensor:
    """
    把 dict(e->[r]) 填成 [E, r]，缺失填 nan
    """
    M = torch.full((E, r), float("nan"), dtype=torch.float32)
    for e, u in u_by_e.items():
        if e < 0 or e >= E:
            continue
        u = u.view(-1)
        rr = min(r, u.numel())
        M[e, :rr] = u[:rr]
    return M


# -------------------------
# 4) Quantile statistics + plots
# -------------------------
def quantile_bins_by_count(x: np.ndarray, n_bins: int) -> List[np.ndarray]:
    """
    返回 list，每个元素是一组 indices（按 x 从小到大等量分桶）。
    不依赖分位阈值，避免大量重复值导致空桶。
    """
    idx = np.argsort(x)
    splits = np.array_split(idx, n_bins)
    return [s for s in splits if s.size > 0]


def compute_quantile_curve(I: np.ndarray, U: np.ndarray, n_bins: int = 10):
    """
    I,U: 1D, 同长度，包含 nan 会被过滤
    输出：bin_id(1..B), median, p25, p75, bin_I_median
    """
    mask = np.isfinite(I) & np.isfinite(U)
    I = I[mask]
    U = U[mask]
    if I.size == 0:
        raise ValueError("No valid points after filtering NaNs.")

    bins = quantile_bins_by_count(I, n_bins=n_bins)
    xs = []
    med = []
    p25 = []
    p75 = []
    I_med = []

    for bi, ids in enumerate(bins, start=1):
        vals = U[ids]
        xs.append(bi)
        med.append(np.median(vals))
        p25.append(np.percentile(vals, 25))
        p75.append(np.percentile(vals, 75))
        I_med.append(np.median(I[ids]))

    return np.array(xs), np.array(med), np.array(p25), np.array(p75), np.array(I_med)


def set_pretty_style():
    # 字体尽量稳妥：DejaVu 系列在大多数环境都有；尺寸走论文友好风
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "figure.titlesize": 14,
        "axes.linewidth": 0.8,
        "savefig.bbox": "tight",
    })


def plot_quantile(
    I: np.ndarray,
    U: np.ndarray,
    out_path: str,
    title: str,
    n_bins: int = 10,
    y_log1p: bool = True,
):
    set_pretty_style()

    I1 = I.copy()
    U1 = U.copy()

    if y_log1p:
        U_plot = np.log1p(U1)
        ylab = r"$\log(1 + \|\Delta W\|_2)$ (per-rank)"
    else:
        U_plot = U1
        ylab = r"$\|\Delta W\|_2$ (per-rank)"

    xs, med, p25, p75, I_med = compute_quantile_curve(I1, U_plot, n_bins=n_bins)

    plt.figure(figsize=(7.2, 4.6))
    plt.plot(xs, med, marker="o", linewidth=1.8, label="Median")
    plt.fill_between(xs, p25, p75, alpha=0.25, label="IQR (25–75%)")

    # x 轴不直接放 I 数值（容易受尺度影响），用“重要性分位桶”
    plt.xticks(xs, [f"{i*10:d}–{(i+1)*10:d}%" for i in range(len(xs))], rotation=0)
    plt.xlabel("Importance quantile (based on $I_{agg}^{(k-1)}[e,j]$)")
    plt.ylabel(ylab)
    plt.title(title)

    # 给个小注：每个桶的 I 中位数（可选，默认不写满图；这里写一行摘要）
    plt.text(
        0.02, 0.02,
        f"Bin $I$ median range: [{I_med.min():.3g}, {I_med.max():.3g}]",
        transform=plt.gca().transAxes,
        fontsize=10,
        alpha=0.9
    )

    plt.grid(True, linewidth=0.5, alpha=0.35)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=240)
    plt.close()


def plot_hexbin(
    I: np.ndarray,
    U: np.ndarray,
    out_path: str,
    title: str,
    eps: float = 1e-12,
):
    set_pretty_style()

    mask = np.isfinite(I) & np.isfinite(U)
    I = I[mask]
    U = U[mask]
    if I.size == 0:
        raise ValueError("No valid points for hexbin.")

    x = np.log10(I + eps)
    y = np.log10(U + eps)

    plt.figure(figsize=(7.0, 5.0))
    hb = plt.hexbin(x, y, gridsize=55, bins="log", mincnt=1)  # 默认 colormap，稳定不花
    cb = plt.colorbar(hb)
    cb.set_label("log10(count)")

    plt.xlabel(r"$\log_{10}(I_{agg}^{(k-1)}[e,j] + \epsilon)$")
    plt.ylabel(r"$\log_{10}(\|\Delta W\|_2 + \epsilon)$")
    plt.title(title)

    plt.grid(True, linewidth=0.5, alpha=0.25)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=240)
    plt.close()


# -------------------------
# 5) correlations
# -------------------------
def corr_stats(I: np.ndarray, U: np.ndarray, eps: float = 1e-12) -> Dict[str, float]:
    mask = np.isfinite(I) & np.isfinite(U)
    I = I[mask]
    U = U[mask]
    if I.size < 5:
        return {"spearman_raw": np.nan, "pearson_raw": np.nan, "spearman_log": np.nan, "pearson_log": np.nan}

    # raw
    sr, _ = spearmanr(I, U)
    pr, _ = pearsonr(I, U)

    # log
    Il = np.log10(I + eps)
    Ul = np.log10(U + eps)
    sl, _ = spearmanr(Il, Ul)
    pl, _ = pearsonr(Il, Ul)

    return {
        "spearman_raw": float(sr),
        "pearson_raw": float(pr),
        "spearman_log": float(sl),
        "pearson_log": float(pl),
    }


# -------------------------
# main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_root", type=str, required=True)
    ap.add_argument("--k_prev", type=int, required=True, help="previous task id (k-1)")
    ap.add_argument("--k_cur", type=int, required=True, help="current task id (k)")
    ap.add_argument("--adapter_dirname_prev", type=str, default=None, help="e.g. task_3")
    ap.add_argument("--adapter_dirname_cur", type=str, default=None, help="e.g. task_4")
    ap.add_argument("--adapter_name", type=str, default="default", help="adapter field in state_dict keys")
    ap.add_argument("--module_name", type=str, default="", help="exact module name; if empty will auto-pick from weights")
    ap.add_argument("--out_dir", type=str, default=None)
    ap.add_argument("--n_bins", type=int, default=10)
    args = ap.parse_args()

    run_root = os.path.abspath(args.run_root)
    out_dir = args.out_dir or os.path.join(run_root, "offline_analysis_update_vs_I")
    os.makedirs(out_dir, exist_ok=True)

    # adapter dirname default = task_{id}
    dprev = args.adapter_dirname_prev or f"task_{args.k_prev}"
    dcur  = args.adapter_dirname_cur  or f"task_{args.k_cur}"

    w_prev_path = find_adapter_model(run_root, args.k_prev, dprev, prefer_safetensors=True)
    w_cur_path  = find_adapter_model(run_root, args.k_cur,  dcur,  prefer_safetensors=True)

    sd_prev = load_state_dict(w_prev_path)
    sd_cur  = load_state_dict(w_cur_path)

    # auto pick module from weights if needed
    if args.module_name:
        target_module = args.module_name
    else:
        modules = []
        for k in set(sd_prev.keys()).intersection(sd_cur.keys()):
            p = parse_lora_key(k)
            if p is None:
                continue
            mod, adapter, branch, e = p
            if adapter == args.adapter_name:
                modules.append(mod)
        if not modules:
            raise ValueError("Cannot auto-pick module: no LoRA keys matched adapter_name.")
        target_module = sorted(set(modules))[0]

    # load I_agg from k_prev (old importance)
    Iagg_prev = load_Iagg(run_root, args.k_prev)
    resolved = resolve_module_name(Iagg_prev, target_module)
    if resolved is None:
        raise KeyError(
            f"Module name mismatch.\n"
            f"  from weights: {target_module}\n"
            f"  but not found in I_agg of task {args.k_prev}."
        )
    I = Iagg_prev[resolved].to(torch.float32)  # [E, r]
    E_I, R_I = I.shape

    # compute update magnitudes from weights
    uA_by_e, uB_by_e = compute_rank_update_magnitude(sd_prev, sd_cur, target_module, args.adapter_name)

    # decide E,r for stacking: use I_agg shape as anchor
    U_A = stack_to_matrix(uA_by_e, E=E_I, r=R_I)  # [E,r], nan if missing
    U_B = stack_to_matrix(uB_by_e, E=E_I, r=R_I)

    # flatten (e,j)
    I_flat  = I.numpy().reshape(-1)
    UA_flat = U_A.numpy().reshape(-1)
    UB_flat = U_B.numpy().reshape(-1)

    # correlations
    ca = corr_stats(I_flat, UA_flat)
    cb = corr_stats(I_flat, UB_flat)

    txt_path = os.path.join(out_dir, "corr_update_vs_I.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"run_root   = {run_root}\n")
        f.write(f"k_prev     = {args.k_prev}\n")
        f.write(f"k_cur      = {args.k_cur}\n")
        f.write(f"adapter    = {args.adapter_name}\n")
        f.write(f"module(w)  = {target_module}\n")
        f.write(f"module(I)  = {resolved}\n")
        f.write(f"I_shape    = {tuple(I.shape)}\n")
        f.write(f"W_prev     = {w_prev_path}\n")
        f.write(f"W_cur      = {w_cur_path}\n\n")

        f.write("[A branch] corr(I, ||ΔA||)\n")
        for k, v in ca.items():
            f.write(f"  {k}: {v:.6f}\n")
        f.write("\n[B branch] corr(I, ||ΔB||)\n")
        for k, v in cb.items():
            f.write(f"  {k}: {v:.6f}\n")

    # plots
    plot_quantile(
        I_flat, UA_flat,
        out_path=os.path.join(out_dir, "quantile_update_vs_I_A.png"),
        title=f"Quantile: update vs old importance (A) | task {args.k_prev}->{args.k_cur}",
        n_bins=args.n_bins,
        y_log1p=True,
    )
    plot_quantile(
        I_flat, UB_flat,
        out_path=os.path.join(out_dir, "quantile_update_vs_I_B.png"),
        title=f"Quantile: update vs old importance (B) | task {args.k_prev}->{args.k_cur}",
        n_bins=args.n_bins,
        y_log1p=True,
    )

    plot_hexbin(
        I_flat, UA_flat,
        out_path=os.path.join(out_dir, "hexbin_logI_logU_A.png"),
        title=f"Hexbin: log(I) vs log(||ΔA||) | task {args.k_prev}->{args.k_cur}",
    )
    plot_hexbin(
        I_flat, UB_flat,
        out_path=os.path.join(out_dir, "hexbin_logI_logU_B.png"),
        title=f"Hexbin: log(I) vs log(||ΔB||) | task {args.k_prev}->{args.k_cur}",
    )

    print(f"[OK] Saved results to: {out_dir}")
    print(f"  - {os.path.basename(txt_path)}")
    print("  - quantile_update_vs_I_A.png / quantile_update_vs_I_B.png")
    print("  - hexbin_logI_logU_A.png / hexbin_logI_logU_B.png")


if __name__ == "__main__":
    main()
