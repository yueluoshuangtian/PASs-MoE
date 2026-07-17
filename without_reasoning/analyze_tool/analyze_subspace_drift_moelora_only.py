# -*- coding: utf-8 -*-
"""
Analyze CoIN-MoE-LoRA subspaces WITHOUT loading base model.

Assumptions about your saving scheme:
ROOT/
  1/task_1/adapter_model.safetensors (or .bin)
  2/task_2/adapter_model.safetensors
  ...
  7/task_7/adapter_model.safetensors

Each task_k dir contains ONLY the adapter learned after finishing task k.
So:
- We can do inter-adapter overlap analysis across {task_1..task_T}.
- We cannot do strict intra-adapter drift for task_1 across stages,
  because stage_7 does not store task_1 again.
We therefore provide:
  (A) inter-adapter overlap,
  (B) "proxy drift" where task_1 subspace is compared with task_k subspace.
"""

import os
import re
import json
import glob
import math
from typing import Dict, List, Tuple, Optional

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------
# IO helpers
# ----------------------------

def _find_adapter_file(task_dir: str) -> Optional[str]:
    """
    Prefer safetensors if exists, else fall back to .bin.
    """
    cand_st = os.path.join(task_dir, "adapter_model.safetensors")
    cand_bin = os.path.join(task_dir, "adapter_model.bin")
    if os.path.isfile(cand_st):
        return cand_st
    if os.path.isfile(cand_bin):
        return cand_bin

    # Sometimes user may have different naming, try glob
    glb = glob.glob(os.path.join(task_dir, "*.safetensors"))
    if glb:
        return glb[0]
    glb = glob.glob(os.path.join(task_dir, "*.bin"))
    if glb:
        return glb[0]
    return None


def load_state_dict(path: str) -> Dict[str, torch.Tensor]:
    """
    Load adapter state dict from safetensors or torch bin.
    """
    if path.endswith(".safetensors"):
        try:
            from safetensors.torch import load_file
        except Exception as e:
            raise RuntimeError(
                "Need safetensors to load .safetensors files. "
                "Please pip install safetensors."
            ) from e
        sd = load_file(path, device="cpu")
        return sd
    else:
        # torch .bin
        sd = torch.load(path, map_location="cpu")
        if not isinstance(sd, dict):
            raise RuntimeError(f"Unexpected state_dict type from {path}: {type(sd)}")
        return sd


# ----------------------------
# Key parsing
# ----------------------------

# Example keys you showed:
# base_model.model.model.layers.30.self_attn.v_proj.lora_A.task_2.loraA.1.weight
# base_model.model.model.layers.31.mlp.down_proj.lora_B.task_2.loraB.0.weight

LORA_A_PAT = re.compile(r"(.*)\.lora_A\.(task_\d+)\.loraA\.(\d+)\.weight$")
LORA_B_PAT = re.compile(r"(.*)\.lora_B\.(task_\d+)\.loraB\.(\d+)\.weight$")

def extract_expert_mats(
    sd: Dict[str, torch.Tensor],
    adapter_name: str,
    which: str = "A",
) -> Dict[str, List[torch.Tensor]]:
    """
    Return:
      module_key -> list_of_expert_weight_tensors

    module_key is the "base module path" before ".lora_A/B..."
      e.g. base_model.model.model.layers.31.mlp.down_proj

    which: "A" or "B"
    """
    out: Dict[str, List[Tuple[int, torch.Tensor]]] = {}

    pat = LORA_A_PAT if which.upper() == "A" else LORA_B_PAT

    for k, v in sd.items():
        m = pat.match(k)
        if not m:
            continue
        base_key, ad_name, expert_idx = m.group(1), m.group(2), int(m.group(3))
        if ad_name != adapter_name:
            continue
        out.setdefault(base_key, [])
        out[base_key].append((expert_idx, v.detach().cpu()))

    # sort experts and strip idx
    final: Dict[str, List[torch.Tensor]] = {}
    for base_key, lst in out.items():
        lst.sort(key=lambda x: x[0])
        final[base_key] = [w for _, w in lst]
    return final


# ----------------------------
# Subspace construction
# ----------------------------

def orthonormal_basis_from_weight(
    W: torch.Tensor,
    max_rank: Optional[int] = None,
    eps: float = 1e-8
) -> torch.Tensor:
    """
    Build an orthonormal basis for the subspace spanned by rows of W.

    For LoRA-A: W shape [r, d_in].
      The "row space" (in R^{d_in}) is what your functional subspace analysis
      often cares about.
      We can get basis in d_in-dim by QR on W^T:
         W^T: [d_in, r] -> Q: [d_in, r]

    For LoRA-B: W shape [d_out, r].
      The "column space" in R^{d_out} can be captured by QR on W:
         W: [d_out, r] -> Q: [d_out, r]

    We treat:
      - A: basis over input space (d_in)
      - B: basis over output space (d_out)

    Returns Q with shape [d, r_eff].
    """
    W = W.float()
    if W.numel() == 0:
        return torch.empty(0, 0)

    if max_rank is not None:
        # truncate rank dimension if needed (for safety)
        if W.dim() == 2:
            if which_rank_dim(W) == 0:
                W = W[:max_rank, :]
            else:
                W = W[:, :max_rank]

    # Decide strategy by aspect ratio guess:
    # We'll infer later with a helper when called properly.
    # This function assumes caller already chooses correct transform.
    raise NotImplementedError


def basis_A(W_A: torch.Tensor) -> torch.Tensor:
    """
    A weight: [r, d_in]
    Return orthonormal basis U in R^{d_in x r}
    """
    W = W_A.float()
    if W.dim() != 2:
        return torch.empty(0, 0)
    # QR on W^T
    M = W.t()  # [d_in, r]
    # Reduced QR
    Q, R = torch.linalg.qr(M, mode="reduced")
    # Remove near-zero columns if any
    # (rare in LoRA but safe)
    diag = torch.abs(torch.diag(R)) if R.numel() > 0 else torch.tensor([])
    if diag.numel() > 0:
        keep = (diag > 1e-8)
        if keep.any():
            Q = Q[:, keep]
        else:
            Q = Q[:, :1]
    return Q


def basis_B(W_B: torch.Tensor) -> torch.Tensor:
    """
    B weight: [d_out, r]
    Return orthonormal basis U in R^{d_out x r}
    """
    W = W_B.float()
    if W.dim() != 2:
        return torch.empty(0, 0)
    Q, R = torch.linalg.qr(W, mode="reduced")
    diag = torch.abs(torch.diag(R)) if R.numel() > 0 else torch.tensor([])
    if diag.numel() > 0:
        keep = (diag > 1e-8)
        if keep.any():
            Q = Q[:, keep]
        else:
            Q = Q[:, :1]
    return Q


def build_task_subspaces(
    task_dir: str,
    adapter_name: str,
    analyze_B: bool = False,
    E_limit: Optional[int] = None,
) -> Dict[str, Dict]:
    """
    Load adapter weights of ONE task stage and build per-module subspaces.

    Returns dict:
      {
        "A": { module_key: [U_e for each expert] },
        "B": { module_key: [U_e for each expert] }  # optional
      }

    U_e is an orthonormal basis matrix.
    """
    path = _find_adapter_file(task_dir)
    if path is None:
        raise FileNotFoundError(f"No adapter file found under {task_dir}")

    sd = load_state_dict(path)

    A_expert = extract_expert_mats(sd, adapter_name, which="A")
    B_expert = extract_expert_mats(sd, adapter_name, which="B") if analyze_B else {}

    out = {"A": {}, "B": {}}

    # Build A bases
    for mod_key, w_list in A_expert.items():
        if E_limit is not None:
            w_list = w_list[:E_limit]
        bases = [basis_A(w) for w in w_list]
        out["A"][mod_key] = bases

    # Build B bases
    if analyze_B:
        for mod_key, w_list in B_expert.items():
            if E_limit is not None:
                w_list = w_list[:E_limit]
            bases = [basis_B(w) for w in w_list]
            out["B"][mod_key] = bases

    return out


# ----------------------------
# Similarity metrics
# ----------------------------

def subspace_sim_fro(U1: torch.Tensor, U2: torch.Tensor) -> float:
    """
    sim(U1, U2) = || U1^T U2 ||_F

    U1: [d, r1], U2: [d, r2]
    Return float.
    """
    if U1.numel() == 0 or U2.numel() == 0:
        return 0.0
    # ensure same d
    if U1.shape[0] != U2.shape[0]:
        return 0.0
    M = U1.t().mm(U2)
    val = torch.norm(M, p="fro").item()
    return float(val)


def expertwise_module_sim(
    bases1: List[torch.Tensor],
    bases2: List[torch.Tensor],
    reducer: str = "mean"
) -> float:
    """
    Compare two modules' expert subspaces:
      bases1: list of U_e for task i
      bases2: list of U_e for task j

    We pair by expert index up to min(E1,E2) and average sims.
    """
    E = min(len(bases1), len(bases2))
    if E == 0:
        return 0.0
    sims = []
    for e in range(E):
        sims.append(subspace_sim_fro(bases1[e], bases2[e]))
    if reducer == "max":
        return float(max(sims))
    return float(sum(sims) / len(sims))


def task_pair_similarity(
    sub_i: Dict[str, Dict],
    sub_j: Dict[str, Dict],
    which: str = "A",
    reducer_expert: str = "mean",
    reducer_module: str = "mean",
) -> float:
    """
    Aggregate similarity across all matched modules.

    sub_i["A"][mod] -> list of expert bases
    """
    mods_i = sub_i.get(which, {})
    mods_j = sub_j.get(which, {})

    common = sorted(set(mods_i.keys()) & set(mods_j.keys()))
    if not common:
        return 0.0

    vals = []
    for m in common:
        v = expertwise_module_sim(mods_i[m], mods_j[m], reducer=reducer_expert)
        vals.append(v)

    if not vals:
        return 0.0
    if reducer_module == "max":
        return float(max(vals))
    return float(sum(vals) / len(vals))


# ----------------------------
# Task discovery
# ----------------------------

def find_stages(root: str) -> List[int]:
    """
    Find numeric stage folders: 1,2,3...
    """
    stages = []
    for name in os.listdir(root):
        p = os.path.join(root, name)
        if os.path.isdir(p) and name.isdigit():
            stages.append(int(name))
    stages.sort()
    return stages


def stage_task_dir(root: str, stage: int) -> str:
    """
    Your scheme: root/<stage>/task_<stage>/
    """
    return os.path.join(root, str(stage), f"task_{stage}")


# ----------------------------
# Plot helpers
# ----------------------------

def save_heatmap(mat: np.ndarray, labels: List[str], out_path: str, title: str):
    plt.figure(figsize=(10, 8))
    im = plt.imshow(mat, aspect="auto")
    plt.colorbar(im)
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.yticks(range(len(labels)), labels)
    plt.title(title)
    # annotate
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            plt.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_curve(x: List[int], y: List[float], out_path: str, title: str, xlabel: str, ylabel: str):
    plt.figure()
    plt.plot(x, y, marker="o")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


# ----------------------------
# Main analysis
# ----------------------------

def main(
    ROOT: str,
    OUT_DIR: str,
    ANALYZE_B: bool = False,
    E_LIMIT: Optional[int] = None,
    REDUCE_EXPERT: str = "mean",
    REDUCE_MODULE: str = "mean",
    ADAPTER_NAME_FMT: str = "task_{}",
    REFERENCE_TASK: int = 1,
):
    os.makedirs(OUT_DIR, exist_ok=True)

    stages = find_stages(ROOT)
    if not stages:
        raise ValueError(f"No numeric stage folders found under {ROOT}")

    print(f"Found tasks/stages: {stages}")

    # Load subspaces for each stage's adapter
    # Each stage t only has adapter "task_t" in dir root/t/task_t
    subspaces_A: Dict[int, Dict] = {}
    subspaces_B: Dict[int, Dict] = {}

    for t in stages:
        t_dir = stage_task_dir(ROOT, t)
        adapter_name = ADAPTER_NAME_FMT.format(t)
        if not os.path.isdir(t_dir):
            print(f"[WARN] Missing dir: {t_dir}, skip")
            continue

        try:
            subs = build_task_subspaces(
                task_dir=t_dir,
                adapter_name=adapter_name,
                analyze_B=ANALYZE_B,
                E_limit=E_LIMIT,
            )
        except Exception as e:
            print(f"[WARN] Failed to load/parse stage {t} from {t_dir}: {repr(e)}")
            continue

        subspaces_A[t] = subs
        if ANALYZE_B:
            subspaces_B[t] = subs

        # quick stats
        a_keys = len(subs.get("A", {}))
        print(f"[Load] stage {t} adapter {adapter_name} from {t_dir}")
        print(f"  A subspaces: {a_keys} module keys")

    tasks = sorted(subspaces_A.keys())
    if len(tasks) < 2:
        raise ValueError("Need at least 2 tasks with valid subspaces for analysis.")

    labels = [f"task_{t}" for t in tasks]

    # ----------------------------
    # 1) Inter-adapter overlap heatmap (A)
    # ----------------------------
    T = len(tasks)
    mat_A = np.zeros((T, T), dtype=np.float32)

    for i, ti in enumerate(tasks):
        for j, tj in enumerate(tasks):
            if i == j:
                mat_A[i, j] = 0.0
            else:
                sim = task_pair_similarity(
                    sub_i=subspaces_A[ti],
                    sub_j=subspaces_A[tj],
                    which="A",
                    reducer_expert=REDUCE_EXPERT,
                    reducer_module=REDUCE_MODULE,
                )
                mat_A[i, j] = sim

    save_heatmap(
        mat_A,
        labels,
        os.path.join(OUT_DIR, "inter_overlap_A_heatmap.png"),
        title="Inter-adapter Subspace Similarity (A): ||U_i^T U_j||_F"
    )

    # ----------------------------
    # 2) Progressive average overlap curve (A)
    #     avg_{i<j<=t} sim(i,j)
    # ----------------------------
    prog_avg = []
    xs = []
    for k in range(2, T + 1):
        sub_tasks = tasks[:k]
        vals = []
        for i in range(k):
            for j in range(i + 1, k):
                ti, tj = sub_tasks[i], sub_tasks[j]
                vals.append(float(mat_A[tasks.index(ti), tasks.index(tj)]))
        prog_avg.append(float(np.mean(vals)) if vals else 0.0)
        xs.append(sub_tasks[-1])

    save_curve(
        x=xs,
        y=prog_avg,
        out_path=os.path.join(OUT_DIR, "progressive_avg_overlap_A.png"),
        title="Progressive Avg Inter-Task Overlap (A)",
        xlabel="Up to task t",
        ylabel="Mean ||U_i^T U_j||_F"
    )

    # ----------------------------
    # 3) New-vs-Old overlap curve (A)
    #     sim(task_t, mean_{i<t} task_i)
    #     We approximate by averaging pairwise sims.
    # ----------------------------
    new_vs_old = []
    xs2 = []
    for idx in range(1, T):
        t_new = tasks[idx]
        old = tasks[:idx]
        vals = []
        for t_old in old:
            vals.append(float(mat_A[tasks.index(t_new), tasks.index(t_old)]))
        new_vs_old.append(float(np.mean(vals)) if vals else 0.0)
        xs2.append(t_new)

    save_curve(
        x=xs2,
        y=new_vs_old,
        out_path=os.path.join(OUT_DIR, "new_vs_old_overlap_A.png"),
        title="New Task vs Previous Tasks Overlap (A)",
        xlabel="New task t",
        ylabel="Mean overlap with old tasks"
    )

    # ----------------------------
    # 4) Proxy "drift" curve (A)
    #     Using REFERENCE_TASK (default task_1) as anchor.
    #     This is NOT intra-adapter drift, but inter-task divergence.
    # ----------------------------
    if REFERENCE_TASK in tasks:
        ref_idx = tasks.index(REFERENCE_TASK)
        proxy = []
        xs3 = []
        for t in tasks:
            if t == REFERENCE_TASK:
                continue
            sim = float(mat_A[tasks.index(t), ref_idx])
            proxy.append(sim)
            xs3.append(t)

        save_curve(
            x=xs3,
            y=proxy,
            out_path=os.path.join(OUT_DIR, f"proxy_divergence_from_task{REFERENCE_TASK}_A.png"),
            title=f"Proxy Divergence from task_{REFERENCE_TASK} (A)",
            xlabel="Task t",
            ylabel=f"Overlap with task_{REFERENCE_TASK}"
        )

    # ----------------------------
    # 5) Optional: repeat for B
    # ----------------------------
    mat_B = None
    if ANALYZE_B:
        mat_B = np.zeros((T, T), dtype=np.float32)
        for i, ti in enumerate(tasks):
            for j, tj in enumerate(tasks):
                if i == j:
                    mat_B[i, j] = 0.0
                else:
                    sim = task_pair_similarity(
                        sub_i=subspaces_B[ti],
                        sub_j=subspaces_B[tj],
                        which="B",
                        reducer_expert=REDUCE_EXPERT,
                        reducer_module=REDUCE_MODULE,
                    )
                    mat_B[i, j] = sim

        save_heatmap(
            mat_B,
            labels,
            os.path.join(OUT_DIR, "inter_overlap_B_heatmap.png"),
            title="Inter-adapter Subspace Similarity (B): ||U_i^T U_j||_F"
        )

    # ----------------------------
    # 6) Save metrics JSON
    # ----------------------------
    metrics = {
        "root": ROOT,
        "tasks": tasks,
        "labels": labels,
        "reduce_expert": REDUCE_EXPERT,
        "reduce_module": REDUCE_MODULE,
        "analyze_B": ANALYZE_B,
        "E_limit": E_LIMIT,
        "A_inter_overlap_matrix": mat_A.tolist(),
        "progressive_avg_overlap_A": {
            "x": xs,
            "y": prog_avg,
        },
        "new_vs_old_overlap_A": {
            "x": xs2,
            "y": new_vs_old,
        },
    }
    if REFERENCE_TASK in tasks:
        metrics["proxy_divergence_from_ref_A"] = {
            "ref": REFERENCE_TASK,
            "x": xs3 if "xs3" in locals() else [],
            "y": proxy if "proxy" in locals() else [],
            "note": "This is inter-task divergence anchored at ref task, not strict intra-adapter drift."
        }
    if mat_B is not None:
        metrics["B_inter_overlap_matrix"] = mat_B.tolist()

    with open(os.path.join(OUT_DIR, "subspace_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # ----------------------------
    # 7) Save lightweight cache (optional reuse)
    # ----------------------------
    cache = {
        "tasks": tasks,
        "subspaces_A": {t: subspaces_A[t] for t in tasks},
    }
    if ANALYZE_B:
        cache["subspaces_B"] = {t: subspaces_B[t] for t in tasks}

    torch.save(cache, os.path.join(OUT_DIR, "subspace_cache.pt"))

    print(f"\n[Done] Results saved to: {OUT_DIR}")
    print("  - inter_overlap_A_heatmap.png")
    print("  - progressive_avg_overlap_A.png")
    print("  - new_vs_old_overlap_A.png")
    if REFERENCE_TASK in tasks:
        print(f"  - proxy_divergence_from_task{REFERENCE_TASK}_A.png")
    if ANALYZE_B:
        print("  - inter_overlap_B_heatmap.png")
    print("  - subspace_metrics.json")
    print("  - subspace_cache.pt")


if __name__ == "__main__":
    # =========================
    # You control params here
    # =========================
    # ============================================
    # 1) 输入根目录（你的实验目录）
    # ============================================
    ROOT = "/home/houzhiyan/CLMM/without_reasoning/llava-v1.5-7b/old_moelora_forget/moeloraArouter_E6_gr16_5e-4"

    # ============================================
    # 2) 输出目录
    # ============================================
    OUT_DIR = "/home/houzhiyan/CLMM/without_reasoning/llava-v1.5-7b/old_moelora_forget/moeloraArouter_E6_gr16_5e-4/drift"
    
    # Whether also analyze LoRA-B subspace
    ANALYZE_B = False

    # Limit number of experts if you want quick test (None = use all found)
    E_LIMIT = None

    # How to reduce over experts/modules
    REDUCE_EXPERT = "mean"   # "mean" or "max"
    REDUCE_MODULE = "mean"   # "mean" or "max"

    # Your adapter naming scheme
    # This means: stage t expects adapter_name = "task_t" inside the state dict keys.
    ADAPTER_NAME_FMT = "task_{}"

    # Reference anchor for "proxy divergence" curve
    REFERENCE_TASK = 1

    main(
        ROOT=ROOT,
        OUT_DIR=OUT_DIR,
        ANALYZE_B=ANALYZE_B,
        E_LIMIT=E_LIMIT,
        REDUCE_EXPERT=REDUCE_EXPERT,
        REDUCE_MODULE=REDUCE_MODULE,
        ADAPTER_NAME_FMT=ADAPTER_NAME_FMT,
        REFERENCE_TASK=REFERENCE_TASK,
    )
