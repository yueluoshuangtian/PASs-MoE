import numpy as np
from scipy import stats

# PASs-MoE
pass_adapt = np.array([50.92, 51.03, 50.61])
pass_last  = np.array([49.61, 47.57, 48.46])

# MLP-MoE
mlp_adapt = np.array([50.87, 50.60, 50.61])
mlp_last  = np.array([46.19, 43.68, 43.36])

def summary_stats(arr):
    mean = np.mean(arr)
    std = np.std(arr, ddof=1)
    ci95 = stats.t.interval(
        0.95, 
        len(arr)-1, 
        loc=mean, 
        scale=std/np.sqrt(len(arr))
    )
    return mean, std, ci95

def paired_ttest(a, b):
    return stats.ttest_rel(a, b)

# Statistics
print("PASs adapt:", summary_stats(pass_adapt))
print("PASs last:", summary_stats(pass_last))
print("MLP adapt:", summary_stats(mlp_adapt))
print("MLP last:", summary_stats(mlp_last))

print("Paired t-test (last):", paired_ttest(pass_last, mlp_last))
print("Paired t-test (adapt):", paired_ttest(pass_adapt, mlp_adapt))
