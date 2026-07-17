import os
import torch
from safetensors.torch import load_file

path = "/home/houzhiyan/CLMM/without_reasoning/llava-v1.5-7b/old_moelora_forget/moeloraArouter_E6_gr16_5e-4/2/task_2"

# 找出权重文件
for fname in os.listdir(path):
    if fname.startswith("adapter_model"):
        fpath = os.path.join(path, fname)
        print("Reading:", fpath)

        if fname.endswith(".safetensors"):
            sd = load_file(fpath)          # ✅ 正确方式
        else:
            sd = torch.load(fpath, map_location="cpu")  # 读 .bin 等

        for k in sd.keys():
            print(k)
        break
