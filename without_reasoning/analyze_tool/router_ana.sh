python /home/houzhiyan/CLMM/without_reasoning/analyze_tool/router_drift_vs_acc.py \
  --run_root /home/houzhiyan/CLMM/without_reasoning/llava-v1.5-7b/moelora_forget/order1/moeloramlprouter_E2_gr16_ \
  --tasks numglue,art,math,fomc,medical,OCR,science \
  --acc_is_percent \
  --final_acc "[43.06,20.81,40.90,52.32,30.89,21.04,78.74]" \


python /home/houzhiyan/CLMM/without_reasoning/analyze_tool/router_drift_vs_acc.py \
  --run_root /home/houzhiyan/CLMM/without_reasoning/llava-v1.5-7b/moelora_forget/order1/moeloraArouter_E6_gr16_5e-4 \
  --tasks numglue,art,math,fomc,medical,OCR,science \
  --acc_is_percent \
  --final_acc "[49.52,43.22,44.70,66.13,29.99,21.95,83.73]" \
