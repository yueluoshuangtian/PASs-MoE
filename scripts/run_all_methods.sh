#!/usr/bin/env bash
# 顺序跑多个 CL 方法的完整持续学习（每个方法 = 一次性单启动、进程内顺序过全部任务，
# 训练→逐任务评测一气呵成；方法之间是干净的进程退出，不会有 deepspeed 重启卡顿）。
#
# 用法: bash scripts/run_all_methods.sh [order1|order2] ["m1 m2 ..."]
#   order1 = 正序 numglue,art,math,fomc,medical,OCR,science （默认）
#   order2 = 逆序 science,OCR,medical,fomc,math,art,numglue
#   方法列表默认 = moelora none ewc mas lwf der l2p
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$HERE/configs/paths.env"

ORDER="${1:-order1}"
METHODS="${2:-moelora none ewc mas lwf der l2p}"
if [ "$ORDER" = "order2" ]; then
  TASKS="science,OCR,medical,fomc,math,art,numglue"
else
  TASKS="numglue,art,math,fomc,medical,OCR,science"
fi
echo "[run_all] order=$ORDER tasks=$TASKS methods: $METHODS"

for M in $METHODS; do
  echo "==================== $(date) 方法 $M ($ORDER) ===================="
  bash "$HERE/scripts/train_passmoe.sh" "$M" 2 16 1e-4 "$TASKS"
  rc=$?
  echo "[run_all] $M 结束 rc=$rc"
  # 让上一个 deepspeed 完全退出释放显存，再起下一个方法（干净退出，无需 kill）
  sleep 20
done
echo "[run_all] 全部方法完成。产物在 $OUTPUT_ROOT"
