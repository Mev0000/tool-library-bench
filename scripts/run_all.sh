#!/usr/bin/env bash
# 从零重建数据并复现论文主结果。约 3–5 分钟（CPU）。
set -euo pipefail
cd "$(dirname "$0")/.."

echo "[1/5] 构建阶段 1（180 工具 / 300 查询）"
python scripts/build_v1_library.py
echo "[2/5] 构建阶段 2（逐条日志 + train/test 切分）"
python scripts/build_v2_dataset.py
echo "[3/5] 构建阶段 3（陷阱 / 描述不完整 / 50 条日志）"
python scripts/build_v3_dataset.py
echo "[4/5] 追加 exact 接口标签"
python scripts/add_exact_labels.py
echo "[5/5] 校验并统计"
python scripts/validate_dataset.py
python scripts/make_statistics.py

echo
echo "数据已写入 data/。若要与发布版逐字节比对，请执行："
echo "  sha256sum -c SHA256SUMS --ignore-missing"
echo
echo "复现主结果："
echo "  python scripts/calibrate.py      # 调参族上网格搜索"
echo "  python scripts/run_forward.py    # 30 种子严格前向"
echo "  python scripts/analyze.py        # 配对差 / 独立测试集"
echo "  python scripts/run_supplementary_multiseed.py   # 规模 / 标签粒度 / 消融"
