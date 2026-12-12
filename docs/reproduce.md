# 复现说明（Reproduction）

## 1 环境

- Python ≥ 3.9（论文环境 3.13）
- 构建数据、校验、统计：**仅需标准库**
- 运行实验：`numpy`、`jieba`、`scikit-learn`（TF-IDF 静态轨）
- 重算 BGE-M3 相关性矩阵：`onnxruntime`、`tokenizers`，并需模型文件（ONNX）；否则直接使用
  `data/derived/bge_m3_query_tool_relevance_200x300.npy`

```bash
python -m pip install -r scripts/requirements.txt
```

## 2 从零重建数据（约 1 分钟）

```bash
bash scripts/run_all.sh
```

依次执行：`build_v1_library.py` → `build_v2_dataset.py` → `build_v3_dataset.py` →
`add_exact_labels.py` → `validate_dataset.py` → `make_statistics.py`。
重建后可用校验和确认与发布版一致：

```bash
sha256sum -c SHA256SUMS --ignore-missing
```

> 说明：JSON 序列化（缩进/键序）在不同 Python 版本下可能不同，`SHA256SUMS` 针对发布文件；
> 重建文件的**语义**应与发布版一致，可用 `scripts/validate_dataset.py` 与
> `scripts/make_statistics.py` 的输出核对。

## 3 复现论文主结果（约 3–5 分钟，CPU 即可）

```bash
python scripts/calibrate.py                  # 调参族网格搜索，输出 results/calibration_train_grid.json
python scripts/run_forward.py                # 30 种子严格前向，输出 results/forward_by_group.json
python scripts/analyze.py                    # 配对差 bootstrap + 独立 test 集，输出 results/main_results_30seed.json
python scripts/run_supplementary_multiseed.py # 规模/标签粒度/编码器/消融（30 种子）
```

`scripts/run_supplementary.py` 为同一批子实验的单种子版本，用于对照，非必需。

### 期望读数（与 `results/` 中文件一致）

| 实验 | 指标 | 数值 |
|---|---|---:|
| 主实验（240 条，30 种子） | 本文融合 R@1 | 0.9906 |
| | 静态 TF-IDF R@1 | 0.8833 |
| | 固定 0.5/0.5 融合 R@1 | 0.9774 |
| | 融合 − 静态 | +0.1072，95% CI [0.0999, 0.1147] |
| | 融合 − 固定 | +0.0132，95% CI [0.0079, 0.0186] |
| 独立 test 集（20 族 / 80 条） | 融合 / 静态 / 提升 | 0.9967 / 0.9000 / +0.0967 |
| 候选规模（30 种子） | 200 / 500 / 2000 工具 | 0.9906 / 0.9363 / 0.9326 |
| 标签粒度（30 种子） | family / exact | 0.9906 / 0.1269 |
| 编码器（静态轨） | BGE-M3 / TF-IDF | 0.9708 / 0.8833 |
| 消融（30 种子） | 去探索项 / 去动态分 | 0.9582 / 0.9792 |
| 时间常数 τ | 12–720 h | 0.9906（极差 0） |

## 4 目录约定

脚本以“仓库根目录”为工作目录：

```
<repo>/
├── data/          # 数据与派生矩阵
├── results/       # 实验输出
└── scripts/       # 构建、实验、校验脚本
```

脚本内 `WORK = dirname(dirname(__file__))`，因此请保持上述层级；从其他目录调用时先 `cd` 到仓库根。

## 5 常见问题

| 现象 | 原因与处理 |
|---|---|
| `FileNotFoundError: data/stage1_library.json` | 未按顺序执行阶段 1→2→3，或工作目录不在仓库根 |
| 重建后哈希不一致 | JSON 键序/缩进差异；用 `validate_dataset.py` 与 `stats_summary.json` 核对语义 |
| BGE-M3 矩阵缺失 | 直接用 `data/derived/*.npy`；需要重算时按 `scripts/core/bge_encoder.py` 指定模型路径 |
| 结果与论文有末位差异 | bootstrap 的随机种子固定为 `20261212`，若改动实现请固定该种子 |
