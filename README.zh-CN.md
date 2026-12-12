# ToolLibrary-Bench v3（中文说明）

面向大模型智能体（Agent）**工具候选排序 / Top-K 工具召回**的确定性合成基准。它的用途不是
“再做一个工具检索数据集”，而是把一个问题做成可复算的实验：**在静态文本检索之上，执行历史
到底有没有增益、什么条件下没有**。为此数据里刻意放了两类会让静态检索出错的样本：

- **陷阱工具**：静态描述贴近标准实现（族名适度堆砌，TF-IDF 得分高），但历史近期明显退化；
- **描述不完整工具**：是正确答案，但描述被去掉族名字面串，静态检索会漏检。

本数据配套论文《基于合成执行历史与静态检索融合的工具候选排序方法》，仓库保证论文中的每个
读数都能重算。

**仓库地址**：<https://github.com/Mev0000/tool-library-bench>　**版本**：v3.0.0

> **边界**：全部为合成数据，不含真实厂商目录、真实生产执行轨迹或第三方数据，
> 详见 [`docs/provenance.md`](docs/provenance.md) 与第 7 节限制。

---

## 1 要点

- **200 个工具 / 12 个业务域 / 60 个功能族**，族内最多五种变体
  （`atomic` 标准实现、`overlap` 同义改写+不同接口、`param` 参数化实现、
  `under_specified` 描述去族名、`trap` 陷阱）。
- **四类样本同库共存**：正常、陷阱、描述不完整、冷启动（无历史）。
- **300 条查询**、五个难度组；其中 **240 条**计入主召回指标，去模板化改写组单列。
- **6 400 条带时间戳日志**（每个有历史工具 50 条）；用 SHA-256 可从 **30 个种子**（42–71）
  逐条重生成，全程无随机数。
- **严格时间前向协议**：查询时刻 `t_q` 只可见 `timestamp < t_q` 的日志。
- **族级 40/20 train–test 切分**：调参族与测试族整族隔离，测试族不参与调参。
- 附带 **预计算矩阵**（TF-IDF 静态分数、BGE-M3 查询—工具相关性），保证精确复现。

## 2 目录结构

```
.
├── README.md / README.zh-CN.md
├── LICENSE                 # CC BY 4.0 —— 数据与文档
├── LICENSE-CODE            # MIT —— 脚本
├── CITATION.cff
├── CHANGELOG.md
├── SHA256SUMS
├── data/
│   ├── tool_library_bench_v3.json    # 主数据（工具 + 查询 + 扩展干扰工具）
│   ├── splits_family.json            # 60 族的 split 与角色
│   ├── stats_summary.json            # 机器可读统计
│   └── derived/                      # 200×300 分数矩阵及说明
├── schema/                           # 工具 / 查询 / 日志的 JSON Schema
├── docs/
│   ├── data_dictionary.md            # 逐字段说明
│   ├── provenance.md                 # 来源、生成流程、边界
│   ├── statistics.md                 # 规模与分布（脚本生成）
│   └── reproduce.md                  # 环境与复现步骤
├── results/                          # 论文读数（主结果、边界、审计）
└── scripts/                          # 构建、实验、校验、统计脚本
```

## 3 数据一览

| 项目 | 数值 |
|---|---:|
| 工具总数 | 200（180 有标注 + 20 陷阱） |
| 业务域 / 功能族 | 12 / 60（train 40、test 20） |
| 有历史工具 / 冷启动工具 | 128 / 72 |
| 日志条数 | 6 400（每工具 50 条） |
| 查询数 | 300（主召回 240 + 去模板化 60） |
| 扩展干扰工具 | 2 000 |
| 标注粒度 | `family`（同族 3 个）/ `exact_tool`（仅 atomic） |
| 时间范围（UTC） | 2026-11-02 至 2026-12-02 |

分布细节（按域、变体、查询组、日志统计）见 [`docs/statistics.md`](docs/statistics.md)，由
`scripts/make_statistics.py` 从数据直接生成，不手工填写。

## 4 快速开始

```bash
python -m pip install -r scripts/requirements.txt   # 只跑实验装 numpy/jieba/scikit-learn
python scripts/validate_dataset.py                  # 结构与标注校验
python scripts/make_statistics.py                   # 生成 docs/statistics.md
sha256sum -c SHA256SUMS --ignore-missing            # 文件完整性
```

从零重建数据（仅标准库，约 1 分钟）：

```bash
bash scripts/run_all.sh
```

复现论文主结果（CPU，约 3–5 分钟）：

```bash
python scripts/calibrate.py
python scripts/run_forward.py
python scripts/analyze.py
python scripts/run_supplementary_multiseed.py
```

## 5 评价协议

- 指标：有效工具集合（`expected_tools`）的 **R@1**，另记 R@5；库内无任何有效工具的查询不计入。
- 可见性：严格时间前向（`timestamp < t_q`），参数标定后冻结。
- 统计：30 个日志种子；4 000 次分层 bootstrap（先抽种子再抽查询）；三项主比较做 Bonferroni 校正。
- 调参：融合权重、权重上限、探索系数仅在 40 个调参族上网格搜索，20 个测试族只报告一次。

## 6 本数据可复现的读数

| 设置 | 读数 |
|---|---:|
| 本文融合 R@1（240 条，30 种子） | **0.9906** |
| TF-IDF 静态 R@1 | 0.8833 |
| 固定 0.5/0.5 融合 R@1 | 0.9774 |
| 融合 − 静态 | +0.1072，95% CI [0.0999, 0.1147] |
| 融合 − 固定融合 | +0.0132，95% CI [0.0079, 0.0186] |
| 独立测试族（80 条） | 0.9967 vs 0.9000 → **+0.0967** |
| 候选规模 200 / 500 / 2 000 | 0.9906 / 0.9363 / 0.9326 |
| 标签粒度 family / exact | 0.9906 / 0.1269 |
| 静态编码器 BGE-M3 / TF-IDF | 0.9708 / 0.8833 |
| 消融：去探索项 / 去动态分 | 0.9582 / 0.9792 |
| BGE-M3 静态 + 融合 | 0.9876（增益 +0.0168，95% CI [0.0126, 0.0210]） |
| 内存率代理 R<θR 与 R≥θR | 0.9519 与 0.9906（36.8% 冷启动工具失去探索项） |
| τ = 12/72/168/336/720 h | 0.9344 / 0.9843 / 0.9906 / 0.9901 / 0.9879 |
| 族级聚类区间：−静态 / −固定 | [0.0486, 0.1750] / [0.0021, 0.0254] |

完整记录见 [`results/`](results/)，步骤见 [`docs/reproduce.md`](docs/reproduce.md)。

## 7 限制

1. 合成工具库：描述与接口模式为生成文本，不是真实企业目录，规模（200）远小于真实场景。
2. 合成日志：由工具画像抽样，50 条样本下成功率存在二项抽样波动。
3. 标注规则单一：正例固定为同族三变体，未引入人工相关性分级。
4. 单库、单语言（中文）：跨库与跨语言泛化未验证。
5. 陷阱与描述不完整样本各 20 个，是设计比例，不代表真实分布。

## 8 许可与引用

- **数据与文档**：CC BY 4.0，见 [`LICENSE`](LICENSE)。
- **代码**：MIT，见 [`LICENSE-CODE`](LICENSE-CODE)。
- 引用信息见 [`CITATION.cff`](CITATION.cff)。

```bibtex
@dataset{zhao2026toollibrarybench,
  author    = {Zhao, Yiwei and Liu, Feng},
  title     = {{ToolLibrary-Bench}: A Deterministic Synthetic Benchmark for Tool Candidate Ranking},
  year      = {2026},
  version   = {3.0.0},
  publisher = {Nanjing University, State Key Laboratory},
  license   = {CC BY 4.0}
}
```

## 9 联系方式

问题与建议请在本仓库提 issue。作者单位：南京大学 国家重点实验室。
