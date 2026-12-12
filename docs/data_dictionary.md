# 数据字典（Data Dictionary）

本文件逐字段说明发布包中的每个数据文件。所有中文取值均为 UTF-8；时间字段为 Unix 秒（UTC）。

## 1 文件清单

| 路径 | 内容 | 规模 |
|---|---|---:|
| `data/tool_library_bench_v3.json` | 主数据文件：`meta` + `tools` + `queries` + `extension_tools` | 200 / 300 / 2000 |
| `data/splits_family.json` | 功能族级 train/test 划分与角色 | 60 族 |
| `data/stats_summary.json` | 由脚本计算的统计摘要 | — |
| `data/derived/*.npy` | 预计算的静态分数与相关性矩阵（200×300） | 2 个 |
| `results/*.json` | 论文主结果、稳健性、标定与审计读数 | 8 个 |
| `schema/*.schema.json` | 工具 / 查询 / 日志的 JSON Schema | 3 个 |

## 2 主数据文件 `tool_library_bench_v3.json`

顶层为对象：

| 字段 | 类型 | 说明 |
|---|---|---|
| `meta` | object | 数据集元信息与标注规则（见 §2.1） |
| `tools` | array[200] | 工具库（含日志） |
| `queries` | array[300] | 查询（含标注与查询时刻） |
| `extension_tools` | array[2000] | 扩展干扰工具（仅用于候选规模实验，不含日志与 split） |

### 2.1 `meta` 字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `name` | string | 固定为 `ToolLibrary-Bench` |
| `version` | string | 数据集版本，本包为 `v3` |
| `seed_tag` | string | 构建盐值 `20261202`，参与 SHA-256 派生 |
| `construction` | string | 构建方式声明（固定词表 + 索引轮换，无随机数、无外部数据） |
| `n_domains` / `n_families` | int | 12 / 60 |
| `n_labeled_tools` | int | 有标注工具 180（60 族 × 3 变体） |
| `n_trap_tools` | int | 陷阱工具 20 |
| `n_under_specified_tools` | int | 描述不完整工具 20 |
| `n_queries` / `n_extension_tools` | int | 300 / 2000 |
| `n_unseen_families` | int | 未见族 6（仅冷启动） |
| `variant_types` | object | 五种变体的中文释义 |
| `query_groups` | object | 五个查询组的释义 |
| `role_split` | object | 60 族按角色三分：陷阱族 / 描述不完整族 / 普通族各 20 |
| `label_rule` | string | `expected_tools` = 同族 3 个变体 |
| `exact_tool_label_rule` | string | `exact_compatible_tools` 仅 `*-atomic` |
| `label_kinds` | array | `family` 与 `exact_tool` 两种标注粒度 |
| `trap_rule` | string | 陷阱工具构造规则 |
| `under_rule` | string | 描述不完整工具构造规则 |
| `logs` | object | 日志生成规则：每工具 50 条、SHA-256 确定性、seed 42–71、冷启动为 0 条 |
| `split` | object | 族级 40/20 切分规则 |
| `query_time` | string | 300 条查询按 id 序均匀分布于过去 30 天 |
| `boundary` | string | 数据边界声明（非真实工具池、非真实执行轨迹） |

### 2.2 `tools[]` 字段

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `id` | string | ✓ | `F{000-059}-{atomic\|overlap\|param\|under_specified\|trap}` |
| `name` | string | ✓ | 工具中文名 |
| `domain` | string | ✓ | 12 个业务域之一 |
| `family_id` | string | ✓ | 功能族编号 `F000`–`F059` |
| `family_name` | string | ✓ | 功能族中文名 |
| `variant_type` | enum | ✓ | `atomic` 标准实现 / `overlap` 同义改写+不同接口 / `param` 参数化实现 / `under_specified` 描述去族名 / `trap` 陷阱 |
| `description` | string | ✓ | 自然语言描述，静态检索的文本输入 |
| `tags` | array[string] | ✓ | 领域/技术标签；陷阱工具的 tags 不含族名 |
| `input_schema` | object | ✓ | `required`（必填参数）、`format`、`interface`（如“同步 REST 单次调用”） |
| `output_schema` | object | ✓ | `fields`（输出字段）、`format` |
| `constraints` | object | ✓ | `exclusion`（不适用范围）、`max_concurrency`、`auth_scope` |
| `resource` | object | ✓ | `avg_memory_mb`、`avg_latency_ms`、`requires_gpu/db/api`、`p99_latency_ms`（式(1) 的 `T_max`） |
| `version` | string | ✓ | 工具版本号（占位，统一 `1.0`） |
| `is_unseen` | bool | ✓ | 属 6 个未见族时为 `true` |
| `pseudo_history` | object | ✓ | 工具侧画像参数：`n_logs`、`accuracy`、`block_rate`；日志轨迹据此抽样 |
| `split` | enum | ✓ | `train` / `test`，按族一致 |
| `logs` | array | ✓ | 调用日志数组，无历史工具为空数组 |
| `is_trap` | bool | 仅陷阱 | 恒 `true` |
| `true_quality` | number | 仅陷阱 | 真实质量参数 `0.20` |
| `early_sr` | number | 仅陷阱 | 早期成功率 `0.90` |
| `recent_sr` | number | 仅陷阱 | 近期成功率 `0.10`（v3 标定值） |
| `lat_growth` | number | 仅陷阱 | 近期时延增长系数 `2.5` |

**`logs[]` 字段**：`timestamp`（Unix 秒）、`success`（bool）、`latency_ms`（number）、
`concurrency`（int，≥8 判为阻塞）、`accuracy`（0–1）。

## 3 `queries[]` 字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | string | `QF{000-059}-{N\|V\|H\|P\|PH}` |
| `text` | string | 任务描述 |
| `group` | enum | `normal` / `normal_variant` / `hard_overlap` / `paraphrase` / `paraphrase_hint` |
| `expected_tools` | array[3] | 同族 3 个变体 id，召回判定口径（多正例） |
| `exact_compatible_tools` | array[1] | 仅 `*-atomic`，标签粒度实验用 |
| `family_id` / `domain` | string | 所属族与业务域 |
| `is_unseen` | bool | 是否属未见族 |
| `tq` | number | 查询时刻（Unix 秒）；严格前向评估只可见 `timestamp < tq` 的日志 |
| `split` | enum | `train` / `test`，与所属族一致 |

## 4 `splits_family.json`

| 字段 | 类型 | 说明 |
|---|---|---|
| `unit` | string | 固定 `family`（按功能族切分，避免同族泄漏） |
| `n_train` / `n_test` | int | 40 / 20 |
| `families` | object | `F000`…`F059` → `{split, role, domain, family_name}`；`role ∈ {normal, under, trap}` |

## 5 `data/stats_summary.json`

由 `scripts/make_statistics.py` 计算，字段与 `docs/statistics.md` 表格一一对应
（规模、变体/域/组分布、日志统计、文本长度、时间范围）。

## 6 `results/*.json`

| 文件 | 内容 |
|---|---|
| `forward_by_group.json` | 30 种子严格前向的分组 R@1（按查询组） |
| `main_results_30seed.json` | 主指标：按族角色分解、两项配对差与 95% CI、独立 test 集 |
| `calibration_train_grid.json` | 调参族上 `c0 / ω_max / λ` 网格与最优组合 |
| `boundaries_30seed.json` | 规模（200/500/2000）、标签粒度、编码器替换、消融的 30 种子读数 |
| `boundaries_seed42.json` | 同一批子实验的单种子（seed 42）读数，供对照 |
| `audit_contrasts_and_family_equal.json` | 复算的均值、族等权、Bonferroni 区间 |
| `audit_tau_sweep.json` | τ ∈ {12, 72, 168, 336, 720} h 的 R@1 |
| `audit_seed_sd.json` | 30 个种子的均值与标准差 |

## 7 命名与版本约定

- 目录与文档用小写连字符；数据文件用下划线。
- 版本号遵循 `vMAJOR`：结构不兼容变更升 `v4`，仅数值/文案修订在 `CHANGELOG.md` 记录。
- 每个文件的内容哈希见仓库根目录 `SHA256SUMS`（`sha256sum -c` 可校验）。
