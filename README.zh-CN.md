# ToolLibrary-Bench

面向大语言模型智能体工具候选排序的确定性合成基准。数据集给出严格时间前向日志、查询—工具相关性标注与成对退化轨迹，使静态检索与历史融合在相同候选池、相同查询和相同可见日志下比较。

配套论文：*Ranking Tool Candidates for Language Model Agents Using Execution History*。
仓库地址：<https://github.com/Mev0000/tool-library-bench>。

## 范围

- 数据完全合成；不重发布真实厂商目录、生产调用日志或第三方工具日志。
- API-Bank 与 ToolRet 仅给出来源链接，仓库只收录由其得到的测量结果。
- 随机种子只改变日志采样；泛化单位为功能类别。

## 规模

80 个功能类别（开发库 60、新增类别 20）；265 个工具（200 + 65）；560 条查询（420 + 140，其中主评估 360 + 120）；基准种子 17,300 条日志，种子 42–71 可确定性重建；成对回放含 5 个干扰工具、查询日 12/18/24、稳定与退化两类轨迹。

## 目录与复现

`data/tool_library_bench.json` 为统一数据；`data/derived/` 为预计算的 TF-IDF/BGE-M3 矩阵；`results/` 为论文读数；`scripts/validate_dataset.py` 与 `scripts/evaluate.py` 给出校验和主指标复现。详见 `docs/reproduce.md`。

数据与文档采用 CC BY 4.0，脚本采用 MIT。
