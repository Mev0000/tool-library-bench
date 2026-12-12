# 派生矩阵（可选，供复现使用）

| 文件 | 形状 | dtype | 含义 | 生成方式 |
|---|---|---|---|---|
| `tfidf_static_scores_200x300.npy` | 200 × 300 | float32 | TF-IDF 静态适配度 `S_stat`，行=工具，列=查询 | jieba 分词 + `TfidfVectorizer(max_features=5000, ngram_range=(1,2))` 余弦，截断到 [0,1] |
| `bge_m3_query_tool_relevance_200x300.npy` | 200 × 300 | float32 | 查询—工具相关性 `μ(i,q)` | BGE-M3（1024 维，ONNX）编码查询与工具文本后取余弦，负值置零 |

两者与 `data/tool_library_bench_v3.json` 的工具、查询顺序逐行/逐列对应（工具 200 行按文件顺序，查询 300 列按文件顺序）。

TF-IDF 矩阵可由工具与查询文本确定性重算；BGE-M3 矩阵依赖模型权重，若无 GPU/模型文件可直接加载本目录的 `.npy`。
重算脚本见 `scripts/core/bge_encoder.py` 与 `scripts/run_forward.py` 中的 `setup()` 分支。
