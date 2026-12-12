# 发布到 GitHub（操作清单）

本目录已是可直接提交的仓库内容，无需再改文件结构。以下命令在**本目录内**执行。

## 1 初始化并提交

```bash
git init -b main
git add .
git commit -F COMMIT_MESSAGE.txt
```

如需署名与提交邮箱：

```bash
git config user.name  "Yiwei Zhao"
git config user.email "you@example.com"
git commit -F COMMIT_MESSAGE.txt      # 已提交过则用 --amend 或新提交
```

## 2 创建远端并推送

```bash
# 先在 GitHub 上建空仓库（不要勾选自动生成 README/LICENSE），然后：
git remote add origin https://github.com/<your-org>/tool-library-bench.git
git push -u origin main
```

## 3 打版本标签

```bash
git tag -a v3.0.0 -m "ToolLibrary-Bench v3.0.0"
git push origin v3.0.0
```

若使用 GitHub Releases，可在 Release 页面附加 `data/tool_library_bench_v3.json`
与 `SHA256SUMS`，并把 `docs/reproduce.md` 的读数表粘进说明。

## 4 仓库设置建议

| 项 | 建议值 |
|---|---|
| Description | Deterministic synthetic benchmark for LLM-agent tool candidate ranking (200 tools, 300 queries, 6,400 logs) |
| Topics | `tool-retrieval`, `tool-ranking`, `llm-agents`, `benchmark`, `synthetic-data`, `execution-history` |
| License | 仓库根 `LICENSE`（CC BY 4.0）会被自动识别；代码另见 `LICENSE-CODE`（MIT） |
| Citation | 开启 “Cite this repository”，会读取 `CITATION.cff` |
| Releases | 打 `v3.0.0` 标签，附 `SHA256SUMS` |

## 5 提交前自检

```bash
python scripts/validate_dataset.py
python scripts/make_statistics.py
python - <<'PY'
import hashlib, pathlib
root = pathlib.Path(".")
bad = []
for line in pathlib.Path("SHA256SUMS").read_text(encoding="utf-8").splitlines():
    h, name = line.split("  ", 1)
    p = root / name
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != h:
        bad.append(name)
print("SHA256 OK" if not bad else f"mismatch: {bad}")
PY
```

## 6 需要替换的占位

| 文件 | 占位 | 替换为 |
|---|---|---|
| `README.md` / `README.zh-CN.md` | `<your-org>` | 实际 GitHub 组织/用户名 |
| `CITATION.cff` | `url`、`repository-code` 中的 `<your-org>`；`doi` 留空待 Zenodo 分配 | 同上；发布后填 DOI |
| `data/*.json` 的 `meta` | 无 | 不需改 |

若计划用 Zenodo 归档，先在 GitHub 建 Release，再在 Zenodo 打开该仓库开关，
Zenodo 会按 `CITATION.cff` 生成 DOI；把 DOI 回填 `CITATION.cff` 与两个 README 即可。
