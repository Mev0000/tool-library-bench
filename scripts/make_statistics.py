# -*- coding: utf-8 -*-
"""由数据本身计算统计摘要，生成 data/stats_summary.json 与 docs/statistics.md。

用法：python scripts/make_statistics.py
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import os
import statistics as st
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(WORK, "data", "tool_library_bench_v3.json")
OUT_JSON = os.path.join(WORK, "data", "stats_summary.json")
OUT_MD = os.path.join(WORK, "docs", "statistics.md")


def pct(x, n):
    return f"{x} ({100.0 * x / n:.1f}%)"


def main() -> int:
    d = json.load(open(DATA, encoding="utf-8"))
    tools, queries, ext = d["tools"], d["queries"], d["extension_tools"]
    logs = [lg for t in tools for lg in t.get("logs", [])]

    by_domain = collections.Counter(t["domain"] for t in tools)
    by_family = len({t["family_id"] for t in tools})
    by_variant = collections.Counter(t["variant_type"] for t in tools)
    by_group = collections.Counter(q["group"] for q in queries)
    by_qsplit = collections.Counter(q["split"] for q in queries)
    fam_split = {}
    for t in tools:
        fam_split.setdefault(t["family_id"], t["split"])
    n_train_f, n_test_f = sum(v == "train" for v in fam_split.values()), sum(v == "test" for v in fam_split.values())

    trap = [t for t in tools if t["variant_type"] == "trap"]
    under = [t for t in tools if t["variant_type"] == "under_specified"]
    hot = [t for t in tools if t.get("logs")]

    def q(v, p):
        v = sorted(v)
        k = (len(v) - 1) * p
        lo, hi = int(k), min(int(k) + 1, len(v) - 1)
        return v[lo] + (v[hi] - v[lo]) * (k - lo)

    lat = [lg["latency_ms"] for lg in logs]
    stats = {
        "n_tools": len(tools),
        "n_labeled_tools": len(tools) - len(trap),
        "n_trap_tools": len(trap),
        "n_under_specified_tools": len(under),
        "n_tools_with_history": len(hot),
        "n_tools_cold_start": len(tools) - len(hot),
        "n_domains": len(by_domain),
        "n_families": by_family,
        "n_families_train": n_train_f,
        "n_families_test": n_test_f,
        "n_unseen_families": len({t["family_id"] for t in tools if t["is_unseen"]}),
        "n_queries": len(queries),
        "n_queries_main": len(queries) - by_group["paraphrase"],
        "n_queries_test": by_qsplit["test"],
        "n_queries_test_main": sum(1 for q in queries if q["split"] == "test" and q["group"] != "paraphrase"),
        "n_extension_tools": len(ext),
        "n_logs": len(logs),
        "logs_per_hot_tool": sorted({len(t["logs"]) for t in hot}),
        "log_success_rate": round(st.mean(lg["success"] for lg in logs), 4),
        "log_accuracy_mean": round(st.mean(lg["accuracy"] for lg in logs), 4),
        "log_latency_ms_mean": round(st.mean(lat), 1),
        "log_latency_ms_p50": round(q(lat, 0.5), 1),
        "log_latency_ms_p95": round(q(lat, 0.95), 1),
        "log_block_ratio_concurrency_ge_8": round(st.mean(lg["concurrency"] >= 8 for lg in logs), 4),
        "variant_counts": dict(by_variant),
        "domain_counts": dict(by_domain),
        "query_group_counts": dict(by_group),
        "query_split_counts": dict(by_qsplit),
        "expected_tools_per_query": sorted({len(x["expected_tools"]) for x in queries}),
        "tool_description_chars_mean": round(st.mean(len(t["description"]) for t in tools), 1),
        "query_text_chars_mean": round(st.mean(len(x["text"]) for x in queries), 1),
        "trap_early_sr": sorted({t["early_sr"] for t in trap}),
        "trap_recent_sr": sorted({t["recent_sr"] for t in trap}),
        "trap_true_quality": sorted({t["true_quality"] for t in trap}),
        "time_start": dt.datetime.fromtimestamp(min(x["tq"] for x in queries), dt.timezone.utc).strftime("%Y-%m-%d"),
        "time_end": dt.datetime.fromtimestamp(max(x["tq"] for x in queries), dt.timezone.utc).strftime("%Y-%m-%d"),
    }
    json.dump(stats, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    rows_dom = "\n".join(f"| {k} | {v} |" for k, v in sorted(by_domain.items(), key=lambda kv: -kv[1]))
    rows_var = "\n".join(f"| `{k}` | {v} |" for k, v in by_variant.most_common())
    rows_grp = "\n".join(f"| `{k}` | {v} |" for k, v in by_group.items())

    md = f"""# 数据统计摘要

> 本文件由 `scripts/make_statistics.py` 从 `data/tool_library_bench_v3.json` 直接计算生成，
> 数字与数据文件一致；重新生成请执行该脚本。

## 1 规模

| 项目 | 数值 |
|---|---:|
| 工具总数 | {stats['n_tools']} |
| 其中有标注工具（正例候选） | {stats['n_labeled_tools']} |
| 陷阱工具（干扰项，不进入任何标签） | {stats['n_trap_tools']} |
| 描述不完整工具（正例候选，描述去族名） | {stats['n_under_specified_tools']} |
| 有历史记录的工具 | {stats['n_tools_with_history']} |
| 冷启动工具（无历史记录） | {stats['n_tools_cold_start']} |
| 业务域 | {stats['n_domains']} |
| 功能族 | {stats['n_families']}（train {stats['n_families_train']} / test {stats['n_families_test']}） |
| 未见族（unseen，仅用于冷启动） | {stats['n_unseen_families']} |
| 查询总数 | {stats['n_queries']} |
| 主召回查询（去除去模板化改写组） | {stats['n_queries_main']} |
| test 划分查询 | {stats['n_queries_test']}（其中主召回 {stats['n_queries_test_main']}） |
| 扩展干扰工具（候选规模实验用） | {stats['n_extension_tools']} |
| 日志条数 | {stats['n_logs']}（{stats['n_tools_with_history']} 个工具各 {stats['logs_per_hot_tool'][0]} 条） |

时间范围：{stats['time_start']} 至 {stats['time_end']}（查询时刻 `tq` 与日志时间戳同区间，UTC）。

## 2 工具分布

### 2.1 按变体类型

| variant_type | 数量 |
|---|---:|
{rows_var}

`atomic` 标准实现；`overlap` 同义改写 + 不同接口的功能重叠实现；`param` 参数化实现（输入/输出结构不同）；
`under_specified` 由 `overlap` 改造，描述去掉族名字面串；`trap` 陷阱工具（静态描述贴近标准实现、历史近期退化）。

### 2.2 按业务域

| 业务域 | 工具数 |
|---|---:|
{rows_dom}

## 3 查询分布

| group | 数量 | 说明 |
|---|---:|---|
| `normal` | {by_group['normal']} | 基础查询 |
| `normal_variant` | {by_group['normal_variant']} | 改写变体 |
| `hard_overlap` | {by_group['hard_overlap']} | 同族多实现的功能重叠歧义 |
| `paraphrase` | {by_group['paraphrase']} | 去模板化改写，缺少可判别线索；不计入主指标 |
| `paraphrase_hint` | {by_group['paraphrase_hint']} | 改写但保留可判别线索（非族名字面串） |

每条查询的 `expected_tools` 固定为同族 {stats['expected_tools_per_query'][0]} 个工具；
`exact_compatible_tools` 仅含 `*-atomic`。

## 4 日志统计（{stats['n_logs']} 条）

| 指标 | 数值 |
|---|---:|
| 成功率均值 | {stats['log_success_rate']} |
| 准确率均值 | {stats['log_accuracy_mean']} |
| 时延均值 / p50 / p95（ms） | {stats['log_latency_ms_mean']} / {stats['log_latency_ms_p50']} / {stats['log_latency_ms_p95']} |
| 阻塞占比（并发数 ≥ 8） | {stats['log_block_ratio_concurrency_ge_8']} |

陷阱工具日志按「前期正常、近期退化」生成：`early_sr={stats['trap_early_sr'][0]}`、
`recent_sr={stats['trap_recent_sr'][0]}`、`true_quality={stats['trap_true_quality'][0]}`，
时延增长系数 `lat_growth=2.5`。

## 5 文本长度

| 指标 | 均值（字符） |
|---|---:|
| 工具描述 | {stats['tool_description_chars_mean']} |
| 查询文本 | {stats['query_text_chars_mean']} |

## 6 复现说明

所有数字均由 `scripts/make_statistics.py` 计算，不手工填写；`data/stats_summary.json`
给出同一批统计的机器可读版本。
"""
    open(OUT_MD, "w", encoding="utf-8").write(md)
    print("[done]", OUT_JSON)
    print("[done]", OUT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
