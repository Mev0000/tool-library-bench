# -*- coding: utf-8 -*-
# 阶段 2：补逐条时间戳日志与 40/20 功能族 train-test 切分
r"""
ToolLibrary-Bench v2：逐条时间戳日志 + 查询时刻 + train/test 独立切分
======================================================================
在 build_tool_library.py（180 工具 / 300 查询 / 2000 扩展）基础上补三样东西，
使其能跑「严格时间前向 + 30 种子 bootstrap + 独立 test 集」：

1. 逐条时间戳日志：每个热启动工具展开为 n_logs 条逐条日志，字段对齐
   skill_selector 的 LogEntry —— timestamp(秒) / success / latency_ms /
   concurrency / accuracy。冷启动工具（param 变体 + unseen 族）0 条。
   · 确定性：SHA-256(seed_tag + str(seed) + tool_id + 序号) 派生，无 random；
   · 统计自洽：逐条 success 率 ≈ pseudo_history.accuracy、阻塞率 ≈
     block_rate、时延 ≈ resource.avg_latency_ms，即「逐条日志是聚合伪历史
     的真实展开」，二者不矛盾；
   · 密度统一：热启动工具一律 50 条（消除 n_logs 8–50 不均匀带来的混淆变量）。
2. 查询时刻 tq：300 条查询按 id 序均匀分配到过去 30 天，用于严格前向过滤。
3. 独立 test 切分：60 个功能族确定性切 40 调参 / 20 test（1/3），test 族
   的查询、工具、日志在调参阶段不可见。

输出 outputs/tool_library_v2.json（含 meta/tools/queries/extension_tools）。
本文件不覆盖 v1，v1 保留作对照。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(WORK, "data", "stage1_library.json")
OUT = os.path.join(WORK, "data", "stage2_dataset.json")

SEED_TAG = "20261202"
NOW = 1796209856.0          # 固定 Unix 时间戳，与 43/107 口径一致（2026-12-02 附近）
DAYS_BACK = 30.0            # 日志/查询时间轴跨度
SPAN = DAYS_BACK * 86400.0
LOGS_PER_HOT = 50           # 热启动工具统一 50 条
TEST_FAMS = 20              # 60 族里 20 族作独立 test（1/3）
CONC_HI = 8                 # 并发阻塞阈值（对齐 43/107 的 θ_block=8）
LAT_JITTER = 0.30           # 时延抖动 ±15%（0.85~1.15）


def h(s: str) -> float:
    """确定性哈希 → [0,1)。"""
    return int(hashlib.sha256((SEED_TAG + s).encode("utf-8")).hexdigest()[:8], 16) / 0x100000000


def make_logs(tool: dict, seed: int, now: float = NOW) -> list:
    """为单个工具确定性生成逐条时间戳日志；冷启动（param / unseen）返回 []。"""
    ph = tool.get("pseudo_history", {})
    # 热启动工具统一 50 条；冷启动（param 变体 / unseen 族）0 条
    if tool.get("variant_type") == "param" or tool.get("is_unseen", False):
        return []
    n = LOGS_PER_HOT
    vid = tool["id"]
    acc = float(ph.get("accuracy", 0.5))
    blk = float(ph.get("block_rate", 0.0))
    lat0 = float(tool.get("resource", {}).get("avg_latency_ms", 2000.0))
    logs = []
    # 时间戳均匀分布在 [now - SPAN, now)，最后一条紧贴 now（保证近期样本权重高）
    for i in range(n):
        t = now - SPAN + (i + 0.5) / n * SPAN
        success = h(f"{vid}#{seed}#{i}#s") < acc
        is_block = h(f"{vid}#{seed}#{i}#b") < blk
        concurrency = CONC_HI + int(h(f"{vid}#{seed}#{i}#c") * 8) + 1 if is_block \
            else int(h(f"{vid}#{seed}#{i}#c") * CONC_HI) + 1
        latency = lat0 * (1.0 - LAT_JITTER / 2 + h(f"{vid}#{seed}#{i}#l") * LAT_JITTER)
        acc_i = round(0.85 + h(f"{vid}#{seed}#{i}#a") * 0.12, 4) if success else 0.0
        logs.append({
            "timestamp": round(t, 1),
            "success": success,
            "latency_ms": round(max(20.0, latency), 1),
            "concurrency": concurrency,
            "accuracy": acc_i,
        })
    return logs


def assign_query_times(queries: list, now: float = NOW) -> None:
    """300 条查询按 id 序均匀分配到过去 30 天，写回 tq 字段。"""
    n = len(queries)
    for pos, q in enumerate(queries):
        q["tq"] = round(now - SPAN + (pos + 0.5) / n * SPAN, 1)


def split_families(families: list, n_test: int = TEST_FAMS) -> dict:
    """按功能族确定性切分：返回 {fid: 'train'|'test'}。"""
    ordered = sorted(families, key=lambda fid: h(fid + "#split"))
    test = set(ordered[:n_test])
    return {fid: ("test" if fid in test else "train") for fid in families}


def build() -> dict:
    v1 = json.load(open(LIB, encoding="utf-8"))
    tools, queries, ext = v1["tools"], v1["queries"], v1["extension_tools"]

    families = sorted({t["family_id"] for t in tools})
    split = split_families(families, TEST_FAMS)

    # 工具：补 logs（默认 seed=42 基准）、split、p99_latency_ms（式(1) 的 T_max）
    for t in tools:
        t["split"] = split[t["family_id"]]
        t["logs"] = make_logs(t, seed=42)
        avg = float(t.get("resource", {}).get("avg_latency_ms", 2000.0))
        t["resource"]["p99_latency_ms"] = round(avg * (1.4 + h(t["id"] + "#p99") * 0.4), 1)

    # 查询：补 tq 与 split（query 的族 = family_id）
    assign_query_times(queries)
    for q in queries:
        q["split"] = split[q["family_id"]]

    meta = dict(v1["meta"])
    meta.update({
        "version": "v2",
        "logs": {
            "per_hot_tool": LOGS_PER_HOT,
            "fields": "timestamp/success/latency_ms/concurrency/accuracy",
            "deterministic": "SHA-256(seed_tag + str(seed) + tool_id + idx)；seed∈42..71 为 30 种子",
            "cold_start": "param 变体与 unseen 族为 0 条（设计特性）",
            "sampling_note": "pseudo_history 的 accuracy/block_rate/avg_latency_ms 为工具真实参数，逐条日志据此抽样；50 条样本下 success 率与参数存在二项抽样波动，属正常",
            "n_hot_tools": sum(1 for t in tools if t["logs"]),
            "n_total_logs_base_seed": sum(len(t["logs"]) for t in tools),
        },
        "split": {
            "unit": "功能族", "n_train_fams": len(families) - TEST_FAMS,
            "n_test_fams": TEST_FAMS, "rule": "确定性哈希排序取前 20 族为 test",
        },
        "query_time": "300 查询按 id 序均匀分配到过去 30 天",
    })

    data = {"meta": meta, "tools": tools, "queries": queries, "extension_tools": ext}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print("[done] ->", OUT, os.path.getsize(OUT), "bytes")
    return data


if __name__ == "__main__":
    build()
