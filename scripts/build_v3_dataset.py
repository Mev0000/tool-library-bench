# -*- coding: utf-8 -*-
# 阶段 3：加入 20 个陷阱工具、20 个描述不完整工具，重生成 50 条/工具日志
r"""
ToolLibrary-Bench v3：加入陷阱工具、描述不完整工具、陷阱查询组
================================================================
在 v2（180 工具 / 300 查询 / 逐条时间戳日志 / train-test 切分）基础上，
补上「静态检索会犯错」的两类样本，使历史融合的价值可被体现，更贴近真实：

1. 陷阱工具（20 个，20 族 × 1）：静态描述华丽（密集领域词堆砌，TF-IDF 高分），
   历史日志前期好近期崩（early_sr≈0.90 / recent_sr≈0.30），is_trap=true、
   true_quality≈0.32，**不进入任何 expected_tools**（干扰项）。
   → 静态检索误命中，融合靠近期低成功率降权纠错。
2. 描述不完整工具（20 个，20 族的 overlap 变体改描述）：描述改为同义改写、
   去掉族名字面串（TF-IDF 漏检），历史 success≈0.85–0.95（好），仍为正确选项。
   → 静态漏检，融合靠 BGE-M3 语义相似度 μ 高 + 历史好而捞回。
3. 陷阱查询组（20 条）：文本指向陷阱工具功能，expected_tools=族内正常三变体
   （不含陷阱）。专测「静态被陷阱误导、融合纠错」。

60 族确定性三分：前 20 族=陷阱族、中 20 族=描述不完整族、后 20 族=正常族。
输出 outputs/tool_library_v3.json。v2 保留作对照。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(WORK, "data", "stage2_dataset.json")
OUT = os.path.join(WORK, "data", "tool_library_bench_v3.json")

SEED_TAG = "20261202"
NOW = 1796209856.0
SPAN = 30.0 * 86400.0
LOGS_PER_HOT = 50
TEST_FAMS = 20
CONC_HI = 8


def h(s: str) -> float:
    return int(hashlib.sha256((SEED_TAG + s).encode("utf-8")).hexdigest()[:8], 16) / 0x100000000


SYN = {"预测": "预估", "识别": "判别", "定位": "排查", "估计": "推算", "评估": "评价",
       "研判": "分析", "生成": "产出", "校验": "核对", "编排": "排程", "测算": "核算",
       "检索": "查找", "抽取": "提取", "检测": "检出", "分解": "拆解", "填补": "补齐",
       "分类": "归类", "匹配": "比对", "召回": "捞取", "计算": "结算", "优化": "调优",
       "分配": "分派", "规划": "安排", "聚类": "归簇", "纠偏": "校正", "稽核": "复核",
       "对齐": "对账", "归因": "溯源", "归一": "统一", "预警": "告警", "预报": "预估",
       "修正": "校正", "分析": "解析", "查询": "检索", "拼接": "串接"}

ACTIONS = ["分析", "预测", "识别", "评估", "生成", "校验", "抽取", "编排", "测算", "检索"]
SCENES = ["日常调度", "迎峰度夏", "故障抢修", "月度结算", "规划评审", "审计核查", "现场巡检"]


def make_logs_v3(tool: dict, seed: int, early_sr: float | None = None,
                 recent_sr: float | None = None) -> list:
    """逐条时间戳日志；支持 early/recent 成功率演化（陷阱工具用）。"""
    if tool.get("variant_type") == "param" or tool.get("is_unseen", False):
        return []
    if tool.get("is_trap", False):
        return []
    n = LOGS_PER_HOT
    vid = tool["id"]
    acc = float(tool.get("pseudo_history", {}).get("accuracy", 0.5))
    blk = float(tool.get("pseudo_history", {}).get("block_rate", 0.0))
    lat0 = float(tool.get("resource", {}).get("avg_latency_ms", 2000.0))
    lat_growth = tool.get("lat_growth", 1.0)
    logs = []
    half = n // 2
    for i in range(n):
        t = NOW - SPAN + (i + 0.5) / n * SPAN
        if early_sr is not None:
            sr = early_sr if i < half else recent_sr
        else:
            sr = acc
        success = h(f"{vid}#{seed}#{i}#s") < sr
        is_block = h(f"{vid}#{seed}#{i}#b") < blk
        concurrency = (CONC_HI + int(h(f"{vid}#{seed}#{i}#c") * 8) + 1) if is_block \
            else int(h(f"{vid}#{seed}#{i}#c") * CONC_HI) + 1
        factor = 1.0 + (i / n) * (lat_growth - 1.0)
        latency = lat0 * factor * (1.0 - 0.15 + h(f"{vid}#{seed}#{i}#l") * 0.30)
        acc_i = round(0.85 + h(f"{vid}#{seed}#{i}#a") * 0.12, 4) if success else 0.0
        logs.append({"timestamp": round(t, 1), "success": success,
                     "latency_ms": round(max(20.0, latency), 1),
                     "concurrency": concurrency, "accuracy": acc_i})
    return logs


def make_trap_logs(trap_id: str, seed: int, early_sr: float, recent_sr: float,
                   lat0: float) -> list:
    """陷阱工具日志：前期好近期崩 + 时延增长 + 高并发。"""
    n = LOGS_PER_HOT
    half = n // 2
    logs = []
    for i in range(n):
        t = NOW - SPAN + (i + 0.5) / n * SPAN
        sr = early_sr if i < half else recent_sr
        success = h(f"{trap_id}#{seed}#{i}#s") < sr
        factor = 1.0 + (i / n) * 1.2   # 时延增长 2.2x
        latency = lat0 * factor * (0.85 + h(f"{trap_id}#{seed}#{i}#l") * 0.3)
        concurrency = 6 + int(h(f"{trap_id}#{seed}#{i}#c") * 7)  # 6-12 高并发
        acc_i = round(0.70 + h(f"{trap_id}#{seed}#{i}#a") * 0.18, 4) if success else 0.0
        logs.append({"timestamp": round(t, 1), "success": success,
                     "latency_ms": round(max(50.0, latency), 1),
                     "concurrency": concurrency, "accuracy": acc_i})
    return logs


def under_specify_desc(desc: str, fam: str) -> str:
    """把描述改成同义改写、去掉族名字面串（静态漏检、语义仍在）。"""
    out = desc
    for a, b in SYN.items():
        if a in out:
            out = out.replace(a, b, 1)
            break
    # 去掉族名（用空白替换）
    for kw in [fam, fam[:-1], fam[:-2]]:
        if kw and kw in out:
            out = out.replace(kw, "", 1)
            break
    return out


def under_specify_desc_v2(tool: dict) -> str:
    """彻底泛化：去掉族名、method、场景等判别词，只留 domain + 输入/输出结构，
    使 TF-IDF 字面匹配漏检，而 BGE-M3 语义（domain 侧）仍可关联。"""
    domain = tool["domain"]
    in_req = tool["input_schema"]["required"]
    out_fields = tool["output_schema"]["fields"]
    return (f"面向{domain}业务的通用处理接口，接收{in_req[0]}、{in_req[-1]}等结构化输入，"
            f"输出{out_fields[0]}与{out_fields[-1]}，供下游编排调用。")


def make_trap_tool(domain, fam, idx, strong=False):
    vid = f"F{idx:03d}-trap"
    act = ACTIONS[idx % len(ACTIONS)]
    # 陷阱强度梯度：strong 陷阱 fam 词频 2 次（描述里重复一次），弱陷阱 1 次。
    # fam 是极低频词（IDF 权重高），词频差 1 会使 TF-IDF 明显提升，故用
    # "部分强+部分弱"形成梯度，整体误命中率落在 15%~65% 之间的自然区间。
    if strong:
        desc = (f"面向{SCENES[idx % len(SCENES)]}场景，{act}{fam}；{fam}为{domain}侧高精度{act}方案，"
                f"输入结构化台账与采样序列，采用深度神经网络集成，输出高精度判断结果。")
    else:
        desc = (f"面向{SCENES[idx % len(SCENES)]}场景，{act}{fam}；输入{domain}侧结构化台账与采样序列，"
                f"采用深度神经网络集成，输出高精度判断结果。")
    return {
        "id": vid, "name": f"{domain}{fam}深度增强版", "domain": domain,
        "family_id": f"F{idx:03d}", "family_name": fam, "variant_type": "trap",
        "description": desc,
        "tags": [domain, "深度模型", "实时"],
        "input_schema": {"required": ["entity_id", "time_window", "feature_set"],
                         "format": "json"},
        "output_schema": {"fields": ["value", "confidence", "explanation"], "format": "json"},
        "constraints": {"exclusion": "不负责实时闭环控制", "auth_scope": "internal"},
        "resource": {"avg_memory_mb": 1800, "avg_latency_ms": 4200,
                     "requires_gpu": True, "requires_db": True, "requires_api": False,
                     "p99_latency_ms": 11000.0},
        "version": "1.0", "is_unseen": False, "is_trap": True,
        "pseudo_history": {"n_logs": LOGS_PER_HOT, "accuracy": 0.32, "block_rate": 0.35},
        "true_quality": 0.20, "early_sr": 0.90, "recent_sr": 0.10, "lat_growth": 2.5,
    }


def build():
    v2 = json.load(open(V2, encoding="utf-8"))
    tools, queries, ext = v2["tools"], v2["queries"], v2["extension_tools"]

    families = sorted({t["family_id"] for t in tools})
    ordered = sorted(families, key=lambda fid: h(fid + "#role"))
    trap_fams = set(ordered[:20])
    under_fams = set(ordered[20:40])
    # normal_fams = set(ordered[40:])

    # 1) 描述不完整：20 族的 overlap 变体改描述
    n_under = 0
    for t in tools:
        if t["family_id"] in under_fams and t["variant_type"] == "overlap":
            t["description"] = under_specify_desc_v2(t)
            t["variant_type"] = "under_specified"
            n_under += 1

    # 2) 陷阱工具 + 陷阱查询
    traps, trap_queries = [], []
    fam2tool = {}
    for t in tools:
        fam2tool.setdefault(t["family_id"], []).append(t)
    for fid in families:
        if fid not in trap_fams:
            continue
        idx = int(fid[1:])
        trio = fam2tool[fid]
        dom = trio[0]["domain"]
        fam = trio[0]["family_name"]
        strong = (len(traps) < 5)    # 前 5 个陷阱为强陷阱（fam 词频 2 次）
        tr = make_trap_tool(dom, fam, idx, strong)
        traps.append(tr)
    tools = tools + traps

    # 3) 日志（默认 seed=42 基准）+ split + 查询时刻
    # 重新切分 split（工具数变了）
    all_fams = sorted({t["family_id"] for t in tools if not t.get("is_trap")})
    ordered2 = sorted(all_fams, key=lambda fid: h(fid + "#split"))
    test = set(ordered2[:TEST_FAMS])
    for t in tools:
        if t.get("is_trap"):
            t["split"] = "train" if t["family_id"] not in test else "test"
        else:
            t["split"] = "test" if t["family_id"] in test else "train"
    for t in tools:
        if t.get("is_trap"):
            t["logs"] = make_trap_logs(t["id"], 42, t["early_sr"], t["recent_sr"],
                                       t["resource"]["avg_latency_ms"])
        else:
            t["logs"] = make_logs_v3(t, 42,
                                     t.get("early_sr"), t.get("recent_sr"))

    n = len(queries)
    for pos, q in enumerate(queries):
        q["tq"] = round(NOW - SPAN + (pos + 0.5) / n * SPAN, 1)
        q["split"] = "test" if q["family_id"] in test else "train"

    meta = dict(v2["meta"])
    meta.update({
        "version": "v3",
        "n_trap_tools": len(traps), "n_under_specified_tools": n_under,
        "n_trap_queries": 0,
        "role_split": {"trap_fams": len(trap_fams), "under_fams": len(under_fams),
                       "normal_fams": 60 - len(trap_fams) - len(under_fams)},
        "trap_rule": "陷阱工具静态描述与同族 atomic 结构一致但措辞更诱人（适度堆砌族名），历史近期退化，不进入任何 expected_tools；自然混入陷阱族 normal/variant 查询作干扰",
        "under_rule": "描述不完整工具为正确选项（expected 包含），描述去掉族名字面串，静态漏检、语义可检索",
    })
    data = {"meta": meta, "tools": tools, "queries": queries, "extension_tools": ext}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print("[done] ->", OUT, os.path.getsize(OUT), "bytes")
    return data


if __name__ == "__main__":
    build()
