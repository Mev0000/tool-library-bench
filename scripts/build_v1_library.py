# -*- coding: utf-8 -*-
# 阶段 1：生成 180 工具 / 300 查询的基础工具库（纯 stdlib，无外部输入）
r"""
自建确定性工具库（ToolLibrary-Bench）
=====================================
用户 2026-12-02 23:48 指令：没有任何外部工具库，只能自己造一个。

本脚本确定性构建一个语义多样、结构完整、可独立评估的工具库，
替换此前「只给既有描述追加编号/后缀」的合成干扰项，也不冒充真实公开工具池。

设计：
  · 12 个业务域 × 5 个功能族 = 60 个功能族
  · 每族 3 个工具变体：atomic（标准）/ overlap（同义改写+不同接口）/ param（不同参数结构）
    ⇒ 180 个带标注工具；功能重叠是真实的设计，不是文本加后缀
  · 每工具含 name / description / tags / input_schema / output_schema / constraints /
    resource（内存、时延、GPU/DB/API 需求）/ version / is_unseen
  · 每族 3 条查询：normal（基础）/ normal_variant（改写）/ hard_overlap（功能重叠歧义）
    ⇒ 180 条带 expected_tools 标注的查询；另标记 6 个族为 unseen（无历史日志）
  · 扩展干扰工具（cross_domain 组合 / param 变体）用于把池扩到 500 / 2 000，
    这些工具无查询标签，仅作候选干扰

全部由固定词表与索引轮换生成，无随机数、无外部数据、无真实厂商信息。
输出：outputs/tool_library.json + 工具库清单说明（写入 JSON meta）
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(WORK, "data", "stage1_library.json")
SEED_TAG = "20261202"

DOMAINS = {
    "电力负荷": ["台区负荷预测", "配变重过载识别", "线损异常定位", "分布式光伏出力估计", "需求响应潜力评估"],
    "电费营销": ["电费回收风险研判", "欠费催缴策略生成", "异常用电识别", "分时电价测算", "账单稽核对账"],
    "设备资产": ["变压器健康评估", "设备故障预警", "检修计划编排", "备件库存预测", "资产台账对齐"],
    "气象环境": ["短期气象预报", "灾害天气预警", "负荷气象修正", "风光资源评估", "温湿度异常检测"],
    "地理网格": ["台区拓扑校验", "供电路径规划", "供电网格聚类", "空间插值估计", "坐标纠偏对齐"],
    "客户服务": ["工单意图分类", "投诉风险研判", "服务话术生成", "服务时效预测", "满意度归因分析"],
    "文本文档": ["合同要素抽取", "规程条款检索", "报告摘要生成", "业务术语归一", "票据字段识别"],
    "图像视频": ["巡检图像缺陷识别", "仪表读数识别", "视频行为检测", "红外温升分析", "图像重复检测"],
    "时序信号": ["异常波形检测", "趋势季节分解", "周期性识别", "缺失序列填补", "突变点定位"],
    "调度优化": ["机组组合优化", "储能充放电调度", "潮流断面计算", "备用容量分配", "多目标约束寻优"],
    "安全合规": ["访问权限校验", "敏感字段脱敏", "操作留痕审计", "越权行为检测", "合规规则匹配"],
    "知识检索": ["语义向量召回", "知识图谱路径查询", "相似案例检索", "常见问答匹配", "证据链拼接"],
}

ACTIONS = ["分析", "预测", "识别", "评估", "生成", "校验", "抽取", "编排", "测算", "检索"]
METHODS = ["时序模型与统计回归", "梯度提升树与规则引擎", "图计算与约束求解",
           "向量检索与重排序", "卷积特征与阈值判别", "多目标启发式搜索",
           "贝叶斯更新与滑动窗口", "知识规则与模板匹配"]
SCENES = ["日常调度", "迎峰度夏", "故障抢修", "月度结算", "规划评审", "审计核查", "现场巡检"]
EXCLUDES = ["不负责跨部门审批", "不生成对外正式公文", "不直接下发控制指令",
            "不处理未授权个人信息", "不替代人工复核", "不覆盖实时闭环控制"]
INTERFACES = ["同步 REST 单次调用", "批量离线作业", "流式增量订阅"]
IN_PARAMS = [
    ["region_code", "time_window", "granularity"],
    ["entity_id", "start_ts", "end_ts", "threshold", "confidence"],
    ["device_id", "sample_rate", "feature_set", "seasonal_flag"],
    ["query_text", "top_k", "filter_expr", "timeout_ms"],
]
OUT_PARAMS = [
    ["value", "confidence", "unit"],
    ["label", "score", "evidence_ids", "explanation"],
    ["series", "timestamps", "anomaly_flags"],
    ["ranked_items", "scores", "trace_id"],
]
TAGS_POOL = ["电力", "时序", "空间", "文本", "图像", "优化", "检索", "合规", "设备", "营销",
             "气象", "实时", "批量", "流式", "诊断", "预测", "稽核", "调度"]


def h(s):
    """确定性哈希 → 0..1 浮点，用于资源画像与伪历史，不用随机数。"""
    return int(hashlib.sha256((SEED_TAG + s).encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def make_tool(domain, fam, variant, idx):
    fid = f"F{idx:03d}"
    vid = f"{fid}-{variant}"
    name = f"{domain}{fam}"
    act = ACTIONS[idx % len(ACTIONS)]
    method = METHODS[idx % len(METHODS)]
    scene = SCENES[idx % len(SCENES)]
    excl = EXCLUDES[idx % len(EXCLUDES)]
    if variant == "atomic":
        desc = (f"面向{scene}场景，{act}{fam}；输入{domain}侧结构化台账与采样序列，"
                f"采用{method}，输出带置信度的判断结果。{excl}。接口为{INTERFACES[0]}。")
        in_schema, out_schema, iface = IN_PARAMS[0], OUT_PARAMS[0], INTERFACES[0]
    elif variant == "overlap":
        desc = (f"针对{scene}下的{fam}需求，基于{domain}历史台账与实时量测做同义任务"
                f"{act}研判；{method}给出等价结论，供异构系统替换调用。{excl}。"
                f"接口为{INTERFACES[1]}，与标准版功能重叠但调用方式不同。")
        in_schema, out_schema, iface = IN_PARAMS[1], OUT_PARAMS[1], INTERFACES[1]
    else:
        desc = (f"{fam}的另一种参数化实现：以{domain}明细记录为输入，"
                f"通过{method}产出可供下游编排的结构化结果；字段命名、约束与默认阈值"
                f"与标准版不同。{excl}。接口为{INTERFACES[2]}。")
        in_schema, out_schema, iface = IN_PARAMS[2], OUT_PARAMS[2], INTERFACES[2]
    r = h(vid)
    return {
        "id": vid, "name": name, "domain": domain, "family_id": fid,
        "family_name": fam, "variant_type": variant, "description": desc,
        "tags": [TAGS_POOL[(idx + k) % len(TAGS_POOL)] for k in range(3)] + [domain],
        "input_schema": {"required": in_schema, "format": "json", "interface": iface},
        "output_schema": {"fields": out_schema, "format": "json"},
        "constraints": {"exclusion": excl, "max_concurrency": 2 + int(r * 6),
                        "auth_scope": "internal"},
        "resource": {
            "avg_memory_mb": int(320 + r * 900),
            "avg_latency_ms": int(600 + h(vid + "lat") * 4200),
            "requires_gpu": bool(variant == "overlap" and idx % 3 == 0),
            "requires_db": bool(idx % 2 == 0),
            "requires_api": bool(idx % 3 == 0),
        },
        "version": "1.0", "is_unseen": False,
        "pseudo_history": {
            "n_logs": 0 if variant == "param" else int(8 + h(vid + "n") * 42),
            "accuracy": round(0.45 + h(vid + "acc") * 0.5, 4),
            "block_rate": round(h(vid + "blk") * 0.4, 4),
        },
    }


SYN = {"预测": "预估", "识别": "判别", "定位": "排查", "估计": "推算", "评估": "评价",
       "研判": "分析", "生成": "产出", "校验": "核对", "编排": "排程", "测算": "核算",
       "检索": "查找", "抽取": "提取", "检测": "检出", "分解": "拆解", "填补": "补齐",
       "分类": "归类", "匹配": "比对", "召回": "捞取", "计算": "结算", "优化": "调优",
       "分配": "分派", "规划": "安排", "聚类": "归簇", "纠偏": "校正", "稽核": "复核",
       "对齐": "对账", "归因": "溯源", "归一": "统一", "预警": "告警", "预报": "预估",
       "修正": "校正", "分析": "解析", "查询": "检索", "拼接": "串接"}


def make_queries(fid, domain, fam, tools, idx):
    base = f"请对{domain}的{fam}给出结果，需要覆盖{SCENES[idx % len(SCENES)]}时段"
    # 去模板化改写：不出现功能族名字面串，用输入/输出字段与场景描述任务，
    # 避免查询与工具描述共享模板词造成「模板对齐」的虚高召回。
    in_fields = IN_PARAMS[idx % 4]
    out_fields = OUT_PARAMS[idx % 4]
    para = (f"当前处于{SCENES[(idx + 2) % len(SCENES)]}，手头有{domain}侧记录的"
            f"{in_fields[0]}与{in_fields[-1]}，希望得到{out_fields[0]}以及"
            f"{out_fields[-1]}，用于{METHODS[(idx + 1) % len(METHODS)]}的后续核对。"
            f"请指出能承担这项工作的接口。")
    assert fam not in para
    hint, replaced = fam, False
    for a, b in SYN.items():
        if a in hint:
            hint = hint.replace(a, b, 1)
            replaced = True
            break
    if not replaced:
        # 族名未含词表动词时，用去尾改写保证族名字面串不出现在查询中
        hint = fam[:-1] + "相关工作"
    hint_text = (f"在{SCENES[(idx + 3) % len(SCENES)]}条件下，需要对{domain}的{hint}"
                 f"做一次处理，请从候选接口中选出合适的一个。")
    assert fam not in hint_text
    return [
        {"id": f"Q{fid}-N", "text": base + "。", "group": "normal",
         "expected_tools": [t["id"] for t in tools], "family_id": fid, "domain": domain},
        {"id": f"Q{fid}-V", "text": f"麻烦{base}，尽量给出可复核的依据。",
         "group": "normal_variant", "expected_tools": [t["id"] for t in tools],
         "family_id": fid, "domain": domain},
        {"id": f"Q{fid}-O", "text": f"{domain}{fam}有多个可替换实现，请判断当前场景最合适的一个。",
         "group": "hard_overlap", "expected_tools": [t["id"] for t in tools],
         "family_id": fid, "domain": domain},
        {"id": f"Q{fid}-P", "text": para, "group": "paraphrase",
         "expected_tools": [t["id"] for t in tools], "family_id": fid, "domain": domain},
        {"id": f"Q{fid}-H", "text": hint_text, "group": "paraphrase_hint",
         "expected_tools": [t["id"] for t in tools], "family_id": fid, "domain": domain},
    ]


def build():
    tools, queries = [], []
    fam_idx = 0
    for domain, fams in DOMAINS.items():
        for fam in fams:
            trio = [make_tool(domain, fam, v, fam_idx) for v in ("atomic", "overlap", "param")]
            tools.extend(trio)
            queries.extend(make_queries(f"F{fam_idx:03d}", domain, fam, trio, fam_idx))
            fam_idx += 1
    # 未见工具：最后 6 个功能族标记为无历史日志
    unseen_fams = {f"F{k:03d}" for k in range(fam_idx - 6, fam_idx)}
    for t in tools:
        if t["family_id"] in unseen_fams:
            t["is_unseen"] = True
            t["pseudo_history"]["n_logs"] = 0
    for q in queries:
        q["is_unseen"] = q["family_id"] in unseen_fams

    # 扩展干扰工具：跨域组合 / 参数变体，无查询标签
    ext = []
    for j in range(2000):
        a = tools[j % len(tools)]
        b = tools[(j * 7 + 13) % len(tools)]
        if j % 2 == 0:
            desc = a["description"][:80] + "；" + b["description"][:60] + " 跨域组合候选"
            kind = "cross_domain"
        else:
            desc = a["description"] + " 追加字段 " + IN_PARAMS[j % 4][j % len(IN_PARAMS[j % 4])]
            kind = "param_extension"
        ext.append({"id": f"X{j:05d}", "name": f"扩展候选{j:05d}",
                    "domain": "混合", "family_id": None, "variant_type": kind,
                    "description": desc, "tags": ["扩展", "干扰"],
                    "input_schema": {"required": IN_PARAMS[j % 4], "format": "json"},
                    "output_schema": {"fields": OUT_PARAMS[j % 4], "format": "json"},
                    "constraints": {"auth_scope": "internal"},
                    "resource": {"avg_memory_mb": 400 + (j % 20) * 40,
                                 "avg_latency_ms": 800 + (j % 15) * 200},
                    "version": "1.0", "is_unseen": False,
                    "pseudo_history": {"n_logs": 0, "accuracy": 0.5, "block_rate": 0.0}})

    meta = {
        "name": "ToolLibrary-Bench", "seed_tag": SEED_TAG,
        "construction": "固定词表 + 索引轮换的确定性构建；无随机数、无外部数据、无真实厂商信息",
        "n_domains": len(DOMAINS), "n_families": fam_idx,
        "n_labeled_tools": len(tools), "n_queries": len(queries),
        "n_extension_tools": len(ext),
        "n_unseen_families": len(unseen_fams),
        "variant_types": {"atomic": "标准实现", "overlap": "同义改写 + 不同接口的功能重叠实现",
                          "param": "不同输入/输出结构的参数化实现"},
        "query_groups": {"normal": "基础查询", "normal_variant": "改写变体",
                         "hard_overlap": "同族多实现的功能重叠歧义",
                         "paraphrase": "去模板化改写（不含功能族名字面串、无判别性线索），测任务欠定下的检索下限",
                         "paraphrase_hint": "同义改写但保留判别性线索（不含族名字面串），测中间难度"},
        "label_rule": "每条查询的 expected_tools 为其功能族的 3 个工具；扩展工具不进入任何标签",
        "boundary": "自建确定性工具库，不是真实/公开工具池，也不含真实生产执行轨迹",
    }
    data = {"meta": meta, "tools": tools, "queries": queries, "extension_tools": ext}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print("[done] ->", OUT, os.path.getsize(OUT), "bytes")
    return data


if __name__ == "__main__":
    build()
