"""v3 严格时间前向评估（含陷阱/描述不完整样本）。评分口径与主稿一致。"""
from __future__ import annotations
import json, math, os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, WORK); sys.path.insert(0, os.path.join(HERE, "core"))

from build_v3_dataset import make_logs_v3, make_trap_logs, h  # noqa: E402
from final_scoring import FinalParams, s_total  # noqa: E402

OUT = os.path.join(WORK, "results", "forward_by_group.json")
LIB = os.path.join(WORK, "data", "tool_library_bench_v3.json")

P = FinalParams(w_max=0.70, lam=0.05, tau_hours=168.0, sim_gate=0.0,
                n_threshold=0.01, r_threshold=0.15, c_normal=0.02, c_min=0.0,
                eps=1.0, clip=True)
ALPHA, BETA, GAMMA = 0.6, 0.2, 0.2
LAMBDA_T = 0.01
BLOCK_TH = 8
TAU_DEFAULT = 5000.0
R = 1.0
SEEDS = list(range(42, 72))


def tool_text(t):
    return " ".join([t["name"], t["description"], " ".join(t["tags"]),
                     " ".join(t["input_schema"]["required"]),
                     " ".join(t["output_schema"]["fields"])])


def s_dyn_from_logs(logs, p99, now):
    if not logs:
        return 0.5
    aw = lw = ws = 0.0
    nb = 0
    for l in logs:
        w = math.exp(-LAMBDA_T * max(0.0, (now - l["timestamp"]) / 3600.0))
        aw += w * l["accuracy"]
        lw += w * max(0.0, 1.0 - l["latency_ms"] / max(p99, 1.0))
        ws += w
        if l["concurrency"] >= BLOCK_TH:
            nb += 1
    A = aw / ws if ws > 0 else 0.5
    L = lw / ws if ws > 0 else 0.5
    Pb = nb / len(logs)
    return max(0.0, min(1.0, ALPHA * A + BETA * L - GAMMA * Pb))


def forward_run(tools, queries, S, MU, seed):
    logs = {}
    p99 = {}
    for t in tools:
        tid = t["id"]
        p99[tid] = float(t.get("resource", {}).get("p99_latency_ms") or TAU_DEFAULT)
        if t.get("is_trap"):
            logs[tid] = make_trap_logs(tid, seed, t["early_sr"], t["recent_sr"],
                                       t["resource"]["avg_latency_ms"])
        else:
            logs[tid] = make_logs_v3(t, seed, t.get("early_sr"), t.get("recent_sr"))
    order = sorted(range(len(queries)), key=lambda i: queries[i]["tq"])
    out = {}
    for qi in order:
        q = queries[qi]
        tq = q["tq"]
        vis = {t["id"]: [l for l in logs[t["id"]] if l["timestamp"] < tq] for t in tools}
        T = max(1, sum(len(v) for v in vis.values()))
        stot = np.zeros(len(tools)); sdyn = np.zeros(len(tools))
        for ti, t in enumerate(tools):
            tid = t["id"]
            sdyn[ti] = s_dyn_from_logs(vis[tid], p99[tid], tq)
            dec = sum(math.exp(-max(0.0, (tq - l["timestamp"]) / 3600.0) / P.tau_hours)
                      for l in vis[tid])
            ne = float(MU[ti, qi] * dec)
            r = s_total(float(S[ti, qi]), float(sdyn[ti]), ne, T, R, P)
            stot[ti] = r["s_total"]
        stat = np.array([S[ti, qi] for ti in range(len(tools))])
        m3 = np.clip(0.5 * stat + 0.5 * sdyn, 0.0, 1.0)
        for arm, sc in (("m1_static", stat), ("m3_fixed", m3), ("full_fusion", stot)):
            oi = np.argsort(-sc, kind="stable")
            top1 = tools[oi[0]]["id"]
            top5 = [tools[oi[k]]["id"] for k in range(min(5, len(tools)))]
            exp = set(q["expected_tools"])
            out.setdefault(arm, {})[qi] = {
                "hit1": 1.0 if top1 in exp else 0.0,
                "hit5": 1.0 if any(x in exp for x in top5) else 0.0,
                "top1": top1, "group": q["group"], "split": q["split"],
            }
    return out


def main():
    d = json.load(open(LIB, encoding="utf-8"))
    tools, queries = d["tools"], d["queries"]
    print(f"[load] {len(tools)} 工具 / {len(queries)} 查询")

    S = np.load(os.path.join(WORK, "data", "derived", "tfidf_static_scores_200x300.npy"))
    MU_path = os.path.join(WORK, "data", "derived", "bge_m3_query_tool_relevance_200x300.npy")
    if os.path.exists(MU_path):
        MU = np.load(MU_path)
        print("[cache] MU 缓存加载")
    else:
        from bge_encoder import BGEEncoder
        enc = BGEEncoder()
        MU = enc.similarity_matrix([tool_text(t) for t in tools],
                                   [q["text"] for q in queries])
        np.save(MU_path, MU)
    print(f"[shape] S={S.shape} MU={MU.shape}")

    print("[forward] 30 种子 ...")
    res = {s: forward_run(tools, queries, S, MU, s) for s in SEEDS}
    print("  done")

    # 按 group 聚合
    from collections import defaultdict
    grp = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for s in SEEDS:
        for arm in ("m1_static", "m3_fixed", "full_fusion"):
            for qi, r in res[s][arm].items():
                grp[r["group"]][arm]["hit1"].append(r["hit1"])
    print("=== 各 group R@1（30种子 pooled）===")
    summary = {}
    for g in sorted(grp):
        row = {}
        for arm in ("m1_static", "m3_fixed", "full_fusion"):
            row[arm] = round(float(np.mean(grp[g][arm]["hit1"])), 4)
        summary[g] = row
        print(f"  {g:16s} 静态={row['m1_static']:.4f} 固定={row['m3_fixed']:.4f} 融合={row['full_fusion']:.4f}")

    out = {"meta": {"script": "exp/tool_library_v3_forward.py", "seeds": SEEDS},
           "by_group_recall1": summary}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("[done] ->", OUT)


if __name__ == "__main__":
    main()
