"""v3 完整统计：按族角色分解 + 主指标配对差 bootstrap + 独立 test 集。"""
from __future__ import annotations
import json, math, os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, WORK); sys.path.insert(0, os.path.join(HERE, "core"))

from build_v3_dataset import make_logs_v3, make_trap_logs, h  # noqa: E402
from final_scoring import FinalParams, s_total  # noqa: E402

OUT = os.path.join(WORK, "results", "main_results_30seed.json")
LIB = os.path.join(WORK, "data", "tool_library_bench_v3.json")
P = FinalParams(w_max=0.80, lam=0.10, tau_hours=168.0, n_threshold=0.01,
                r_threshold=0.15, c_normal=0.01, c_min=0.0, eps=1.0, clip=True)
ALPHA, BETA, GAMMA = 0.6, 0.2, 0.2
LAMBDA_T = 0.01
BLOCK_TH = 8
TAU_DEFAULT = 5000.0
R = 1.0
SEEDS = list(range(42, 72))
MAIN_GROUPS = {"normal", "normal_variant", "hard_overlap", "paraphrase_hint"}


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
            exp = set(q["expected_tools"])
            out.setdefault(arm, {})[qi] = 1.0 if top1 in exp else 0.0
    return out


def bootstrap_paired(res, qi_list, a="full_fusion", b="m1_static", n_rep=4000, rng_seed=20261212):
    """先抽 seed 再抽 query 的分层 bootstrap，返回配对差均值与 95% CI。"""
    rng = np.random.default_rng(rng_seed)
    diffs = []
    for s in SEEDS:
        for qi in qi_list:
            diffs.append(res[s][a][qi] - res[s][b][qi])
    diffs = np.array(diffs)
    n_seed = len(SEEDS)
    per_seed = {s: [res[s][a][qi] - res[s][b][qi] for qi in qi_list] for s in SEEDS}
    means = []
    for _ in range(n_rep):
        seed_sample = rng.integers(0, n_seed, n_seed)
        acc = []
        for si in seed_sample:
            s = SEEDS[si]
            qs = per_seed[s]
            qidx = rng.integers(0, len(qs), len(qs))
            acc.extend(qs[i] for i in qidx)
        means.append(float(np.mean(acc)))
    means = np.array(means)
    return float(np.mean(diffs)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    d = json.load(open(LIB, encoding="utf-8"))
    tools, queries = d["tools"], d["queries"]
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
        print("[mu] BGE-M3 计算并缓存")

    # 30 种子前向（存 per-query hit）
    print("[forward] 30 种子 ...")
    res = {}
    for s in SEEDS:
        res[s] = forward_run(tools, queries, S, MU, s)
    print("  done")

    # 族角色
    trap_fams = {t["family_id"] for t in tools if t.get("is_trap")}
    under_fams = {t["family_id"] for t in tools if t.get("variant_type") == "under_specified"}

    def role_of(q):
        if q["family_id"] in trap_fams:
            return "trap"
        if q["family_id"] in under_fams:
            return "under"
        return "normal"

    # 主指标查询（去 paraphrase）
    main_q = [qi for qi, q in enumerate(queries) if q["group"] in MAIN_GROUPS]

    # 按 role 分解 R@1
    from collections import defaultdict
    role_agg = defaultdict(lambda: defaultdict(list))
    for s in SEEDS:
        for qi in main_q:
            q = queries[qi]
            for arm in ("m1_static", "m3_fixed", "full_fusion"):
                role_agg[role_of(q)][arm].append(res[s][arm][qi])

    print("=== 主指标（240 条）按族角色 R@1 ===")
    summary = {}
    for role in ("trap", "under", "normal"):
        row = {}
        for arm in ("m1_static", "m3_fixed", "full_fusion"):
            row[arm] = round(float(np.mean(role_agg[role][arm])), 4)
        summary[role] = row
        print(f"  {role:8s} 静态={row['m1_static']:.4f} 固定={row['m3_fixed']:.4f} 融合={row['full_fusion']:.4f}")

    # 主指标配对差 + bootstrap
    print("=== 主指标配对差（bootstrap 分层）===")
    contrasts = {}
    for a, b, lab in (("full_fusion", "m1_static", "融合−静态"),
                      ("full_fusion", "m3_fixed", "融合−固定")):
        m, lo, hi = bootstrap_paired(res, main_q, a, b)
        contrasts[lab] = {"mean": round(m, 4), "ci": [round(lo, 4), round(hi, 4)]}
        print(f"  {lab}: {m:+.4f} 95%CI [{lo:.4f}, {hi:.4f}]")

    # 独立 test 集（20 族）
    test_q = [qi for qi, q in enumerate(queries)
              if q["split"] == "test" and q["group"] in MAIN_GROUPS]
    test_agg = defaultdict(list)
    for s in SEEDS:
        for qi in test_q:
            for arm in ("m1_static", "m3_fixed", "full_fusion"):
                test_agg[arm].append(res[s][arm][qi])
    print("=== 独立 test 集（未见 20 族）R@1 ===")
    test_row = {arm: round(float(np.mean(test_agg[arm])), 4) for arm in test_agg}
    for arm in test_row:
        print(f"  {arm}: {test_row[arm]:.4f}")
    test_diff, tlo, thi = bootstrap_paired(res, test_q, "full_fusion", "m1_static")
    print(f"  test 集 融合−静态: {test_diff:+.4f} 95%CI [{tlo:.4f}, {thi:.4f}]")

    out = {"by_role": summary, "contrasts": contrasts,
           "test_set": {"recall1": test_row,
                        "fusion_minus_static": {"mean": round(test_diff, 4),
                                                "ci": [round(tlo, 4), round(thi, 4)]},
                        "n_test_queries": len(test_q)}}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("[done] ->", OUT)


if __name__ == "__main__":
    main()
