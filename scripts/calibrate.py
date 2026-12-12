"""v3 参数标定：train 集 grid search（c0/ω_max/λ）→ 冻结 → test 集报告。"""
from __future__ import annotations
import json, math, os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, WORK); sys.path.insert(0, os.path.join(HERE, "core"))

from build_v3_dataset import make_logs_v3, make_trap_logs  # noqa: E402
from final_scoring import FinalParams, s_total  # noqa: E402

OUT = os.path.join(WORK, "results", "calibration_train_grid.json")
LIB = os.path.join(WORK, "data", "tool_library_bench_v3.json")
ALPHA, BETA, GAMMA = 0.6, 0.2, 0.2
LAMBDA_T = 0.01
BLOCK_TH = 8
TAU_DEFAULT = 5000.0
R = 1.0
MAIN_GROUPS = {"normal", "normal_variant", "hard_overlap", "paraphrase_hint"}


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


def forward_hits(tools, queries, S, MU, seed, P, qi_sel, label="expected_tools"):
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
    order = sorted(qi_sel, key=lambda i: queries[i]["tq"])
    hits = []
    for qi in order:
        q = queries[qi]
        tq = q["tq"]
        vis = {t["id"]: [l for l in logs[t["id"]] if l["timestamp"] < tq] for t in tools}
        T = max(1, sum(len(v) for v in vis.values()))
        stot = np.zeros(len(tools)); sdyn = np.zeros(len(tools))
        for ti, t in enumerate(tools):
            tid = t["id"]
            sdyn[ti] = s_dyn_from_logs(vis[tid], p99[tid], tq)
            dec = sum(math.exp(-max(0.0, (tq - l["timestamp"]) / 3600.0) / 168.0)
                      for l in vis[tid])
            ne = float(MU[ti, qi] * dec)
            r = s_total(float(S[ti, qi]), float(sdyn[ti]), ne, T, R, P)
            stot[ti] = r["s_total"]
        oi = np.argsort(-stot, kind="stable")
        top1 = tools[oi[0]]["id"]
        exp = set(q[label])
        hits.append(1.0 if top1 in exp else 0.0)
    return hits


def main():
    d = json.load(open(LIB, encoding="utf-8"))
    tools, queries = d["tools"], d["queries"]
    S = np.load(os.path.join(WORK, "data", "derived", "tfidf_static_scores_200x300.npy"))
    MU = np.load(os.path.join(WORK, "data", "derived", "bge_m3_query_tool_relevance_200x300.npy"))

    train_q = [qi for qi, q in enumerate(queries)
               if q["split"] == "train" and q["group"] in MAIN_GROUPS]
    test_q = [qi for qi, q in enumerate(queries)
              if q["split"] == "test" and q["group"] in MAIN_GROUPS]
    print(f"[split] train 主指标 {len(train_q)} 条 / test {len(test_q)} 条")

    # grid search（单种子 seed=42 粗扫）
    print("[calibrate] grid search c0 × ω_max × λ（train 集，seed=42）")
    grid_c0 = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02]
    grid_wmax = [0.5, 0.6, 0.7, 0.8]
    grid_lam = [0.02, 0.05, 0.1]
    best = None
    rows = []
    for c0 in grid_c0:
        for wmax in grid_wmax:
            for lam in grid_lam:
                P = FinalParams(w_max=wmax, lam=lam, tau_hours=168.0, n_threshold=0.01,
                                r_threshold=0.15, c_normal=c0, c_min=0.0, eps=1.0, clip=True)
                h = forward_hits(tools, queries, S, MU, 42, P, train_q)
                r1 = float(np.mean(h))
                rows.append((r1, c0, wmax, lam))
                if best is None or r1 > best[0]:
                    best = (r1, c0, wmax, lam)
    rows.sort(reverse=True)
    print("  Top-10 参数组合（train R@1）：")
    for r1, c0, wmax, lam in rows[:10]:
        print(f"    c0={c0:<5} ω_max={wmax} λ={lam}  → train R@1={r1:.4f}")

    best_r1, best_c0, best_wmax, best_lam = best
    print(f"\n[best] c0={best_c0}, ω_max={best_wmax}, λ={best_lam} → train R@1={best_r1:.4f}")

    # 冻结标定参数，30 种子在 test 集报告
    P_best = FinalParams(w_max=best_wmax, lam=best_lam, tau_hours=168.0, n_threshold=0.01,
                         r_threshold=0.15, c_normal=best_c0, c_min=0.0, eps=1.0, clip=True)
    P_old = FinalParams(w_max=0.70, lam=0.05, tau_hours=168.0, n_threshold=0.01,
                        r_threshold=0.15, c_normal=0.02, c_min=0.0, eps=1.0, clip=True)
    SEEDS = list(range(42, 72))
    print(f"\n[test] 30 种子在 test 集（{len(test_q)} 条）报告：标定参数 vs 旧参数")
    for name, P in (("标定", P_best), ("旧(43/107)", P_old)):
        stat = []; fus = []; fix = []
        for s in SEEDS:
            for arm, fP in (("static", None), ("fusion", P)):
                # static 用 S 直接
                pass
        # 简化：算 fusion 与 static 的 hit
        fh = []; sh = []
        for s in SEEDS:
            fh += forward_hits(tools, queries, S, MU, s, P, test_q)
            sh += [1.0 if tools[int(np.argmax(S[:, qi]))]["id"] in set(queries[qi]["expected_tools"])
                   else 0.0 for qi in test_q]
        print(f"  {name}: 融合 R@1={np.mean(fh):.4f}  静态 R@1={np.mean(sh):.4f}  "
              f"差={np.mean(fh)-np.mean(sh):+.4f}")

    out = {"best": {"c0": best_c0, "w_max": best_wmax, "lam": best_lam,
                    "train_R@1": round(best_r1, 4)},
           "grid_top10": [{"c0": c0, "w_max": wmax, "lam": lam, "train_R@1": round(r1, 4)}
                          for r1, c0, wmax, lam in rows[:10]]}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("[done] ->", OUT)


if __name__ == "__main__":
    main()
