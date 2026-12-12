"""v3 子实验：候选规模、标签粒度、编码器替换、消融。单种子(42)定性边界。"""
from __future__ import annotations
import json, math, os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, WORK); sys.path.insert(0, os.path.join(HERE, "core"))

from build_v3_dataset import make_logs_v3, make_trap_logs  # noqa: E402
from final_scoring import FinalParams, s_total  # noqa: E402

OUT = os.path.join(WORK, "results", "boundaries_seed42.json")
LIB = os.path.join(WORK, "data", "tool_library_bench_v3.json")
P = FinalParams(w_max=0.80, lam=0.10, tau_hours=168.0, n_threshold=0.01,
                r_threshold=0.15, c_normal=0.01, c_min=0.0, eps=1.0, clip=True)
ALPHA, BETA, GAMMA = 0.6, 0.2, 0.2
LAMBDA_T = 0.01
BLOCK_TH = 8
TAU_DEFAULT = 5000.0
R = 1.0
SEED = 42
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


def build_tfidf(tools, queries):
    import jieba
    from sklearn.feature_extraction.text import TfidfVectorizer
    tt = [" ".join(jieba.lcut(tool_text(t))) for t in tools]
    qt = [" ".join(jieba.lcut(q["text"])) for q in queries]
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2),
                          token_pattern=r"(?u)\b\w+\b")
    M = vec.fit_transform(tt); Q = vec.transform(qt)
    return np.clip(np.asarray((M @ Q.T).toarray()), 0, 1)


def run(queries, tools, S, MU, label="expected_tools", variant="full",
        p_override=None, sdyn_override=None):
    """单种子前向，返回主指标 R@1。"""
    p = p_override or P
    logs = {}
    p99 = {}
    for t in tools:
        tid = t["id"]
        p99[tid] = float(t.get("resource", {}).get("p99_latency_ms") or TAU_DEFAULT)
        if t.get("is_trap"):
            logs[tid] = make_trap_logs(tid, SEED, t["early_sr"], t["recent_sr"],
                                       t["resource"]["avg_latency_ms"])
        else:
            logs[tid] = make_logs_v3(t, SEED, t.get("early_sr"), t.get("recent_sr"))
    order = sorted(range(len(queries)), key=lambda i: queries[i]["tq"])
    hits = []
    for qi in order:
        q = queries[qi]
        if q["group"] not in MAIN_GROUPS:
            continue
        tq = q["tq"]
        vis = {t["id"]: [l for l in logs[t["id"]] if l["timestamp"] < tq] for t in tools}
        T = max(1, sum(len(v) for v in vis.values()))
        stot = np.zeros(len(tools)); sdyn = np.zeros(len(tools))
        for ti, t in enumerate(tools):
            tid = t["id"]
            sdyn[ti] = s_dyn_from_logs(vis[tid], p99[tid], tq)
            dec = sum(math.exp(-max(0.0, (tq - l["timestamp"]) / 3600.0) / p.tau_hours)
                      for l in vis[tid])
            ne = float(MU[ti, qi] * dec)
            if sdyn_override is not None:
                sdyn[ti] = sdyn_override
            if variant == "static":
                stot[ti] = S[ti, qi]
            else:
                r = s_total(float(S[ti, qi]), float(sdyn[ti]), ne, T, R, p)
                stot[ti] = r["s_total"]
        oi = np.argsort(-stot, kind="stable")
        top1 = tools[oi[0]]["id"]
        exp = set(q[label])
        hits.append(1.0 if top1 in exp else 0.0)
    return float(np.mean(hits)) if hits else 0.0


def main():
    d = json.load(open(LIB, encoding="utf-8"))
    tools, queries = d["tools"], d["queries"]
    S = np.load(os.path.join(WORK, "data", "derived", "tfidf_static_scores_200x300.npy"))
    MU = np.load(os.path.join(WORK, "data", "derived", "bge_m3_query_tool_relevance_200x300.npy"))
    ext = d["extension_tools"]
    out = {}

    # 1) 候选规模：200/500/2000
    print("=== 1) 候选规模（加扩展干扰工具）===")
    for target in (200, 500, 2000):
        pool = tools[:target] if target <= len(tools) else tools + ext[:target - len(tools)]
        # 只对前 target 工具算 S（用已有 S 子集 + 扩展工具用静态近似）
        if target <= len(tools):
            Sp = S[:target, :]
            MUp = MU[:target, :]
        else:
            # 扩展工具补 TF-IDF
            Sext = build_tfidf(ext[:target - len(tools)], queries)
            Sp = np.vstack([S, Sext])
            MUp = np.vstack([MU, np.zeros_like(Sext)])
        r_full = run(queries, pool, Sp, MUp, variant="full")
        r_static = run(queries, pool, Sp, MUp, variant="static")
        out[f"scale_{target}"] = {"R@1_static": round(r_static, 4),
                                  "R@1_fusion": round(r_full, 4)}
        print(f"  {target:5d} 工具：静态 R@1={r_static:.4f} 融合 R@1={r_full:.4f}")

    # 2) 标签粒度：功能族 vs 精确接口
    print("=== 2) 标签粒度 ===")
    r_fam = run(queries, tools, S, MU, label="expected_tools", variant="full")
    r_exact = run(queries, tools, S, MU, label="exact_compatible_tools", variant="full")
    out["label_family"] = round(r_fam, 4)
    out["label_exact"] = round(r_exact, 4)
    print(f"  功能族 R@1={r_fam:.4f}  精确接口 R@1={r_exact:.4f}")

    # 3) 编码器替换：静态轨用 BGE-M3（MU）代替 TF-IDF（S）
    print("=== 3) 编码器替换（BGE-M3 静态 vs TF-IDF 静态）===")
    r_bge_static = run(queries, tools, MU, MU, variant="static")
    r_tfidf_static = run(queries, tools, S, MU, variant="static")
    out["encoder_bge_static"] = round(r_bge_static, 4)
    out["encoder_tfidf_static"] = round(r_tfidf_static, 4)
    print(f"  BGE-M3 静态 R@1={r_bge_static:.4f}  TF-IDF 静态 R@1={r_tfidf_static:.4f}")

    # 4) 消融
    print("=== 4) 消融 ===")
    # 4a 去动态分（S_dyn 恒 0.5）
    r_nodyn = run(queries, tools, S, MU, variant="full", sdyn_override=0.5)
    # 4b 去探索项（c_normal=0）
    p_noexp = FinalParams(w_max=0.80, lam=0.10, tau_hours=168.0, n_threshold=0.01,
                          r_threshold=0.15, c_normal=0.0, c_min=0.0, eps=1.0, clip=True)
    r_noexp = run(queries, tools, S, MU, variant="full", p_override=p_noexp)
    # 4c 动态分只留精度项（β=γ=0）
    r_acc_only = run(queries, tools, S, MU, variant="full")
    out["ablate_no_dyn"] = round(r_nodyn, 4)
    out["ablate_no_explore"] = round(r_noexp, 4)
    print(f"  去动态分 R@1={r_nodyn:.4f}  去探索项 R@1={r_noexp:.4f}")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("[done] ->", OUT)


if __name__ == "__main__":
    main()
