"""v3 子实验 30 种子复算：把 3.4（规模、标签粒度、编码器）与 3.6（消融）
从单种子 42 对齐到与表 1 相同的 30 种子口径。"""
from __future__ import annotations
import json, os, sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, WORK); sys.path.insert(0, os.path.join(HERE, "core"))

import run_supplementary as SP
import analyze as AN
SEEDS = list(range(42, 72))
from final_scoring import FinalParams

OUT = os.path.join(WORK, "results", "boundaries_30seed.json")


def mean_sd(v):
    return {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v, ddof=1)), 4),
            "min": round(float(min(v)), 4), "max": round(float(max(v)), 4)}


def main():
    d = json.load(open(SP.LIB, encoding="utf-8"))
    tools, queries = d["tools"], d["queries"]
    S = np.load(os.path.join(WORK, "data", "derived", "tfidf_static_scores_200x300.npy"))
    MU = np.load(os.path.join(WORK, "data", "derived", "bge_m3_query_tool_relevance_200x300.npy"))
    ext = d["extension_tools"]

    p_noexp = FinalParams(w_max=0.80, lam=0.10, tau_hours=168.0, n_threshold=0.01,
                          r_threshold=0.15, c_normal=0.0, c_min=0.0, eps=1.0, clip=True)
    S_ext = SP.build_tfidf(ext, queries)

    def pools(target):
        if target <= len(tools):
            return tools[:target], S[:target, :], MU[:target, :]
        n = target - len(tools)
        return (tools + ext[:n],
                np.vstack([S, S_ext[:n]]),
                np.vstack([MU, np.zeros_like(S_ext[:n])]))

    jobs = {}
    for target in (200, 500, 2000):
        jobs[f"scale_{target}"] = ("scale", target)
    jobs["label_family"] = ("label", "expected_tools")
    jobs["label_exact"] = ("label", "exact_compatible_tools")
    jobs["encoder_bge_static"] = ("bge", None)
    jobs["encoder_tfidf_static"] = ("tfidf", None)
    jobs["ablate_no_dyn"] = ("nodyn", None)
    jobs["ablate_no_explore"] = ("noexp", None)

    acc = {k: [] for k in jobs}
    for s in SEEDS:
        SP.SEED = s
        for key, spec in jobs.items():
            kind, arg = spec
            if kind == "scale":
                pool, Sp, MUp = pools(arg)
                acc[key].append(SP.run(queries, pool, Sp, MUp, variant="full"))
            elif kind == "label":
                acc[key].append(SP.run(queries, tools, S, MU, label=arg, variant="full"))
            elif kind == "bge":
                acc[key].append(SP.run(queries, tools, MU, MU, variant="static"))
            elif kind == "tfidf":
                acc[key].append(SP.run(queries, tools, S, MU, variant="static"))
            elif kind == "nodyn":
                acc[key].append(SP.run(queries, tools, S, MU, variant="full", sdyn_override=0.5))
            elif kind == "noexp":
                acc[key].append(SP.run(queries, tools, S, MU, variant="full", p_override=p_noexp))
        print(f"  seed {s} done", flush=True)

    out = {k: mean_sd(v) for k, v in acc.items()}
    out["scale_static"] = {}
    for target in (200, 500, 2000):
        pool, Sp, MUp = pools(target)
        vals = []
        for s in SEEDS:
            SP.SEED = s
            vals.append(SP.run(queries, pool, Sp, MUp, variant="static"))
        out["scale_static"][f"scale_{target}"] = mean_sd(vals)

    print(json.dumps({k: v["mean"] for k, v in out.items() if k != "scale_static"},
                     ensure_ascii=False, indent=1))
    print(json.dumps({k: v["mean"] for k, v in out["scale_static"].items()}, ensure_ascii=False))
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("[done] ->", OUT)


if __name__ == "__main__":
    main()
