#!/usr/bin/env python3
"""Reproduce the main strict time-forward readings from the unified dataset."""
from __future__ import annotations
import argparse, hashlib, json, math, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "data/tool_library_bench.json").read_text(encoding="utf-8"))
CAL = json.loads((ROOT / "results/calibration.json").read_text(encoding="utf-8"))["best"]
SEED_TAG = DATA["seed_tag"]


def h(s: str) -> float:
    return int(hashlib.sha256((SEED_TAG + s).encode("utf-8")).hexdigest()[:8], 16) / 0x100000000


def make_logs(tool, seed, n=100):
    if tool["variant_type"] == "param":
        return []
    vid = tool["id"]
    ph = tool["pseudo_history"]
    res = tool["resource"]
    logs = []
    if tool.get("is_trap"):
        early, recent = tool["early_sr"], tool["recent_sr"]
        lat0 = res["avg_latency_ms"]
    else:
        early = recent = float(ph["accuracy"])
        lat0 = float(res["avg_latency_ms"])
    blk = float(ph["block_rate"])
    for i in range(n):
        t = 1797120000.0 - 30 * 86400.0 + (i + 0.5) / n * 30 * 86400.0
        sr = early if i < n // 2 else recent
        success = h(f"{vid}#{seed}#{i}#s") < sr
        if tool.get("is_trap"):
            conc = 6 + int(h(f"{vid}#{seed}#{i}#c") * 7)
            factor = 1.0 + (i / n) * 1.5
        else:
            is_block = h(f"{vid}#{seed}#{i}#b") < blk
            conc = (8 + int(h(f"{vid}#{seed}#{i}#c") * 8) + 1) if is_block else int(h(f"{vid}#{seed}#{i}#c") * 8) + 1
            factor = 1.0
        latency = lat0 * factor * (0.85 + h(f"{vid}#{seed}#{i}#l") * 0.30)
        logs.append({"timestamp": round(t, 1), "success": success,
                     "latency_ms": round(max(20.0, latency), 1), "concurrency": conc,
                     "accuracy": round((0.70 + h(f"{vid}#{seed}#{i}#a") * 0.18 if tool.get("is_trap") else 0.85 + h(f"{vid}#{seed}#{i}#a") * 0.12), 4) if success else 0.0})
    return logs


def dyn_score(logs, p99, now):
    if not logs:
        return 0.5
    aw = lw = ws = 0.0; nb = 0
    for l in logs:
        w = math.exp(-0.01 * max(0.0, (now - l["timestamp"]) / 3600.0))
        aw += w * l["accuracy"]; lw += w * max(0.0, 1 - l["latency_ms"] / max(p99, 1.0)); ws += w
        nb += int(l["concurrency"] >= 8)
    return max(0.0, min(1.0, 0.6 * (aw / ws if ws else 0.5) + 0.2 * (lw / ws if ws else 0.5) - 0.2 * nb / len(logs)))


def main(part):
    tools = [t for t in DATA["tools"] if t["subset"] == part or part == "new_categories"]
    queries = [(i, q) for i, q in enumerate(DATA["queries"]) if q["subset"] == part and q["group"] != "paraphrase"]
    tag = "development" if part == "development" else "new_categories"
    S = np.load(ROOT / f"data/derived/{tag}_tfidf.npy")
    try:
        MU = np.load(ROOT / f"data/derived/{tag}_bge.npy")
    except FileNotFoundError:
        MU = None
    mn, mx, lam = CAL["omega_min"], CAL["omega_max"], CAL["lam"]
    hits = {"static": 0, "fixed": 0, "full": 0}; total = 0
    for seed in DATA["seeds"]:
        logs = {t["id"]: make_logs(t, seed) for t in tools}
        p99 = {t["id"]: float(t["resource"].get("p99_latency_ms") or 5000.0) for t in tools}
        for qi, q in queries:
            vis = {t["id"]: [l for l in logs[t["id"]] if l["timestamp"] < q["tq"]] for t in tools}
            T = max(1, sum(len(v) for v in vis.values()))
            sdv = np.array([dyn_score(vis[t["id"]], p99[t["id"]], q["tq"]) for t in tools])
            dec = np.array([sum(math.exp(-max(0.0, (q["tq"] - l["timestamp"]) / 3600.0) / 168.0) for l in vis[t["id"]]) for t in tools])
            col = qi - DATA["n_development_queries"] if part == "new_categories" else qi
            mu = MU[:, col] if MU is not None else S[:, col]
            ne = mu / max(float(mu.mean()), 1e-9) * dec
            om = np.minimum(1.0, mn + (mx - mn) * (1 - np.exp(-lam * ne)))
            term = 0.01 * math.log(T) / (ne + 1.0)
            st = S[:, col]
            scores = {"static": st, "fixed": np.clip(0.5 * st + 0.5 * sdv, 0, 1),
                      "full": np.clip((1 - om) * st + om * sdv + term, 0, 1)}
            exp = set(q["expected_tools"])
            for k, v in scores.items():
                hits[k] += int(tools[int(np.argmax(v))]["id"] in exp)
            total += 1
    print(json.dumps({k: round(v / total, 4) for k, v in hits.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", choices=("development", "new_categories"), required=True)
    main(ap.parse_args().part)
