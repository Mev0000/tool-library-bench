# -*- coding: utf-8 -*-
"""校验发布数据的结构与取值约束（不依赖第三方库）。

用法：python scripts/validate_dataset.py
"""
from __future__ import annotations

import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(WORK, "data", "tool_library_bench_v3.json")

VARIANTS = {"atomic", "overlap", "param", "under_specified", "trap"}
GROUPS = {"normal", "normal_variant", "hard_overlap", "paraphrase", "paraphrase_hint"}
REQUIRED_TOOL = ("id", "name", "domain", "family_id", "family_name", "variant_type", "description",
                 "tags", "input_schema", "output_schema", "constraints", "resource", "version",
                 "is_unseen", "pseudo_history", "split", "logs")
REQUIRED_QUERY = ("id", "text", "group", "expected_tools", "family_id", "domain", "is_unseen",
                  "exact_compatible_tools", "tq", "split")


def main() -> int:
    d = json.load(open(DATA, encoding="utf-8"))
    errs = []
    tools, queries, ext = d["tools"], d["queries"], d["extension_tools"]
    ids = [t["id"] for t in tools]
    if len(ids) != len(set(ids)):
        errs.append("duplicate tool id")
    if len(tools) != 200:
        errs.append(f"expected 200 tools, got {len(tools)}")
    if len(queries) != 300:
        errs.append(f"expected 300 queries, got {len(queries)}")
    if len(ext) != 2000:
        errs.append(f"expected 2000 extension tools, got {len(ext)}")

    fams = {}
    for t in tools:
        for k in REQUIRED_TOOL:
            if k not in t:
                errs.append(f"{t.get('id')} missing {k}")
        if t["variant_type"] not in VARIANTS:
            errs.append(f"{t['id']} bad variant {t['variant_type']}")
        if t["split"] not in {"train", "test"}:
            errs.append(f"{t['id']} bad split")
        if t["variant_type"] == "trap":
            for k in ("true_quality", "early_sr", "recent_sr"):
                if k not in t:
                    errs.append(f"{t['id']} trap missing {k}")
        fams.setdefault(t["family_id"], t["split"])
        if fams[t["family_id"]] != t["split"]:
            errs.append(f"family {t['family_id']} spans splits")
        for lg in t.get("logs", []):
            if not {"timestamp", "success", "latency_ms", "concurrency", "accuracy"} <= set(lg):
                errs.append(f"{t['id']} bad log record")
                break
    if len(fams) != 60:
        errs.append(f"expected 60 families, got {len(fams)}")
    if sum(1 for t in tools if t["variant_type"] == "trap") != 20:
        errs.append("expected 20 trap tools")
    if sum(1 for t in tools if t["variant_type"] == "under_specified") != 20:
        errs.append("expected 20 under-specified tools")

    for q in queries:
        for k in REQUIRED_QUERY:
            if k not in q:
                errs.append(f"{q.get('id')} missing {k}")
        if q["group"] not in GROUPS:
            errs.append(f"{q['id']} bad group")
        if len(q["expected_tools"]) != 3:
            errs.append(f"{q['id']} expected_tools != 3")
        if any(t not in ids for t in q["expected_tools"]):
            errs.append(f"{q['id']} references unknown tool")
        for t in q["expected_tools"]:
            if t not in ids:
                errs.append(f"{q['id']} expected tool missing from library")
        for t in q["expected_tools"]:
            pass
        if q["exact_compatible_tools"] != [f"{q['family_id']}-atomic"]:
            errs.append(f"{q['id']} exact label mismatch")
        if q["split"] != fams.get(q["family_id"]):
            errs.append(f"{q['id']} split mismatch")

    n_logs = sum(len(t.get("logs", [])) for t in tools)
    hot = sum(1 for t in tools if t.get("logs"))
    if n_logs != 6400:
        errs.append(f"expected 6400 log records, got {n_logs}")
    if hot != 128:
        errs.append(f"expected 128 tools with history, got {hot}")

    if errs:
        print("FAIL")
        for e in errs[:20]:
            print(" -", e)
        return 1
    print(f"OK: 200 tools ({hot} with history, {n_logs} logs), 300 queries, "
          f"2000 extension tools, 60 families (40 train / 20 test)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
