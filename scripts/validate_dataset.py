#!/usr/bin/env python3
"""Validate the unified dataset against the reported sizes and label rules."""
import json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
D = json.loads((ROOT / "data/tool_library_bench.json").read_text(encoding="utf-8"))
errors = []
def check(cond, msg):
    if not cond: errors.append(msg)
check(D["n_tools"] == 265, "tool count")
check(D["n_queries"] == 560, "query count")
check(len(D["tools"]) == 265 and len(D["queries"]) == 560, "array counts")
check(len({t["family_id"] for t in D["tools"]}) == 80, "family count")
check(sum(1 for t in D["tools"] if t["subset"] == "development") == 200, "development tools")
check(sum(1 for t in D["tools"] if t["subset"] == "new_categories") == 65, "new tools")
check(D["n_base_seed_logs"] == 17300, "base-seed log count")
for q in D["queries"]:
    check(bool(q["expected_tools"]), f"empty labels: {q['id']}")
    check(set(q["expected_tools"]).issubset({t['id'] for t in D['tools']}), f"bad label: {q['id']}")
print("VALID" if not errors else "INVALID: " + "; ".join(errors[:10]))
sys.exit(0 if not errors else 1)
