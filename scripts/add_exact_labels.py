# -*- coding: utf-8 -*-
"""为 ToolLibrary-Bench v3 追加 exact 接口标签（仅 atomic 变体兼容）。

对应论文 3.4 节「标签粒度」实验：family 标签含同族 3 个变体，
exact 标签仅 atomic 标准接口。运行后原地改写 data/tool_library_bench_v3.json。
"""
from __future__ import annotations
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
WORK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(WORK, "data", "tool_library_bench_v3.json")

def main():
    d = json.load(open(LIB, encoding="utf-8"))
    for q in d["queries"]:
        q["exact_compatible_tools"] = [f"{q['family_id']}-atomic"]
    d["meta"]["exact_tool_label_rule"] = (
        "每族仅 atomic 标准接口判为兼容；overlap（不同接口）与 param（不同参数结构）视为不兼容")
    d["meta"]["label_kinds"] = ["family（同族 3 变体均正确）", "exact_tool（仅 atomic 兼容）"]
    with open(LIB, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    print("[done]", LIB)

if __name__ == "__main__":
    main()
