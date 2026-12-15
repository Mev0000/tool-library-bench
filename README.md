# ToolLibrary-Bench

A deterministic synthetic benchmark for **tool candidate ranking** in LLM-agent tool-use pipelines.
It provides time-forward execution histories, query relevance labels and paired degradation traces
so that static retrieval and history-aware ranking can be compared under identical candidates.

The dataset accompanies the paper *Ranking Tool Candidates for Language Model Agents Using Execution History*.
Repository: <https://github.com/Mev0000/tool-library-bench>.

## Scope

- Entirely synthetic. No real vendor catalog, production trace or third-party tool log is redistributed.
- Public resources (API-Bank, ToolRet) are referenced by URL only; only derived measurement results are included.
- Seeds change log sampling, not task families. The unit of generalization is the function family.

## Contents

| Item | Value |
|---|---:|
| Function families | 80 (60 development + 20 new categories) |
| Tools | 265 (200 development + 65 new) |
| Queries | 560 (420 development + 140 new; 360 + 120 main-evaluation) |
| Timestamped logs | 17,300 at the base seed; 30 seeds (42–71) regenerable |
| Paired replay | 5 distractor tools × query days 12/18/24 × stable/degraded trajectories |
| Public-data checks | API-Bank static retrieval; ToolRet relevance-label replay |

## Layout

- `data/tool_library_bench.json`: canonical tools, queries and base-seed logs.
- `data/derived/`: precomputed TF-IDF and BGE-M3 query–tool matrices.
- `results/`: paper readings, calibration, paired replay, ranking cost and public-data checks.
- `scripts/`: deterministic log generation, scoring and validation.
- `docs/`: data dictionary, provenance and reproduction notes.

## Reproduce

```bash
python scripts/validate_dataset.py
python scripts/evaluate.py --part development
python scripts/evaluate.py --part new_categories
```

See `docs/reproduce.md` for model paths and scoring details.

## License

Data and documentation: CC BY 4.0. Scripts: MIT. See `LICENSE`, `LICENSE-CODE`, `NOTICE`.
