# Changelog

All notable changes to the dataset are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow `vMAJOR` because compatibility is structural.

## [3.0.0] — 2026-12-12

### Added
- 20 trap tools (static-attractive, recently degraded) and 20 under-specified tools
  (family name removed from the description) to expose the two failure modes of static retrieval.
- Per-tool execution logs at 50 records/tool (6,400 total) with timestamps, success, latency,
  concurrency and accuracy; deterministic regeneration for seeds 42–71.
- `exact_compatible_tools` labels (atomic interface only) for the label-granularity study.
- Family-level 40/20 train–test split (`data/splits_family.json`).
- Precomputed TF-IDF and BGE-M3 score matrices (`data/derived/`).
- JSON Schemas, validation script, statistics generator, and the full reproduction pipeline.
- Paper results as machine-readable JSON (`results/`).

### Changed
- `.npy` matrices are shipped so that BGE-M3 re-encoding is optional.
- Trap degradation calibrated to `early_sr=0.90`, `recent_sr=0.10`, `true_quality=0.20`,
  `lat_growth=2.5`.

## [2.0.0] — earlier internal revision

- 180 tools / 300 queries, per-record timestamps, 40/20 family split. Superseded by v3.

## [1.0.0] — earlier internal revision

- Initial 60-family library and 300 templated queries.
