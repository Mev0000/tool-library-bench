# Reproduction

## Environment

Python 3.13; `numpy`, `scikit-learn`, `jieba`. BGE-M3 matrices require the ONNX model snapshot used
in the paper; if unavailable, TF-IDF-based comparisons can still be regenerated.

## Steps

1. `python scripts/validate_dataset.py` — check counts, labels and log visibility.
2. `python scripts/evaluate.py --part development` — strict time-forward recall on the development library.
3. `python scripts/evaluate.py --part new_categories` — evaluation on the 20 new function categories.
4. Degradation replay parameters and results are in `results/paired_replay_and_scope.json`.

Seeds 42–71 regenerate log realizations; they do not create new task families.
