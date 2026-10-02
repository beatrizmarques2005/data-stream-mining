# Experiments

Scripts that run baseline vs extension under the **same** frozen protocol (same streams, order, preprocessing, seeds and checkpoints).

Suggested naming: `exp01_reproduction.py`, `exp02_main_comparison.py`, `exp03_sensitivity.py`.

Every script should:
- read its settings from `configs/`;
- run each stochastic configuration over all seeds listed there;
- save raw per-run outputs to `results/` (never only the best run).
