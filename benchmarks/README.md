# Benchmark for the JMLR MLOSS paper

`benchmark_mloss.ipynb` produced the validation results in the paper, at library commit 21b6408 (0.1.14). The model is set in cell 1 (`MODEL`). The saved outputs in the notebook are from the qwen3.8:27b run.

`results/` holds the outputs of both runs:

| Folder | Model |
|---|---|
| `benchmark_seed46_21b6408/` | qwen3-vl:32b-instruct |
| `benchmark_seed46_21b6408_qwen3.8-27b/` | qwen3.8:27b |

Each folder contains `report.json` (all scores, per-fold values and p-values), `table.csv` (the summary table), `pip_freeze.txt`, and one folder per modality and run with the discovered schema, the generated features, `run.json` and the GPU power logs.

The first archives stored run means and per-fold scores rounded to four decimals. `rescore_ours.py` refits the logistic regression on the archived feature tables, checks that it reproduces every stored score to four decimals, and writes the unrounded scores to `report.json` and the "Ours" column of `table.csv`; this changed one table entry, AG News 0.793 to 0.794 (qwen3-vl). Baseline columns and p-values are unchanged. Run `python3 benchmarks/rescore_ours.py <results folder>` to check an archive, and add `--write` to update it.
