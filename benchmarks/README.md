# Benchmark for the JMLR MLOSS paper

`benchmark_mloss.ipynb` produced the validation results in the paper. It is saved as it ran, with its outputs: one pass from top to bottom with qwen3.8:27b at library commit fa00b43 (0.1.14). The model is set in cell 1 (`MODEL`) and the library version in cell 0 (`LFG_REF`). The pip output of cell 0 was cleared because it contained a user account path.

`results/` holds the outputs of both runs:

| Folder | Model | Library commit |
|---|---|---|
| `benchmark_seed46_4dda8ae_qwen3-vl-32b-instruct/` | qwen3-vl:32b-instruct | 4dda8ae |
| `benchmark_seed46_fa00b43_qwen3.8-27b/` | qwen3.8:27b | fa00b43 |

The two commits differ only in a test file, not in the library. The qwen3-vl run is the one reported in the paper; the qwen3.8 run is the notebook saved here. Each folder contains `report.json` (all scores, per-fold values and p-values), `table.csv` (the summary table), `pip_freeze.txt`, `selection.txt`, `video_folds.csv`, and one folder per modality and run with the discovered schema, the generated features, `run.json` and the GPU power logs.

The qwen3-vl run was interrupted: the notebook server stopped after run 0. Run 0 was reloaded from its `run.json` files and runs 1 and 2 were then executed with the same `run_pipeline` call, skipping runs already on disk. Every run discovers its schema from its own sample and writes its own folder.

## What was drawn

`selection.txt` lists every file of `data/benchmark` after the notebook built it (`find data/benchmark -type f | sort`): the discovery samples of each run and the evaluation items. Both models used the same selection, which depends only on the seed (46), the sorted file lists of the datasets and the grouping below. The evaluation items are also in the `File` column of each `all_features.csv`.

UCF-101 clips come in groups cut from one recording (`v_<action>_g01_c03.avi` is group `g01`, clip `c03`). The notebook draws the discovery samples and the evaluation set by group, so no group is in both and none is used by two runs, and the video cross-validation keeps each group in either the training or the test half (`StratifiedGroupKFold`, seed `46` plus the repetition number). The baseline uses the same folds. `video_folds.csv` records them: one row per clip with its source recording and, for each of the ten repetitions, the number of the fold in which the clip was tested. `rescore_ours.py --folds` writes it from the archive, using the same fold function as the notebook, after checking that it reproduces every stored score.

## What varies between runs

Within one model, the three runs differ only in the discovery sample. The evaluation items, the cross-validation folds, the key frames of each video (K-Means is seeded since #110) and the decoding (temperature 0) are fixed, so the spread across runs shows how much the result depends on that sample. A model server on a GPU does not guarantee identical output for identical input, so repeating the image and video generation can still change individual answers; the text and tabular tables reproduced exactly when re-run.

## Time and cost

`run.json` and `table.csv` also record the generation time and the electricity measured above idle. They depend on how busy the shared GPU server was and are not comparable between the two runs (the qwen3-vl run took several times longer than the qwen3.8 run), so the paper does not report them.

## Checking an archive

`rescore_ours.py` refits the logistic regression on the archived feature tables and checks that it reproduces every stored score to four decimals; it reads the fold scheme from the `cv` entry of `report.json`. Run `python3 benchmarks/rescore_ours.py <results folder>` to check an archive, and add `--write` to write the unrounded scores to `report.json` and the "Ours" column of `table.csv`. The baseline columns and the p-values are left as archived.
