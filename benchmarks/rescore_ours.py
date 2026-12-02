#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
"""Re-score the generated-feature side of an archived benchmark at full precision.

The first archives stored run means and per-fold scores rounded to four decimals,
and the summary table averaged those rounded run means. On AG News that made
0.7935001 print as 0.793 instead of 0.794. This script refits the logistic
regression on the archived feature tables, checks that it reproduces every stored
score to four decimals, and then writes the unrounded scores to ``report.json``
and the "Ours" column of ``table.csv``. The baseline columns and the p-values
are left as archived: the baselines need the original datasets and CLIP, and
rounding the baseline to four decimals does not change any table entry.

    python3 benchmarks/rescore_ours.py benchmarks/results/benchmark_seed46_21b6408 --write

Without ``--write`` it only reports what would change.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold

DATASETS = {"text": "AG News (4)", "tabular": "Adult (2)", "image": "CUB-200 (4)", "video": "UCF-101 (4)"}


def item_order(file_name):
    """Order of the notebook's collect(): file name, tabular rows in row order."""
    match = re.match(r"(.+\.csv)__row_(\d+)$", file_name)
    return (match.group(1), int(match.group(2))) if match else (file_name, 0)


def fold_scores(X, y, seed, folds, repeats):
    cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    scores = []
    for train, test in cv.split(np.zeros(len(y)), y):
        model = LogisticRegression(max_iter=2000, random_state=seed).fit(X[train], y[train])
        scores.append(f1_score(y[test], model.predict(X[test]), average="macro"))
    return np.array(scores)


def rescore(archive, modality, runs, seed, folds, repeats):
    tables = [pd.read_csv(archive / f"{modality}_run{r}" / "all_features.csv")
              .drop_duplicates("File").set_index("File") for r in range(len(runs))]
    survived = set.intersection(*(set(t.index) for t in tables))
    items = sorted(survived, key=lambda f: (tables[0].loc[f, "Class"], item_order(f)))
    y = np.array([tables[0].loc[i, "Class"] for i in items])
    out = []
    for r, table in enumerate(tables):
        features = [c for c in table.columns if c not in ("Class", "raw_llm_output")]
        X = pd.get_dummies(table.loc[items, features].astype(str), dtype=float).values
        scores = fold_scores(X, y, seed, folds, repeats)
        stored = runs[r]
        if (round(float(scores.mean()), 4) != stored["macro_f1_ours"]
                or not np.array_equal(scores.round(4), np.array(stored["folds_ours"]))):
            raise SystemExit(f"{modality} run{r}: refit does not reproduce the archived scores")
        out.append(scores)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("archive", type=Path)
    parser.add_argument("--write", action="store_true", help="update report.json and table.csv")
    args = parser.parse_args()

    report_path = args.archive / "report.json"
    report = json.loads(report_path.read_text())
    config = report["config"]
    repeats, folds = (int(x) for x in re.match(r"(\d+)x(\d+)-fold", config["cv"]).groups())
    table = pd.read_csv(args.archive / "table.csv", dtype=str, keep_default_na=False)

    for modality, entry in report["modalities"].items():
        scores = rescore(args.archive, modality, entry["runs"], config["seed"], folds, repeats)
        means = [float(s.mean()) for s in scores]
        ours = f"{np.mean(means):.3f} ± {np.std(means, ddof=1):.3f}"
        row = table["Dataset"] == DATASETS[modality]
        print(f"{modality:8s} table: {table.loc[row, 'Ours'].iloc[0]}  full precision: {ours}")
        table.loc[row, "Ours"] = ours
        for run, fold in zip(entry["runs"], scores):
            run["macro_f1_ours"] = float(fold.mean())
            run["folds_ours"] = fold.tolist()

    if args.write:
        report_path.write_text(json.dumps(report, indent=2, default=str))
        table.to_csv(args.archive / "table.csv", index=False)
        print("written")


if __name__ == "__main__":
    main()
