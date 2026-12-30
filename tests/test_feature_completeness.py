import numpy as np
import pandas as pd


def summarize_feature_completeness(df: pd.DataFrame) -> dict[str, int]:
    invalid_mask = df.isna() | df.isin(["", "not given by LLM"])
    return {
        "rows": int(len(df)),
        "invalid_cells": int(invalid_mask.to_numpy().sum()),
        "rows_with_issues": int(invalid_mask.any(axis=1).sum()),
    }


def test_summarize_feature_completeness_offline():
    df = pd.DataFrame(
        {
            "f1": ["ok", "not given by LLM", "", np.nan],
            "f2": ["yes", "yes", "no", "no"],
        },
        index=[10, 20, 30, 40],
    )
    summary = summarize_feature_completeness(df)
    assert summary == {"rows": 4, "invalid_cells": 3, "rows_with_issues": 3}