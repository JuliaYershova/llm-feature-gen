import numpy as np
import pandas as pd
from llm_feature_gen import summarize_feature_completeness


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