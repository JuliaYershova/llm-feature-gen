# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
"""Regression tests for missing label_column validation in tabular generation."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from llm_feature_gen import generate as gen


class _FakeProvider:
    def text_features(self, texts, **kwargs):
        return [{"features": {"topic": "billing"}} for _ in texts]


def test_prepare_tabular_inputs_raises_on_missing_label_column(tmp_path: Path):
    csv_path = tmp_path / "rows.csv"
    csv_path.write_text("text,diabetes\nhello,1\nworld,0\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Column 'diabtes' not found in rows.csv"):
        gen._prepare_tabular_inputs(csv_path, text_column="text", label_column="diabtes")


def test_prepare_tabular_inputs_accepts_existing_or_omitted_label_column(tmp_path: Path):
    csv_path = tmp_path / "rows.csv"
    csv_path.write_text("text,diabetes\nhello,1\nworld,0\n", encoding="utf-8")

    with_labels = gen._prepare_tabular_inputs(csv_path, text_column="text", label_column="diabetes")
    assert with_labels == [
        {"text": "hello", "label": 1},
        {"text": "world", "label": 0},
    ]

    without_labels = gen._prepare_tabular_inputs(csv_path, text_column="text", label_column=None)
    assert without_labels == [
        {"text": "hello"},
        {"text": "world"},
    ]


def test_generate_features_from_tabular_does_not_silently_fallback_on_missing_label_column(
    tmp_path: Path,
):
    root = tmp_path / "data"
    (root / "folder_name").mkdir(parents=True)
    (root / "folder_name" / "rows.csv").write_text(
        "text,diabetes\nhello,1\nworld,0\n",
        encoding="utf-8",
    )
    schema = tmp_path / "schema.json"
    schema.write_text(
        '{"proposed_features": [{"feature": "topic", "possible_values": ["billing", "other"]}]}',
        encoding="utf-8",
    )

    with pytest.raises(gen.GenerationError, match="Column 'diabtes' not found in rows.csv"):
        gen.generate_features_from_tabular(
            root_folder=root,
            discovered_features_path=schema,
            output_dir=tmp_path / "out_raise",
            provider=_FakeProvider(),
            text_column="text",
            label_column="diabtes",
            on_error="raise",
        )

    # With default on_error="fill", the file fails preparation instead of writing
    # bogus folder_name labels for every row.
    paths = gen.generate_features_from_tabular(
        root_folder=root,
        discovered_features_path=schema,
        output_dir=tmp_path / "out_fill",
        provider=_FakeProvider(),
        text_column="text",
        label_column="diabtes",
    )
    df = pd.read_csv(paths["folder_name"])
    assert df.empty
