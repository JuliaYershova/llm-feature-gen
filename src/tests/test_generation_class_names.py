# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
"""Regression tests for duplicate class names in folder-based generation."""

import json

import pandas as pd
import pytest

from llm_feature_gen import (
    generate_features,
    generate_features_from_texts_cached,
    generate_features_multiclass,
)


class FakeProvider:
    text_model = "fake-model"

    def __init__(self):
        self.calls = []

    def text_features(self, texts, **kwargs):
        self.calls.extend(texts)
        return [{"features": {"tone": "neutral"}} for _ in texts]


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "data"
    for label in ("A", "B"):
        (root / label).mkdir(parents=True)
        (root / label / "sample.txt").write_text(
            f"Example {label}", encoding="utf-8"
        )
    schema = {"proposed_features": [{"feature": "tone", "possible_values": ["neutral"]}]}
    schema_path = tmp_path / "schema.json"
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    return root, schema_path, schema


@pytest.mark.parametrize("mode", ["standard", "cached", "multiclass"])
def test_duplicate_classes_are_rejected_before_generation(tmp_path, dataset, mode):
    root, schema_path, schema = dataset
    provider = FakeProvider()
    out = tmp_path / "out"
    kwargs = dict(
        root_folder=root,
        provider=provider,
        output_dir=out,
        merge_to_single_csv=True,
    )

    with pytest.raises(ValueError, match="Duplicate class names"):
        if mode == "standard":
            generate_features(
                discovered_features_path=schema_path,
                classes=["A", "B", "A"],
                **kwargs,
            )
        elif mode == "cached":
            generate_features_from_texts_cached(
                discovered_features_path=schema_path,
                classes=["A", "B", "A"],
                **kwargs,
            )
        else:
            generate_features_multiclass(
                discovered_features=schema,
                classes=["A", "A"],
                **kwargs,
            )

    assert provider.calls == []
    assert not out.exists()


@pytest.mark.parametrize("mode", ["standard", "cached", "multiclass"])
def test_distinct_classes_keep_one_row_per_source(tmp_path, dataset, mode):
    root, schema_path, schema = dataset
    provider = FakeProvider()
    kwargs = dict(
        root_folder=root,
        classes=["B", "A"],
        provider=provider,
        output_dir=tmp_path / "out",
        merge_to_single_csv=True,
    )

    if mode == "standard":
        result = generate_features(discovered_features_path=schema_path, **kwargs)
    elif mode == "cached":
        result = generate_features_from_texts_cached(
            discovered_features_path=schema_path, **kwargs
        )
    else:
        result = generate_features_multiclass(discovered_features=schema, **kwargs)

    merged = pd.read_csv(result["__merged__"])
    assert merged["Class"].tolist() == ["B", "A"]
    assert provider.calls == ["Example B", "Example A"]
