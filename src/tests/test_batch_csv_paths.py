# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
"""Check output paths before cached text generation starts."""

import json
from pathlib import Path

import pandas as pd
import pytest

from llm_feature_gen.batch import generate_features_from_texts_cached


class OfflineProvider:
    text_model = "offline"

    def __init__(self):
        self.calls = 0

    def text_features(self, texts, **kwargs):
        self.calls += 1
        return [{"features": {"tone": "neutral"}} for _ in texts]


@pytest.fixture
def inputs(tmp_path):
    root = tmp_path / "input"
    for label in ("all", "other"):
        folder = root / label
        folder.mkdir(parents=True)
        (folder / "sample.txt").write_text(label, encoding="utf-8")

    feature = {
        "feature": "tone",
        "description": "Tone of the message",
        "possible_values": ["neutral", "positive"],
    }
    schema = tmp_path / "schema.json"
    schema.write_text(json.dumps({"proposed_features": [feature]}), encoding="utf-8")
    return {
        "root_folder": root,
        "discovered_features_path": schema,
        "provider": OfflineProvider(),
        "output_dir": tmp_path / "out",
    }


def test_default_merge_cannot_overwrite_class_all(inputs):
    with pytest.raises(ValueError, match="merged_csv_name"):
        generate_features_from_texts_cached(**inputs)

    assert inputs["provider"].calls == 0
    assert not inputs["output_dir"].exists()


@pytest.mark.parametrize("filename", ["other_feature_values.csv", "./other_feature_values.csv"])
def test_name_clash_in_last_class_preserves_existing_files(inputs, filename):
    output = inputs["output_dir"]
    output.mkdir()
    existing = output / "other_feature_values.csv"
    existing.write_bytes(b"previous results")

    with pytest.raises(ValueError, match="merged_csv_name"):
        generate_features_from_texts_cached(
            **inputs, classes=["all", "other"], merged_csv_name=filename
        )

    assert inputs["provider"].calls == 0
    assert list(output.iterdir()) == [existing]
    assert existing.read_bytes() == b"previous results"


def test_distinct_merged_name_keeps_class_rows_separate(inputs):
    paths = generate_features_from_texts_cached(**inputs, merged_csv_name="combined.csv")

    assert Path(paths["__merged__"]).name == "combined.csv"
    assert pd.read_csv(paths["all"])["Class"].tolist() == ["all"]
    assert pd.read_csv(paths["other"])["Class"].tolist() == ["other"]
    assert sorted(pd.read_csv(paths["__merged__"])["Class"]) == ["all", "other"]


def test_class_all_is_valid_without_merging(inputs):
    paths = generate_features_from_texts_cached(**inputs, merge_to_single_csv=False)

    assert set(paths) == {"all", "other"}
    assert pd.read_csv(paths["all"])["Class"].tolist() == ["all"]


def test_unselected_class_does_not_block_default_merge(inputs):
    paths = generate_features_from_texts_cached(**inputs, classes=["other"])

    assert set(paths) == {"other", "__merged__"}
    assert Path(paths["__merged__"]).name == "all_feature_values.csv"
    assert pd.read_csv(paths["__merged__"])["Class"].tolist() == ["other"]
