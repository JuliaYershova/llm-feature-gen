from unittest.mock import Mock, patch

import pytest

from llm_feature_gen.generate import _prepare_tabular_inputs
from llm_feature_gen.discover import discover_features_from_tabular


@pytest.mark.parametrize("delimiter", [",", ";"])
def test_generation_csv_delimiter(tmp_path, delimiter):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        f"review{delimiter}label\n"
        f"Great{delimiter}positive\n"
        f"Bad{delimiter}negative\n",
        encoding="utf-8"
    )

    result = _prepare_tabular_inputs(
        csv_path,
        text_column="review",
        label_column="label"
    )

    assert result == [
        {"text": "Great", "label": "positive"},
        {"text": "Bad", "label": "negative"}
    ]


@pytest.mark.parametrize("delimiter", [",", ";"])
def test_discovery_csv_delimiter(tmp_path, delimiter):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        f"review{delimiter}label\n"
        f"Great{delimiter}positive\n"
        f"Bad{delimiter}negative\n",
        encoding="utf-8"
    )

    with patch(
        "llm_feature_gen.discover.discover_features_from_texts"
    ) as mock_discovery:
        discover_features_from_tabular(
            file_or_folder=csv_path,
            text_column="review",
            provider=Mock(),
            output_dir=tmp_path
        )

        mock_discovery.assert_called_once()
        assert mock_discovery.call_args.kwargs[
            "texts_or_file"
        ] == ["Great", "Bad"]


def test_generation_single_column_csv(tmp_path):
    csv_path = tmp_path / "single.csv"
    csv_path.write_text(
        "review\nGreat\nBad\n",
        encoding="utf-8"
    )

    result = _prepare_tabular_inputs(
        csv_path,
        text_column="review"
    )

    assert [row["text"] for row in result] == [
        "Great", "Bad"
    ]


def test_discovery_single_column_csv(tmp_path):
    csv_path = tmp_path / "single.csv"
    csv_path.write_text(
        "review\nGreat\nBad\n",
        encoding="utf-8"
    )

    with patch(
        "llm_feature_gen.discover.discover_features_from_texts"
    ) as mock_discovery:
        discover_features_from_tabular(
            file_or_folder=csv_path,
            text_column="review",
            provider=Mock(),
            output_dir=tmp_path
        )

        assert mock_discovery.call_args.kwargs[
            "texts_or_file"
        ] == ["Great", "Bad"]


def test_generation_csv_missing_text_column(tmp_path):
    csv_path = tmp_path / "missing.csv"
    csv_path.write_text(
        "other;label\nGreat;positive\nBad;negative\n",
        encoding="utf-8"
    )

    with pytest.raises(ValueError, match="Column 'review' not found"):
        _prepare_tabular_inputs(
            csv_path,
            text_column="review",
            label_column="label"
        )
