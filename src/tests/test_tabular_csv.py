# SPDX-License-Identifier: MIT
from unittest.mock import Mock

import pytest

from llm_feature_gen import discover
from llm_feature_gen.generate import _prepare_tabular_inputs


@pytest.mark.parametrize("entrypoint", ["discover", "generate"])
@pytest.mark.parametrize(
    ("contents", "column", "expected"),
    [
        ('review;label\n"Great; thanks";positive\nBad;negative\n', "review",
         [{"text": "Great; thanks", "label": "positive"}, {"text": "Bad", "label": "negative"}]),
        ('review,label\n"Great; thanks",positive\nBad,negative\n', "review",
         [{"text": "Great; thanks", "label": "positive"}, {"text": "Bad", "label": "negative"}]),
        ('review\n"Great; thanks"\nBad\n', "review",
         [{"text": "Great; thanks"}, {"text": "Bad"}]),
        ('"review;label"\n"Great; thanks"\n', "review;label", [{"text": "Great; thanks"}]),
    ],
)
def test_read_real_csv_in_discovery_and_generation(tmp_path, monkeypatch, contents, column, expected, entrypoint):
    source = tmp_path / "reviews.csv"
    source.write_text(contents, encoding="utf-8")
    if entrypoint == "generate":
        assert _prepare_tabular_inputs(source, column, "label") == expected
        return
    capture = Mock()
    monkeypatch.setattr(discover, "discover_features_from_texts", capture)
    discover.discover_features_from_tabular(source, text_column=column, provider=Mock())
    assert capture.call_args.kwargs["texts_or_file"] == [row["text"] for row in expected]


def test_discovery_reads_both_delimiters_in_one_folder(tmp_path, monkeypatch):
    (tmp_path / "a.csv").write_text("review,label\nFirst,positive\n", encoding="utf-8")
    (tmp_path / "b.csv").write_text("review;label\nSecond;positive\n", encoding="utf-8")
    capture = Mock()
    monkeypatch.setattr(discover, "discover_features_from_texts", capture)
    discover.discover_features_from_tabular(tmp_path, text_column="review", provider=Mock())
    assert capture.call_args.kwargs["texts_or_file"] == ["First", "Second"]


def test_generation_keeps_missing_column_error_when_alternate_parse_fails(tmp_path):
    source = tmp_path / "reviews.csv"
    source.write_text("other;label\none;positive\ntwo;negative;extra\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Column 'review' not found in reviews.csv"):
        _prepare_tabular_inputs(source, "review")
