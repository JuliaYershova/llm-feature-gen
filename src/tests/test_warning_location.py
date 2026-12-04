# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
"""Warnings must point to the caller's code, not to lines inside the package."""
from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from llm_feature_gen import BatchTextCache, LLMFeatureTransformer
from llm_feature_gen.batch import generate_features_batch
from llm_feature_gen.discover import discover_features_from_texts

SCHEMA = {"proposed_features": [{"feature": "topic", "description": "Test",
                                 "possible_values": ["known", "unknown"]}]}


class ProviderWithoutModel:
    """Fake provider without a model name, so caching is disabled with a warning."""

    def text_features(self, text_list, prompt=None, **kwargs):
        return [{"features": {"topic": "known"}} for _ in text_list]


def _record(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            call()
        except ValueError:
            pass
    return caught


def test_cache_warning_points_to_caller_when_using_transformer(tmp_path: Path):
    transformer = LLMFeatureTransformer(
        provider=ProviderWithoutModel(), discovered_features=SCHEMA,
        cache=BatchTextCache(tmp_path / "cache.json"), show_progress=False)

    caught = _record(lambda: transformer.fit_transform(pd.Series(["a", "b"])))

    messages = [w for w in caught if "caching is disabled" in str(w.message)]
    assert messages, "expected the caching warning"
    assert all(w.filename == __file__ for w in messages)


def test_cache_warning_points_to_caller_when_calling_batch_directly(tmp_path: Path):
    caught = _record(lambda: generate_features_batch(
        ["a"], [""], SCHEMA, provider=ProviderWithoutModel(),
        cache=BatchTextCache(tmp_path / "cache.json"), show_progress=False))

    messages = [w for w in caught if "caching is disabled" in str(w.message)]
    assert messages and all(w.filename == __file__ for w in messages)


def test_empty_text_warning_points_to_caller(tmp_path: Path):
    caught = _record(lambda: discover_features_from_texts(
        ["", "  "], provider=ProviderWithoutModel(), output_dir=tmp_path / "out"))

    messages = [w for w in caught if "empty or contains only whitespace" in str(w.message)]
    assert len(messages) == 2
    assert all(w.filename == __file__ for w in messages)
