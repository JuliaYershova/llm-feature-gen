"""Regression tests for duplicate and empty feature names in discovered schemas."""

from llm_feature_gen import LLMFeatureTransformer
from llm_feature_gen.batch import generate_features_batch
from llm_feature_gen.generate import _extract_feature_names


class _FakeProvider:
    def text_features(self, texts, **kwargs):
        return [{"features": {"tone": "positive"}} for _ in texts]


def test_extract_feature_names_deduplicates_and_skips_empty():
    schema = {
        "proposed_features": [
            {"feature": "tone", "possible_values": ["positive", "negative"]},
            {"feature": "tone", "possible_values": ["positive", "negative"]},
            {"feature": "", "possible_values": ["a", "b"]},
            {"feature": None},
            "",
            "length",
            "length",
        ]
    }
    assert _extract_feature_names(schema) == ["tone", "length"]


def test_generate_features_batch_deduplicates_columns():
    schema = {
        "proposed_features": [
            {"feature": "tone", "possible_values": ["positive", "negative"]},
            {"feature": "tone", "possible_values": ["positive", "negative"]},
            {"feature": "", "possible_values": ["a", "b"]},
        ]
    }
    df = generate_features_batch(
        texts=["Great service", "Bad service"],
        labels=["pos", "neg"],
        discovered_features=schema,
        provider=_FakeProvider(),
        show_progress=False,
    )
    assert list(df.columns) == ["File", "Class", "tone", "raw_llm_output"]
    assert df["tone"].tolist() == ["positive", "positive"]


def test_sklearn_transformer_matches_feature_names_out_with_duplicate_schema():
    schema = {
        "proposed_features": [
            {"feature": "tone", "possible_values": ["positive", "negative"]},
            {"feature": "tone", "possible_values": ["positive", "negative"]},
            {"feature": "", "possible_values": ["a", "b"]},
        ]
    }
    transformer = LLMFeatureTransformer(
        provider=_FakeProvider(),
        discovered_features=schema,
        show_progress=False,
    )
    result = transformer.fit_transform(["Great service", "Bad service"])

    assert transformer.get_feature_names_out().tolist() == ["tone"]
    assert list(result.columns) == ["tone"]
    assert result.shape == (2, 1)
