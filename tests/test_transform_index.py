import pandas as pd
from llm_feature_gen import LLMFeatureTransformer


class _FakeProvider:
    def text_features(self, texts, **kwargs):
        return [{"features": {"label": "ok"}} for _ in texts]


def test_transform_preserves_series_and_dataframe_index():
    schema = {
        "proposed_features": [
            {
                "feature": "label",
                "description": "Test feature",
                "possible_values": ["ok", "other"],
            }
        ]
    }
    transformer = LLMFeatureTransformer(
        provider=_FakeProvider(),
        discovered_features=schema,
        show_progress=False,
    )
    X_train = pd.Series(["a", "b"], index=[3, 1], name="text")
    transformer.fit(X_train)

    idx = [10, 42]
    out_series = transformer.transform(pd.Series(["x", "y"], index=idx, name="text"))
    pd.testing.assert_index_equal(out_series.index, pd.Index(idx))

    out_df = transformer.transform(pd.DataFrame({"text": ["x", "y"]}, index=idx))
    pd.testing.assert_index_equal(out_df.index, pd.Index(idx))
