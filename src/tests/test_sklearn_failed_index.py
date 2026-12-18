# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
"""Failed and replaced rows are reported by the labels of the returned index."""

import pandas as pd
import pytest

from llm_feature_gen import LLMFeatureTransformer


class EchoFeatureProvider:
    """Echo the text as the value; give no answer for "fail". No network."""

    def text_features(self, texts, **kwargs):
        return [{} if text == "fail" else {"features": {"f": text}} for text in texts]


SCHEMA = {
    "proposed_features": [{
        "feature": "f",
        "description": "Echo the input text for an offline check.",
        "possible_values": ["a", "b"],
    }]
}


def _transform(X, use_batch):
    return LLMFeatureTransformer(
        provider=EchoFeatureProvider(),
        discovered_features=SCHEMA,
        use_batch=use_batch,
        show_progress=False,
        retry_delay=0,
        output_dir=None,
    ).fit_transform(X)


@pytest.mark.parametrize("use_batch", [True, False])
@pytest.mark.parametrize("input_kind", ["series", "dataframe"])
@pytest.mark.parametrize(
    "index",
    [
        # As after train_test_split: the labels are integers but not positions.
        pytest.param(pd.Index([2, 0, 1, 3]), id="shuffled-integer"),
        pytest.param(
            pd.MultiIndex.from_tuples(
                [("x", 9), ("x", 8), ("y", 7), ("y", 6)], names=["group", "id"]
            ),
            id="multiindex",
        ),
    ],
)
def test_failed_and_replaced_rows_are_given_by_index_label(use_batch, input_kind, index):
    X = pd.Series(["oops", "a", "fail", "b"], index=index, name="body")
    if input_kind == "dataframe":
        X = X.to_frame()

    result = _transform(X, use_batch)

    # Positions stay as before.
    assert result.attrs["failed_rows"] == [2]
    assert result.attrs["replaced_values"] == {0: {"f": "oops"}}
    # Labels select the same rows with .loc.
    assert result.attrs["failed_index"] == [index[2]]
    assert result.attrs["replaced_index"] == {index[0]: {"f": "oops"}}
    flagged = result.attrs["failed_index"] + list(result.attrs["replaced_index"])
    assert result.loc[flagged, "f"].tolist() == ["not given by LLM", "not given by LLM"]
    assert result.drop(index=flagged)["f"].tolist() == ["a", "b"]


@pytest.mark.parametrize("use_batch", [True, False])
def test_non_pandas_input_labels_equal_positions(use_batch):
    result = _transform(["oops", "a", "fail"], use_batch)

    assert result.attrs["failed_index"] == result.attrs["failed_rows"] == [2]
    assert result.attrs["replaced_index"] == result.attrs["replaced_values"] == {0: {"f": "oops"}}


def test_clean_run_has_empty_label_attrs():
    result = _transform(pd.Series(["a", "b"], index=[5, 4]), use_batch=True)

    assert result.attrs["failed_index"] == []
    assert result.attrs["replaced_index"] == {}
