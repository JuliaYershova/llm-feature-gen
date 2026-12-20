# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

import llm_feature_gen.sklearn as sklearn_mod
from llm_feature_gen.providers.openai_provider import OpenAIProvider
from llm_feature_gen.providers import openai_provider as openai_mod
from llm_feature_gen.sklearn import LLMFeatureTransformer
from llm_feature_gen import BatchTextCache
from llm_feature_gen.providers import LocalProvider


class FakeTextProvider:
    def __init__(self) -> None:
        self.calls = []

    def text_features(self, text_list, prompt=None, system_prompt=None, response_schema=None):
        self.calls.append(
            {
                "texts": list(text_list),
                "prompt": prompt,
                "system_prompt": system_prompt,
                "response_schema": response_schema,
            }
        )
        if prompt and "DISCOVERED_FEATURES_SPEC" in prompt:
            include_length = '"feature": "length"' in prompt
            responses = []
            for text in text_list:
                features = {"topic": "billing" if "invoice" in text else "access"}
                if include_length:
                    features["length"] = str(len(text))
                responses.append({"features": features})
            return responses
        return [{"proposed_features": [{"feature": "topic"}, {"feature": "length"}]}]


def test_llm_feature_transformer_discovers_and_transforms_texts(tmp_path):
    provider = FakeTextProvider()
    transformer = LLMFeatureTransformer(provider=provider, output_dir=tmp_path, min_features=2)

    result = transformer.fit_transform(["need invoice", "cannot log in"])

    assert list(result.columns) == ["topic", "length"]
    assert result.shape == (2, 2)
    assert result["topic"].tolist() == ["billing", "access"]
    assert transformer.get_feature_names_out().tolist() == ["topic", "length"]
    assert (tmp_path / "discovered_text_features.json").exists()


def test_llm_feature_transformer_discovers_with_multiclass_labels(tmp_path, monkeypatch):
    captured = {}

    def fake_discover_features_multiclass(**kwargs):
        captured.update(kwargs)
        return {"proposed_features": [{"feature": "topic"}]}

    monkeypatch.setattr(
        sklearn_mod,
        "discover_features_multiclass",
        fake_discover_features_multiclass,
    )

    transformer = LLMFeatureTransformer(
        provider=FakeTextProvider(),
        output_dir=tmp_path,
        min_features=3,
    )

    transformer.fit(
        ["refund needed", "cannot login", "invoice issue"],
        y=["billing", "access", "billing"],
    )

    assert captured["texts_or_file"] == ["refund needed", "cannot login", "invoice issue"]
    assert captured["classes"] == ["access", "billing"]
    assert captured["output_dir"] == tmp_path
    assert captured["output_filename"] == "discovered_text_features.json"
    assert captured["min_features"] == 3

    transformer = LLMFeatureTransformer(
        provider=FakeTextProvider(),
        classes=["spam", "ham"],
    )

    transformer.fit(["limited offer", "hello"], y=["ignored", "ignored"])

    assert captured["classes"] == ["spam", "ham"]


def test_llm_feature_transformer_supports_openai_structured_outputs(tmp_path, monkeypatch):
    discovery = {
        "proposed_features": [
            {
                "feature": "topic",
                "description": "Primary request topic",
                "possible_values": ["billing", "access"],
            }
        ]
    }
    responses = [discovery, {"topic": "billing"}, {"topic": "access"}]
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        content = json.dumps(responses.pop(0))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content, refusal=None))]
        )

    monkeypatch.setattr(openai_mod, "OpenAI", lambda api_key: object())
    provider = OpenAIProvider(
        api_key="test-key",
        default_deployment_name="gpt-test",
        max_retries=1,
        max_completion_tokens=256,
    )
    provider.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    transformer = LLMFeatureTransformer(
        provider=provider,
        output_dir=tmp_path,
        min_features=1,
        batch_size=2,
    )
    result = transformer.fit_transform(["need invoice", "cannot log in"])

    assert result.to_dict(orient="records") == [{"topic": "billing"}, {"topic": "access"}]
    assert calls[0]["response_format"]["json_schema"]["schema"]["required"] == ["proposed_features"]
    assert calls[1]["response_format"]["json_schema"]["schema"]["required"] == ["topic"]
    assert calls[2]["response_format"]["json_schema"]["schema"]["required"] == ["topic"]
    assert provider.usage_summary()["calls"] == 3


def test_llm_feature_transformer_forwards_openai_prompts(tmp_path):
    provider = FakeTextProvider()
    transformer = LLMFeatureTransformer(
        provider=provider,
        output_dir=tmp_path,
        min_features=2,
        discovery_prompt="Discover {min_features} features for {n_classes} groups:\n{class_list}",
        discovery_system_prompt="discovery instructions",
        generation_prompt="custom generation task",
        generation_system_prompt="generation instructions",
    )

    transformer.fit_transform(["need invoice"])

    assert provider.calls[0]["system_prompt"] == "discovery instructions"
    assert provider.calls[0]["prompt"].startswith("Discover 2 features for 2 groups")
    assert provider.calls[1]["system_prompt"] == "generation instructions"
    assert provider.calls[1]["prompt"].startswith("custom generation task")
    assert "DISCOVERED_FEATURES_SPEC" in provider.calls[1]["prompt"]
    assert transformer.get_params()["generation_prompt"] == "custom generation task"


def test_llm_feature_transformer_accepts_discovery_prompt_with_json_example(tmp_path):
    # Regression: a custom discovery prompt with a JSON output example used to
    # raise KeyError in fit(), because the template was filled with str.format.
    json_example = '{"proposed_features": [{"feature": "...", "possible_values": ["..."]}]}'
    provider = FakeTextProvider()
    transformer = LLMFeatureTransformer(
        provider=provider,
        output_dir=tmp_path,
        min_features=2,
        discovery_prompt=(
            "Propose {min_features} features for {n_classes} groups:\n{class_list}\n"
            "Return JSON like " + json_example
        ),
    )

    result = transformer.fit_transform(["need invoice", "cannot log in"], ["billing", "access"])

    discovery_prompt = provider.calls[0]["prompt"]
    assert discovery_prompt.startswith("Propose 2 features for 2 groups:\n  - access\n  - billing")
    assert discovery_prompt.endswith("Return JSON like " + json_example)
    assert result["topic"].tolist() == ["billing", "access"]


def test_llm_feature_transformer_keeps_discovery_prompt_without_placeholders(tmp_path):
    prompt = 'Propose features. Answer with {"proposed_features": []} filled in.'
    provider = FakeTextProvider()
    LLMFeatureTransformer(provider=provider, output_dir=tmp_path, discovery_prompt=prompt).fit(
        ["need invoice"]
    )

    assert provider.calls[0]["prompt"] == prompt


def test_llm_feature_transformer_uses_supplied_schema_and_dataframe_column():
    provider = FakeTextProvider()
    transformer = LLMFeatureTransformer(
        provider=provider,
        discovered_features={"proposed_features": [{"feature": "topic"}]},
        text_column="body",
    )

    result = transformer.fit_transform(pd.DataFrame({"body": ["need invoice"], "id": [1]}))

    assert result.to_dict(orient="records") == [{"topic": "billing"}]
    assert provider.calls[0]["texts"] == ["need invoice"]


def test_llm_feature_transformer_can_transform_without_batch_mode():
    provider = FakeTextProvider()
    transformer = LLMFeatureTransformer(
        provider=provider,
        discovered_features={"proposed_features": [{"feature": "topic"}]},
        use_batch=False,
    )

    result = transformer.fit_transform(["need invoice", "cannot log in"])

    assert result.to_dict(orient="records") == [{"topic": "billing"}, {"topic": "access"}]
    assert [call["texts"] for call in provider.calls] == [["need invoice"], ["cannot log in"]]


def test_llm_feature_transformer_without_batch_mode_handles_empty_responses():
    class EmptyResponseProvider:
        def text_features(self, text_list, prompt=None):
            return []

    with pytest.warns(RuntimeWarning, match="No text got a usable answer"):
        result = LLMFeatureTransformer(
            provider=EmptyResponseProvider(),
            discovered_features={"proposed_features": [{"feature": "topic"}]},
            use_batch=False,
        ).fit_transform(["need invoice"])

    assert result.to_dict(orient="records") == [{"topic": "not given by LLM"}]

@pytest.mark.parametrize("use_batch", [True, False])
def test_llm_feature_transformer_show_progress_false_hides_progress_bar(monkeypatch, use_batch):
    monkeypatch.setattr("llm_feature_gen.batch._tqdm", lambda *args, **kwargs: pytest.fail("progress bar created"))

    LLMFeatureTransformer(
        provider=FakeTextProvider(),
        discovered_features={"proposed_features": [{"feature": "topic"}]},
        use_batch=use_batch,
        show_progress=False,
    ).fit_transform(["need invoice"])

def test_llm_feature_transformer_loads_schema_path_and_uses_default_provider(tmp_path, monkeypatch):
    provider = FakeTextProvider()
    schema_path = tmp_path / "schema.json"
    schema_path.write_text(
        json.dumps({"proposed_features": [{"feature": "topic"}]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(sklearn_mod, "OpenAIProvider", lambda: provider)

    result = LLMFeatureTransformer(discovered_features=schema_path).fit_transform(["need invoice"])

    assert result.to_dict(orient="records") == [{"topic": "billing"}]
    assert provider.calls[0]["texts"] == ["need invoice"]


def test_llm_feature_transformer_accepts_discovery_file_loaded_with_json(tmp_path):
    # Discovery saves the schema as a list with one object; json.load returns that list.
    schema_path = tmp_path / "discovered_text_features.json"
    schema_path.write_text(
        json.dumps([{"proposed_features": [{"feature": "topic"}]}]),
        encoding="utf-8",
    )
    loaded = json.loads(schema_path.read_text(encoding="utf-8"))

    from_path = LLMFeatureTransformer(provider=FakeTextProvider(), discovered_features=schema_path)
    from_memory = LLMFeatureTransformer(provider=FakeTextProvider(), discovered_features=loaded)

    result = from_memory.fit_transform(["need invoice"])

    assert result.to_dict(orient="records") == [{"topic": "billing"}]
    assert from_memory.discovered_features_ == from_path.fit(["need invoice"]).discovered_features_


def test_llm_feature_transformer_accepts_common_single_column_inputs():
    schema = {"proposed_features": [{"feature": "topic"}]}

    assert LLMFeatureTransformer(
        provider=FakeTextProvider(),
        discovered_features=schema,
    ).fit_transform(pd.Series(["need invoice"])).to_dict(orient="records") == [{"topic": "billing"}]

    assert LLMFeatureTransformer(
        provider=FakeTextProvider(),
        discovered_features=schema,
    ).fit_transform(pd.DataFrame({"body": ["cannot log in"]})).to_dict(orient="records") == [{"topic": "access"}]

    assert LLMFeatureTransformer(
        provider=FakeTextProvider(),
        discovered_features=schema,
    ).fit_transform([["need invoice"]]).to_dict(orient="records") == [{"topic": "billing"}]


def test_llm_feature_transformer_validates_input_shape():
    transformer = LLMFeatureTransformer(
        provider=FakeTextProvider(),
        discovered_features={"proposed_features": [{"feature": "topic"}]},
    )

    with pytest.raises(ValueError, match="Column 'missing'"):
        LLMFeatureTransformer(
            provider=FakeTextProvider(),
            discovered_features={"proposed_features": [{"feature": "topic"}]},
            text_column="missing",
        ).fit(pd.DataFrame({"body": ["one"]}))

    with pytest.raises(ValueError, match="text_column"):
        transformer.fit(pd.DataFrame({"a": ["one"], "b": ["two"]}))

    with pytest.raises(ValueError, match="one or more text samples"):
        transformer.fit("only one scalar string")

    with pytest.raises(ValueError, match="1D sequence"):
        transformer.fit([["one", "two"]])

    with pytest.raises(sklearn_mod.NotFittedError, match="not fitted"):
        transformer.transform(["one"])

    with pytest.raises(sklearn_mod.NotFittedError, match="not fitted"):
        transformer.get_feature_names_out()

    with pytest.raises(ValueError, match="at least one feature name"):
        LLMFeatureTransformer(
            provider=FakeTextProvider(),
            discovered_features={"proposed_features": []},
        ).fit(["one"])


def test_llm_feature_transformer_works_in_sklearn_pipeline():
    pytest.importorskip("sklearn")
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    pipe = Pipeline(
        [
            (
                "llm",
                LLMFeatureTransformer(
                    provider=FakeTextProvider(),
                    discovered_features={"proposed_features": [{"feature": "topic"}]},
                ),
            ),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    result = pipe.fit_transform(["need invoice", "cannot log in"])

    assert result.shape == (2, 2)

class AlwaysRaisingProvider:
    def text_features(self, text_list, prompt=None, system_prompt=None, response_schema=None):
        raise RuntimeError("provider is down")


def _classifier_pipeline(on_error):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.tree import DecisionTreeClassifier

    return Pipeline(
        [
            (
                "llm",
                LLMFeatureTransformer(
                    provider=AlwaysRaisingProvider(),
                    discovered_features={"proposed_features": [{"feature": "topic"}]},
                    retry_delay=0,
                    show_progress=False,
                    on_error=on_error,
                ),
            ),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ("tree", DecisionTreeClassifier()),
        ]
    )


def test_a_pipeline_does_not_fit_when_every_request_fails_and_on_error_is_raise():
    pytest.importorskip("sklearn")
    from llm_feature_gen import GenerationError

    with pytest.raises(GenerationError) as error:
        _classifier_pipeline("raise").fit(["need invoice", "cannot log in"], ["billing", "access"])

    assert error.value.failed_rows == [0, 1]


def test_by_default_a_failed_transform_still_fills_but_says_so():
    pytest.importorskip("sklearn")

    pipeline = _classifier_pipeline("fill")
    with pytest.warns(RuntimeWarning, match="No text got a usable answer"):
        pipeline.fit(["need invoice", "cannot log in"], ["billing", "access"])

    with pytest.warns(RuntimeWarning):
        features = pipeline.named_steps["llm"].transform(["need invoice", "cannot log in"])
    assert features["topic"].tolist() == ["not given by LLM", "not given by LLM"]
    assert features.attrs["failed_rows"] == [0, 1]


def test_on_error_is_a_parameter_that_clone_keeps():
    pytest.importorskip("sklearn")
    from sklearn.base import clone

    assert LLMFeatureTransformer().on_error == "fill"
    assert clone(LLMFeatureTransformer(on_error="raise")).get_params()["on_error"] == "raise"


@pytest.mark.parametrize(
    "make_provider",
    [
        lambda: LocalProvider(default_text_model="any-model"),
        lambda: OpenAIProvider(api_key="test-key", default_deployment_name="any-model"),
    ],
)
def test_llm_feature_transformer_clone_shares_provider_and_cache(tmp_path, monkeypatch, make_provider):
    pytest.importorskip("sklearn")
    from sklearn.base import clone

    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    provider = make_provider()
    cache = BatchTextCache(cache_file=tmp_path / "cache.json")

    cloned = clone(LLMFeatureTransformer(provider=provider, cache=cache))

    assert cloned.provider is provider
    assert cloned.cache is cache


def test_llm_feature_transformer_works_with_cross_val_score(tmp_path):
    pytest.importorskip("sklearn")
    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    provider = LocalProvider(default_text_model="any-model")
    fake = FakeTextProvider()
    provider.text_features = fake.text_features
    pipe = make_pipeline(
        LLMFeatureTransformer(
            provider=provider,
            discovered_features={"proposed_features": [{"feature": "topic"}]},
            cache=BatchTextCache(cache_file=tmp_path / "cache.json"),
        ),
        OneHotEncoder(handle_unknown="ignore"),
        DummyClassifier(),
    )
    texts = ["need invoice", "cannot log in", "invoice again", "locked out"]

    scores = cross_val_score(pipe, texts, [1, 0, 1, 0], cv=2)

    assert len(scores) == 2
    assert sum(len(call["texts"]) for call in fake.calls) == len(texts)


def test_llm_feature_transformer_sklearn_contracts_and_pickling(monkeypatch):
    import pickle
    from types import SimpleNamespace
    from llm_feature_gen.providers import openai_provider as openai_mod
    from llm_feature_gen.providers.local_provider import LocalProvider as CurrentLocalProvider
    from llm_feature_gen.providers.openai_provider import OpenAIProvider as CurrentOpenAIProvider

    schema = {"proposed_features": [{"feature": "topic"}]}
    df = pd.DataFrame({"body": ["need invoice", "cannot log in"]})
    tr = LLMFeatureTransformer(provider=FakeTextProvider(), discovered_features=schema, text_column="body")
    tr.fit(df)
    assert list(tr.feature_names_in_) == ["body"]
    assert list(tr.get_feature_names_out(["body"])) == ["topic"]

    with pytest.raises(ValueError, match="does not match feature_names_in_"):
        tr.get_feature_names_out(["wrong_col"])

    with pytest.raises(ValueError, match="features as input"):
        tr.transform(pd.DataFrame({"body": ["ok"], "extra": ["x"]}))

    # Refitting on a 1D list clears feature_names_in_ and validates input_features length
    tr.fit(["need invoice"])
    assert not hasattr(tr, "feature_names_in_")
    assert list(tr.get_feature_names_out(["x0"])) == ["topic"]
    with pytest.raises(ValueError, match="expected 1"):
        tr.get_feature_names_out(["x0", "x1"])

    # In-memory discovery (output_dir=None) writes nothing to disk
    in_mem = LLMFeatureTransformer(provider=FakeTextProvider(), output_dir=None, min_features=1)
    in_mem.fit(["need invoice", "cannot log in"], y=["billing", "access"])
    assert in_mem.feature_names_ == ["topic", "length"]

    # Pickle round-trips for LocalProvider, OpenAIProvider (personal), and OpenAIProvider (Azure)
    lp_tr = LLMFeatureTransformer(
        provider=CurrentLocalProvider(default_text_model="any-model"),
        discovered_features=schema,
        output_dir=None,
    )
    lp_tr.fit(["hello"])
    restored_lp = pickle.loads(pickle.dumps(lp_tr))
    assert restored_lp.provider_.text_model == "any-model"
    assert restored_lp.provider_.client.base_url == lp_tr.provider_.client.base_url
    assert restored_lp.provider_.client.api_key == lp_tr.provider_.client.api_key

    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    op_tr = LLMFeatureTransformer(
        provider=CurrentOpenAIProvider(api_key="test-key", default_deployment_name="gpt-test"),
        discovered_features=schema,
        output_dir=None,
    )
    op_tr.fit(["hello"])
    restored_op = pickle.loads(pickle.dumps(op_tr))
    assert restored_op.provider_.default_model == "gpt-test"
    assert restored_op.provider_.client.api_key == "test-key"

    monkeypatch.setattr(openai_mod.openai, "AzureOpenAI", lambda **kwargs: SimpleNamespace(**kwargs))
    az_tr = LLMFeatureTransformer(
        provider=CurrentOpenAIProvider(
            api_key="az-key",
            api_version="2024-02-01",
            endpoint="https://example.openai.azure.com",
            default_deployment_name="az-deploy",
        ),
        discovered_features=schema,
        output_dir=None,
    )
    az_tr.fit(["hello"])
    restored_az = pickle.loads(pickle.dumps(az_tr))
    assert restored_az.provider_.is_azure is True
    assert restored_az.provider_.default_model == "az-deploy"


def test_llm_feature_transformer_records_only_string_column_names():
    schema = {"proposed_features": [{"feature": "topic"}]}
    transformer = LLMFeatureTransformer(provider=FakeTextProvider(), discovered_features=schema)

    transformer.fit(pd.DataFrame({"body": ["need invoice"]}))
    assert list(transformer.feature_names_in_) == ["body"]

    transformer.fit(pd.DataFrame({0: ["need invoice"]}))
    assert not hasattr(transformer, "feature_names_in_")


def test_llm_feature_transformer_classes_do_not_depend_on_row_order(monkeypatch):
    seen = []

    def fake_discover_features_multiclass(**kwargs):
        seen.append(kwargs["classes"])
        return {"proposed_features": [{"feature": "topic"}]}

    monkeypatch.setattr(sklearn_mod, "discover_features_multiclass", fake_discover_features_multiclass)
    texts = ["refund needed", "cannot login", "invoice issue"]
    labels = ["billing", "access", "billing"]

    LLMFeatureTransformer(provider=FakeTextProvider()).fit(texts, y=labels)
    LLMFeatureTransformer(provider=FakeTextProvider()).fit(texts[::-1], y=labels[::-1])

    assert seen == [["access", "billing"], ["access", "billing"]]


@pytest.mark.parametrize("missing_label", [None, float("nan"), pd.NA])
def test_llm_feature_transformer_leaves_missing_labels_out_of_class_names(monkeypatch, missing_label):
    seen = []

    def fake_discover_features_multiclass(**kwargs):
        seen.append(kwargs)
        return {"proposed_features": [{"feature": "topic"}]}

    monkeypatch.setattr(sklearn_mod, "discover_features_multiclass", fake_discover_features_multiclass)
    texts = ["refund needed", "cannot login", "not labelled yet"]

    LLMFeatureTransformer(provider=FakeTextProvider()).fit(texts, y=["billing", "access", missing_label])
    LLMFeatureTransformer(provider=FakeTextProvider()).fit(
        texts, y=pd.Series(["billing", "access", missing_label], dtype=object)
    )
    LLMFeatureTransformer(provider=FakeTextProvider()).fit(texts, y=[missing_label] * 3)

    assert [call["classes"] for call in seen] == [
        ["access", "billing"],
        ["access", "billing"],
        ["category_1", "category_2"],
    ]
    assert all(call["texts_or_file"] == texts for call in seen)


def test_llm_feature_transformer_declares_sklearn_tags():
    pytest.importorskip("sklearn", minversion="1.6")
    from sklearn.utils import get_tags

    tags = get_tags(LLMFeatureTransformer())

    assert tags.input_tags.string is True
    assert tags.input_tags.sparse is False
    assert tags.requires_fit is True


def test_llm_feature_transformer_works_with_cross_val_score_in_parallel_workers():
    pytest.importorskip("sklearn")
    from sklearn.dummy import DummyClassifier
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder

    provider = LocalProvider(default_text_model="any-model")
    provider.text_features = FakeTextProvider().text_features
    pipe = make_pipeline(
        LLMFeatureTransformer(
            provider=provider,
            discovered_features={"proposed_features": [{"feature": "topic"}]},
            output_dir=None,
            show_progress=False,
        ),
        OneHotEncoder(handle_unknown="ignore"),
        DummyClassifier(),
    )
    texts = ["need invoice", "cannot log in", "invoice again", "locked out"]

    scores = cross_val_score(pipe, texts, [1, 0, 1, 0], cv=2, n_jobs=2)

    assert len(scores) == 2
