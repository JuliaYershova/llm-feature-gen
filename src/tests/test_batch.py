# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import llm_feature_gen.batch as batch_mod


class FakeBatchProvider:
    model = "fake-model"
    def __init__(self, fail_first: bool = False) -> None:
        self.calls = []
        self.fail_first = fail_first

    def text_features(self, text_list, prompt=None, response_schema=None):
        self.calls.append({"texts": list(text_list), "prompt": prompt, "response_schema": response_schema})
        if self.fail_first:
            self.fail_first = False
            raise RuntimeError("temporary failure")

        return [
            {"features": {"topic": f"value-{index}", "length": str(len(text))}}
            for index, text in enumerate(text_list)
        ]


class AlwaysFailProvider:
    def __init__(self) -> None:
        self.calls = []

    def text_features(self, text_list, prompt=None, response_schema=None):
        self.calls.append({"texts": list(text_list), "prompt": prompt, "response_schema": response_schema})
        raise RuntimeError("permanent failure")


class CountingCache(batch_mod.BatchTextCache):
    def __init__(self, cache_file: Path) -> None:
        self.save_calls = 0
        super().__init__(cache_file)

    def save(self) -> None:
        self.save_calls += 1
        super().save()


def discovered_features():
    return {"proposed_features": [{"feature": "topic"}, {"feature": "length"}]}


def generation_cache_hash(provider, schema, system_prompt=None):
    prompt = batch_mod._build_prompt_for_generation(batch_mod.text_generation_prompt, schema)
    return batch_mod._generation_cache_hash(provider, prompt, system_prompt)


def test_batch_cache_round_trip_and_clear(tmp_path: Path):
    cache_file = tmp_path / "cache.json"
    cache = batch_mod.BatchTextCache(cache_file)
    cache.set("hello", "schema", {"topic": "greeting"})

    reloaded = batch_mod.BatchTextCache(cache_file)
    assert reloaded.get("hello", "schema") == {"topic": "greeting"}
    assert reloaded.get("other", "schema") is None
    assert len(reloaded) == 1

    reloaded.delete("hello", "schema")
    assert reloaded.get("hello", "schema") is None
    assert json.loads(cache_file.read_text(encoding="utf-8")) == {}

    reloaded.clear()
    assert len(reloaded) == 0
    assert not cache_file.exists()


def test_batch_cache_handles_invalid_json_and_deferred_persistence(tmp_path: Path):
    cache_file = tmp_path / "cache.json"
    cache_file.write_text("{not-json", encoding="utf-8")

    cache = batch_mod.BatchTextCache(cache_file)
    assert len(cache) == 0

    cache.set("hello", "schema", {"topic": "deferred"}, persist=False)
    assert cache_file.read_text(encoding="utf-8") == "{not-json"

    cache.save()
    assert json.loads(cache_file.read_text(encoding="utf-8"))

    cache.clear()
    cache.clear()
    assert len(cache) == 0


def test_normalise_provider_response_variants():
    assert batch_mod._normalise_provider_response({"features": '{"topic": "parsed"}'}) == {"topic": "parsed"}
    assert batch_mod._normalise_provider_response({"features": "not json"}) == {}
    assert batch_mod._normalise_provider_response({"features": ["not", "dict"]}) == {}
    assert batch_mod._normalise_provider_response(["not", "dict"]) == {}
    assert batch_mod._normalise_provider_response({"topic": "flat"}) == {"topic": "flat"}

class _WritesDuringSave(dict):
    """A cached value whose serialization lets another clone write to the shared store."""

    def __init__(self, cache):
        super().__init__(v=1)
        self.cache = cache

    def items(self):
        self.cache._store["other_clone"] = {"v": 2}
        return super().items()


def test_batch_cache_save_tolerates_writes_from_shared_clones(tmp_path: Path):
    cache = batch_mod.BatchTextCache(tmp_path / "cache.json")
    cache._store["mine"] = _WritesDuringSave(cache)

    cache.save()

    assert json.loads(cache.cache_file.read_text(encoding="utf-8"))["mine"] == {"v": 1}


def test_generate_features_batch_batches_provider_calls_and_saves_cache_once_per_batch(tmp_path: Path):
    provider = FakeBatchProvider()
    cache = CountingCache(tmp_path / "cache.json")
    output_csv = tmp_path / "features.csv"

    df = batch_mod.generate_features_batch(
        texts=["alpha", "beta", "gamma"],
        labels=["A", "B", "C"],
        discovered_features=discovered_features(),
        provider=provider,
        batch_size=2,
        output_csv=output_csv,
        cache=cache,
    )

    assert [call["texts"] for call in provider.calls] == [["alpha", "beta"], ["gamma"]]
    assert cache.save_calls == 2
    assert output_csv.exists()
    assert list(df["File"]) == ["text_0", "text_1", "text_2"]
    assert list(df["Class"]) == ["A", "B", "C"]
    assert list(df["topic"]) == ["value-0", "value-1", "value-0"]
    assert pd.read_csv(output_csv).shape[0] == 3


def test_generate_features_batch_uses_schema_for_schema_provider(tmp_path: Path):
    class StrictBatchProvider:
        supports_response_schema = True

        def __init__(self):
            self.calls = []

        def text_features(self, text_list, prompt=None, response_schema=None):
            self.calls.append({"texts": list(text_list), "prompt": prompt, "response_schema": response_schema})
            return [
                {"topic": "value", "length": str(len(text))}
                for text in text_list
            ]

    provider = StrictBatchProvider()
    schema = {
        "proposed_features": [
            {"feature": "topic", "possible_values": ["value"]},
            {"feature": "length"},
        ]
    }
    df = batch_mod.generate_features_batch(
        texts=["alpha"],
        labels=["A"],
        discovered_features=schema,
        provider=provider,
    )

    assert provider.calls[0]["response_schema"]["required"] == ["topic", "length"]
    assert batch_mod.MISSING_FEATURE_VALUE in provider.calls[0]["response_schema"]["properties"]["topic"]["enum"]
    assert list(df["topic"]) == ["value"]


def test_generate_features_batch_forwards_system_prompt_and_scopes_cache(tmp_path: Path):
    class ConfiguredProvider:
        supports_response_schema = True

        def __init__(self, model):
            self.default_model = model
            self.temperature = 0.0
            self.max_completion_tokens = 128
            self.reasoning_effort = "low"
            self.calls = []

        def text_features(self, text_list, prompt=None, system_prompt=None, response_schema=None):
            self.calls.append(
                {
                    "prompt": prompt,
                    "system_prompt": system_prompt,
                    "response_schema": response_schema,
                }
            )
            return [{"topic": "value", "length": str(len(text))} for text in text_list]

    schema = discovered_features()
    provider = ConfiguredProvider("model-a")
    cache = batch_mod.BatchTextCache(tmp_path / "cache.json")
    df = batch_mod.generate_features_batch(
        texts=["alpha"],
        labels=["A"],
        discovered_features=schema,
        provider=provider,
        cache=cache,
        system_prompt="generation instructions",
        prompt="custom generation task",
    )

    assert list(df["topic"]) == ["value"]
    assert provider.calls[0]["system_prompt"] == "generation instructions"
    assert provider.calls[0]["prompt"].startswith("custom generation task")
    assert "DISCOVERED_FEATURES_SPEC" in provider.calls[0]["prompt"]
    assert provider.calls[0]["response_schema"]["required"] == ["topic", "length"]
    second_provider = ConfiguredProvider("model-b")
    batch_mod.generate_features_batch(
        texts=["alpha"],
        labels=["A"],
        discovered_features=schema,
        provider=second_provider,
        cache=cache,
        system_prompt="generation instructions",
        prompt="custom generation task",
    )
    assert len(second_provider.calls) == 1


def test_generate_features_batch_rejects_invalid_schema_provider_response(tmp_path: Path):
    class BadStrictBatchProvider:
        supports_response_schema = True

        def text_features(self, text_list, prompt=None, response_schema=None):
            return [{"topic": "value", "extra": "bad"}]

    with pytest.warns(RuntimeWarning, match="No text got a usable answer"):
        df = batch_mod.generate_features_batch(
            texts=["alpha"],
            labels=["A"],
            discovered_features=discovered_features(),
            provider=BadStrictBatchProvider(),
        )

    assert list(df["topic"]) == ["not given by LLM"]
    assert list(df["length"]) == ["not given by LLM"]


def test_generate_features_batch_rejects_invalid_response_without_schema_support(tmp_path: Path):
    class DiscoveryShapedBatchProvider:
        def __init__(self):
            self.received_schemas = []

        def text_features(self, text_list, prompt=None, response_schema=None):
            self.received_schemas.append(response_schema)
            return [{"features": {"proposed_features": [{"feature": "topic"}]}}]

    provider = DiscoveryShapedBatchProvider()
    with pytest.warns(RuntimeWarning, match="No text got a usable answer"):
        df = batch_mod.generate_features_batch(
            texts=["alpha"],
            labels=["A"],
            discovered_features=discovered_features(),
            provider=provider,
        )

    assert provider.received_schemas == [None, None]
    assert list(df["topic"]) == ["not given by LLM"]
    assert list(df["length"]) == ["not given by LLM"]


def test_generate_features_batch_normalizes_inapplicable_enum_without_retry(tmp_path: Path):
    class LocalProvider:
        def __init__(self):
            self.calls = 0

        def text_features(self, text_list, prompt=None):
            self.calls += 1
            return [{"topic": "not_applicable", "length": "5"}]

    provider = LocalProvider()
    df = batch_mod.generate_features_batch(
        texts=["alpha"],
        labels=["A"],
        discovered_features={"proposed_features": [
            {"feature": "topic", "possible_values": ["business", "personal"]},
            {"feature": "length"},
        ]},
        provider=provider,
    )

    assert provider.calls == 1
    assert df["topic"].tolist() == [batch_mod.MISSING_FEATURE_VALUE]


def test_generate_features_batch_loads_schema_from_path_and_uses_default_provider(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    discovered_path = tmp_path / "discovered.json"
    discovered_path.write_text(json.dumps(discovered_features()), encoding="utf-8")
    provider = FakeBatchProvider()
    monkeypatch.setattr(batch_mod, "OpenAIProvider", lambda: provider)
    monkeypatch.setattr(batch_mod, "_tqdm", None)

    df = batch_mod.generate_features_batch(
        texts=["alpha"],
        labels=["A"],
        discovered_features=discovered_path,
    )

    assert provider.calls[0]["texts"] == ["alpha"]
    assert list(df["topic"]) == ["value-0"]


def test_generate_features_batch_reuses_cached_results_and_skips_provider(tmp_path: Path):
    cache = batch_mod.BatchTextCache(tmp_path / "cache.json")
    schema = discovered_features()
    provider = FakeBatchProvider()
    features_hash = generation_cache_hash(provider, schema)
    cache.set("alpha", features_hash, {"topic": "cached", "length": "5"})

    df = batch_mod.generate_features_batch(
        texts=["alpha"],
        labels=["A"],
        discovered_features=schema,
        provider=provider,
        batch_size=10,
        cache=cache,
    )

    assert provider.calls == []
    assert list(df["topic"]) == ["cached"]
    assert list(df["length"]) == ["5"]
    assert df["raw_llm_output"].tolist() == ["null"]
    assert df.attrs["legacy_cache_rows"] == [0]


def test_batch_raw_output_survives_validation_and_cache_reload(tmp_path: Path):
    replies = [
        {"features": {"topic": "business"}, "note": "é"},
        {"features": '{"topic": "business"}'},
        {"features": {"topic": "weather"}},
    ]

    class Provider:
        model = "fake-model"

        def __init__(self):
            self.calls = []

        def text_features(self, texts, **kwargs):
            self.calls.append(list(texts))
            return [replies[int(text)] for text in texts]

    provider = Provider()
    schema = {"proposed_features": [{"feature": "topic", "possible_values": ["business"]}]}
    output = tmp_path / "output.csv"
    for texts in (["0", "1", "2"], ["2", "1", "0"]):
        df = batch_mod.generate_features_batch(
            texts, ["news"] * 3, schema, provider=provider,
            cache=batch_mod.BatchTextCache(tmp_path / "cache.json"),
            output_csv=output, show_progress=False,
        )
        expected = [replies[int(text)] for text in texts]
        assert df["raw_llm_output"].map(json.loads).tolist() == expected
        assert pd.read_csv(output)["raw_llm_output"].map(json.loads).tolist() == expected
        assert df.loc[texts.index("2"), "topic"] == batch_mod.MISSING_FEATURE_VALUE
        assert df.attrs["replaced_values"] == {texts.index("2"): {"topic": "weather"}}
        assert df.attrs["legacy_cache_rows"] == []

    assert provider.calls == [["0", "1", "2"], ["2"]]


def test_batch_raw_output_keeps_last_reply_when_validation_fails():
    class Provider:
        def text_features(self, texts, **kwargs):
            if len(texts) == 3:
                return [{"topic": "incomplete"}] * 3
            if texts == ["alpha"]:
                raise RuntimeError("retry unavailable")
            if texts == ["gamma"]:
                return [{"topic": object(), "length": "5"}]
            return [{"features": {"topic": 42, "length": "4"}}]

    with pytest.warns(RuntimeWarning, match="No text got a usable answer"):
        df = batch_mod.generate_features_batch(
            ["alpha", "beta", "gamma"], ["A", "B", "C"], discovered_features(),
            provider=Provider(), show_progress=False,
        )
    assert df.attrs["failed_rows"] == [0, 1, 2]
    assert df["raw_llm_output"].map(json.loads).tolist() == [
        {"topic": "incomplete"}, {"features": {"topic": 42, "length": "4"}}, None,
    ]


def test_generate_features_batch_fully_cached_run_is_quiet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
    caplog: pytest.LogCaptureFixture,
):
    cache = batch_mod.BatchTextCache(tmp_path / "cache.json")
    provider = FakeBatchProvider()
    cache.set("alpha", generation_cache_hash(provider, discovered_features()), {"topic": "cached", "length": "5"})
    monkeypatch.setattr(batch_mod, "_tqdm", lambda *args, **kwargs: pytest.fail("progress bar created"))

    with caplog.at_level("INFO", logger="llm_feature_gen.batch"):
        batch_mod.generate_features_batch(
            texts=["alpha"],
            labels=["A"],
            discovered_features=discovered_features(),
            provider=provider,
            cache=cache,
            output_csv=tmp_path / "out.csv",
        )

    assert capsys.readouterr().out == ""
    assert "Cache hits: 1 / 1" in caplog.text
    assert "Saved batch results" in caplog.text


def test_generate_features_batch_show_progress_false_and_retry_warning(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    monkeypatch.setattr(batch_mod, "_tqdm", lambda *args, **kwargs: pytest.fail("progress bar created"))

    with caplog.at_level("WARNING", logger="llm_feature_gen.batch"):
        batch_mod.generate_features_batch(
            texts=["alpha"],
            labels=["A"],
            discovered_features=discovered_features(),
            provider=FakeBatchProvider(fail_first=True),
            retry_delay=0,
            show_progress=False,
        )

    assert "retrying" in caplog.text


def test_generate_features_batch_fully_cached_run_does_not_rewrite_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_file = tmp_path / "cache.json"
    provider = FakeBatchProvider()
    schema = discovered_features()
    batch_mod.BatchTextCache(cache_file).set(
        "alpha", generation_cache_hash(provider, schema), {"topic": "cached", "length": "5"}
    )
    content_before = cache_file.read_text(encoding="utf-8")
    cache = batch_mod.BatchTextCache(cache_file)
    # A read-only cache file must still serve a run whose answers are all cached.
    monkeypatch.setattr(cache, "save", lambda: pytest.fail("fully cached run rewrote the cache file"))

    df = batch_mod.generate_features_batch(
        texts=["alpha"],
        labels=["A"],
        discovered_features=schema,
        provider=provider,
        cache=cache,
    )

    assert provider.calls == []
    assert df["topic"].tolist() == ["cached"]
    assert cache_file.read_text(encoding="utf-8") == content_before


class BusinessProvider:
    model = "fake-model"

    def __init__(self) -> None:
        self.calls = []

    def text_features(self, text_list, prompt=None, response_schema=None):
        self.calls.append(list(text_list))
        return [{"features": {"topic": "business"}} for _ in text_list]


class RecoveringProvider:
    """Answers outside the allowed list at first, and correctly once it has recovered."""

    model = "fake-model"

    def __init__(self) -> None:
        self.calls = 0

    def text_features(self, text_list, prompt=None, response_schema=None):
        value = "not_applicable" if self.calls == 0 else "business"
        self.calls += 1
        return [{"features": {"topic": value}} for _ in text_list]


def test_generate_features_batch_asks_again_when_the_cache_holds_a_value_outside_the_allowed_list(tmp_path: Path):
    schema = {"proposed_features": [{"feature": "topic", "possible_values": ["business"]}]}
    cache = batch_mod.BatchTextCache(tmp_path / "cache.json")
    provider = BusinessProvider()
    features_hash = generation_cache_hash(provider, schema)
    cache.set("alpha", features_hash, {"topic": "not_applicable"})

    df = batch_mod.generate_features_batch(
        texts=["alpha"],
        labels=["A"],
        discovered_features=schema,
        provider=provider,
        cache=cache,
        show_progress=False,
    )

    assert provider.calls == [["alpha"]]
    assert df["topic"].tolist() == ["business"]
    assert cache.get("alpha", features_hash) == {"topic": "business"}


def test_generate_features_batch_ignores_cache_entries_written_before_the_error_policy(tmp_path: Path):
    schema = {"proposed_features": [{"feature": "topic", "possible_values": ["business"]}]}
    provider = BusinessProvider()
    prompt = batch_mod._build_prompt_for_generation(batch_mod.text_generation_prompt, schema)
    # The key an older version used, before the cache format was versioned.
    old_hash = batch_mod.BatchTextCache._hash(json.dumps({
        "prompt": prompt,
        "system_prompt": None,
        "provider": batch_mod._provider_identity(provider),
    }, sort_keys=True, default=str))
    assert old_hash != generation_cache_hash(provider, schema)
    cache_file = tmp_path / "cache.json"
    # What an older version saved for an out-of-list answer.
    batch_mod.BatchTextCache(cache_file).set("alpha", old_hash, {"topic": batch_mod.MISSING_FEATURE_VALUE})
    cache = batch_mod.BatchTextCache(cache_file)

    df = batch_mod.generate_features_batch(
        texts=["alpha"],
        labels=["A"],
        discovered_features=schema,
        provider=provider,
        cache=cache,
        show_progress=False,
    )

    assert provider.calls == [["alpha"]]
    assert df["topic"].tolist() == ["business"]
    assert cache.get("alpha", generation_cache_hash(provider, schema)) == {"topic": "business"}


def test_generate_features_batch_keeps_a_listed_missing_value_cached(tmp_path: Path):
    schema = {
        "proposed_features": [
            {"feature": "topic", "possible_values": ["business", batch_mod.MISSING_FEATURE_VALUE]}
        ]
    }
    cache = batch_mod.BatchTextCache(tmp_path / "cache.json")

    class MissingProvider:
        model = "fake-model"
        calls = 0

        def text_features(self, text_list, prompt=None, response_schema=None):
            self.calls += 1
            return [{"features": {"topic": batch_mod.MISSING_FEATURE_VALUE}} for _ in text_list]

    provider = MissingProvider()
    for _ in range(2):
        df = batch_mod.generate_features_batch(
            texts=["alpha"], labels=["A"], discovered_features=schema,
            provider=provider, cache=cache, show_progress=False,
        )
        assert df["topic"].tolist() == [batch_mod.MISSING_FEATURE_VALUE]

    assert provider.calls == 1


def test_generate_features_batch_does_not_cache_a_repaired_answer_so_a_recovered_provider_is_asked_again(
    tmp_path: Path,
):
    schema = {"proposed_features": [{"feature": "topic", "possible_values": ["business"]}]}
    cache = batch_mod.BatchTextCache(tmp_path / "cache.json")
    provider = RecoveringProvider()
    features_hash = generation_cache_hash(provider, schema)

    def run():
        return batch_mod.generate_features_batch(
            texts=["alpha"],
            labels=["A"],
            discovered_features=schema,
            provider=provider,
            cache=cache,
            show_progress=False,
        )

    assert run()["topic"].tolist() == [batch_mod.MISSING_FEATURE_VALUE]
    assert cache.get("alpha", features_hash) is None

    assert run()["topic"].tolist() == ["business"]
    assert cache.get("alpha", features_hash) == {"topic": "business"}

    assert run()["topic"].tolist() == ["business"]
    assert provider.calls == 2


def test_generate_features_batch_retries_invalid_responses_without_caching_failures(tmp_path: Path):
    class InvalidThenValidProvider:
        model = "fake-model"
        def __init__(self):
            self.calls = 0

        def text_features(self, text_list, prompt=None, response_schema=None):
            self.calls += 1
            if self.calls == 1:
                return [{"topic": "bad"}]
            return [{"topic": "good", "length": "5"}]

    schema = discovered_features()
    cache = batch_mod.BatchTextCache(tmp_path / "cache.json")
    provider = InvalidThenValidProvider()
    df = batch_mod.generate_features_batch(
        texts=["alpha"],
        labels=["A"],
        discovered_features=schema,
        provider=provider,
        cache=cache,
    )

    assert provider.calls == 2
    assert list(df["topic"]) == ["good"]
    features_hash = generation_cache_hash(provider, schema)
    assert cache.get("alpha", features_hash) == {"topic": "good", "length": "5"}


def test_generate_features_batch_replaces_invalid_cached_results(tmp_path: Path):
    schema = discovered_features()
    cache = batch_mod.BatchTextCache(tmp_path / "cache.json")
    provider = FakeBatchProvider()
    features_hash = generation_cache_hash(provider, schema)
    cache.set("alpha", features_hash, {"topic": "stale"})
    df = batch_mod.generate_features_batch(
        texts=["alpha"],
        labels=["A"],
        discovered_features=schema,
        provider=provider,
        cache=cache,
    )

    assert len(provider.calls) == 1
    assert list(df["topic"]) == ["value-0"]
    assert cache.get("alpha", features_hash) == {"topic": "value-0", "length": "5"}


def test_generate_features_batch_validates_inputs_and_retries_once(tmp_path: Path):
    with pytest.raises(ValueError, match="same length"):
        batch_mod.generate_features_batch(
            texts=["alpha"],
            labels=[],
            discovered_features=discovered_features(),
            provider=FakeBatchProvider(),
        )

    with pytest.raises(ValueError, match="batch_size"):
        batch_mod.generate_features_batch(
            texts=["alpha"],
            labels=["A"],
            discovered_features=discovered_features(),
            provider=FakeBatchProvider(),
            batch_size=0,
        )

    with pytest.raises(ValueError, match="No feature names"):
        batch_mod.generate_features_batch(
            texts=["alpha"],
            labels=["A"],
            discovered_features={"proposed_features": []},
            provider=FakeBatchProvider(),
        )

    provider = FakeBatchProvider(fail_first=True)
    df = batch_mod.generate_features_batch(
        texts=["alpha"],
        labels=["A"],
        discovered_features=discovered_features(),
        provider=provider,
        retry_delay=0,
    )
    assert len(provider.calls) == 2
    assert list(df["topic"]) == ["value-0"]


def test_generate_features_batch_handles_second_retry_failure_and_short_response_list(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    failing_provider = AlwaysFailProvider()
    with pytest.warns(RuntimeWarning, match="No text got a usable answer"):
        df = batch_mod.generate_features_batch(
            texts=["alpha"],
            labels=["A"],
            discovered_features=discovered_features(),
            provider=failing_provider,
            retry_delay=0,
        )

    assert len(failing_provider.calls) == 2
    assert df["raw_llm_output"].tolist() == ["null"]
    assert list(df["topic"]) == ["not given by LLM"]

    class ShortResponseProvider:
        def text_features(self, text_list, prompt=None):
            return [{"features": {"topic": "only-first", "length": "5"}}]

    seen = {}

    def fake_tqdm(values, desc=None, unit=None, total=None):
        seen.update({"values": values, "desc": desc, "unit": unit, "total": total})
        return values

    monkeypatch.setattr(batch_mod, "_tqdm", fake_tqdm)
    df = batch_mod.generate_features_batch(
        texts=["alpha", "beta"],
        labels=["A", "B"],
        discovered_features=discovered_features(),
        provider=ShortResponseProvider(),
        batch_size=2,
    )

    assert seen == {"values": [0], "desc": "Batch generation", "unit": "batch", "total": 1}
    assert list(df["topic"]) == ["only-first", "only-first"]


def test_generate_features_batch_does_not_attach_answers_to_texts_by_position_when_the_count_differs():
    class DroppedAnswerProvider:
        """Answers each text on its own correctly, but a two-text batch loses its first answer."""

        def __init__(self):
            self.calls = []

        def text_features(self, text_list, prompt=None, response_schema=None):
            self.calls.append(list(text_list))
            answers = [{"features": {"topic": f"topic-{text}", "length": str(len(text))}} for text in text_list]
            return answers[1:] if len(text_list) == 2 else answers

    provider = DroppedAnswerProvider()
    df = batch_mod.generate_features_batch(
        texts=["alpha", "beta"],
        labels=["A", "B"],
        discovered_features=discovered_features(),
        provider=provider,
        batch_size=2,
        retry_delay=0,
        show_progress=False,
    )

    assert provider.calls == [["alpha", "beta"], ["alpha"], ["beta"]]
    assert df["topic"].tolist() == ["topic-alpha", "topic-beta"]
    assert df["raw_llm_output"].map(json.loads).tolist() == [
        {"features": {"topic": "topic-alpha", "length": "5"}},
        {"features": {"topic": "topic-beta", "length": "4"}},
    ]


class FailsOnBetaProvider:
    """Answers every text except "beta", which it always fails on."""

    model = "fake-model"

    def text_features(self, text_list, prompt=None, response_schema=None):
        if "beta" in text_list:
            raise RuntimeError("cannot read beta")
        return [{"features": {"topic": f"topic-{text}", "length": str(len(text))}} for text in text_list]


def test_generate_features_batch_reports_failed_rows_and_replaced_values(tmp_path: Path):
    schema = {"proposed_features": [{"feature": "topic", "possible_values": ["business"]}]}
    df = batch_mod.generate_features_batch(
        texts=["alpha"],
        labels=["A"],
        discovered_features=schema,
        provider=RecoveringProvider(),
        retry_delay=0,
        show_progress=False,
    )
    assert df.attrs["failed_rows"] == []
    assert df.attrs["replaced_values"] == {0: {"topic": "not_applicable"}}

    df = batch_mod.generate_features_batch(
        texts=["alpha", "beta"],
        labels=["A", "B"],
        discovered_features=discovered_features(),
        provider=FailsOnBetaProvider(),
        batch_size=1,
        retry_delay=0,
        show_progress=False,
    )
    assert df["topic"].tolist() == ["topic-alpha", batch_mod.MISSING_FEATURE_VALUE]
    assert df.attrs["failed_rows"] == [1]
    assert df.attrs["replaced_values"] == {}


def test_generate_features_batch_raise_policy_names_the_texts_without_a_usable_answer(tmp_path: Path):
    output = tmp_path / "features.csv"
    with pytest.raises(batch_mod.GenerationError) as error:
        batch_mod.generate_features_batch(
            texts=["alpha", "beta", "gamma"],
            labels=["A", "B", "C"],
            discovered_features=discovered_features(),
            provider=FailsOnBetaProvider(),
            batch_size=1,
            retry_delay=0,
            show_progress=False,
            on_error="raise",
            output_csv=output,
        )

    assert error.value.failed_rows == [1]
    assert error.value.replaced_values == {}
    assert "1 of 3 texts" in str(error.value)
    assert not output.exists()


def test_generate_features_batch_raise_policy_also_stops_on_values_outside_the_allowed_list(tmp_path: Path):
    schema = {"proposed_features": [{"feature": "topic", "possible_values": ["business"]}]}
    with pytest.raises(batch_mod.GenerationError) as error:
        batch_mod.generate_features_batch(
            texts=["alpha"],
            labels=["A"],
            discovered_features=schema,
            provider=RecoveringProvider(),
            show_progress=False,
            on_error="raise",
        )

    assert error.value.failed_rows == []
    assert error.value.replaced_values == {0: {"topic": "not_applicable"}}


def test_generate_features_batch_raise_policy_keeps_valid_answers_in_the_cache(tmp_path: Path):
    cache = batch_mod.BatchTextCache(tmp_path / "cache.json")
    provider = FailsOnBetaProvider()
    features_hash = generation_cache_hash(provider, discovered_features())

    with pytest.raises(batch_mod.GenerationError):
        batch_mod.generate_features_batch(
            texts=["alpha", "beta"],
            labels=["A", "B"],
            discovered_features=discovered_features(),
            provider=provider,
            batch_size=1,
            retry_delay=0,
            cache=cache,
            show_progress=False,
            on_error="raise",
        )

    assert cache.get("alpha", features_hash) == {"topic": "topic-alpha", "length": "5"}
    assert cache.get("beta", features_hash) is None


def test_generate_features_batch_warns_when_no_text_got_an_answer_and_fill_is_kept():
    with pytest.warns(RuntimeWarning, match="No text got a usable answer"):
        df = batch_mod.generate_features_batch(
            texts=["alpha", "beta"],
            labels=["A", "B"],
            discovered_features=discovered_features(),
            provider=AlwaysFailProvider(),
            retry_delay=0,
            show_progress=False,
        )

    assert df["topic"].tolist() == [batch_mod.MISSING_FEATURE_VALUE] * 2
    assert df.attrs["failed_rows"] == [0, 1]


def test_generate_features_batch_rejects_an_unknown_error_policy():
    with pytest.raises(ValueError, match="on_error"):
        batch_mod.generate_features_batch(
            texts=["alpha"],
            labels=["A"],
            discovered_features=discovered_features(),
            provider=FakeBatchProvider(),
            on_error="ignore",
        )


def test_generate_features_from_texts_cached_writes_per_class_and_merged_csv(tmp_path: Path):
    root = tmp_path / "root"
    class_a = root / "A"
    class_b = root / "B"
    class_a.mkdir(parents=True)
    class_b.mkdir()
    (class_a / "a1.txt").write_text("alpha", encoding="utf-8")
    (class_b / "b1.txt").write_text("beta", encoding="utf-8")

    discovered_path = tmp_path / "discovered.json"
    discovered_path.write_text(json.dumps(discovered_features()), encoding="utf-8")

    provider = FakeBatchProvider()
    result = batch_mod.generate_features_from_texts_cached(
        root_folder=root,
        discovered_features_path=discovered_path,
        provider=provider,
        output_dir=tmp_path / "out",
        batch_size=1,
        prompt="custom cached task",
    )

    assert set(result) == {"A", "B", "__merged__"}
    assert pd.read_csv(result["A"])["File"].tolist() == ["a1.txt"]
    assert pd.read_csv(result["B"])["File"].tolist() == ["b1.txt"]
    assert pd.read_csv(result["__merged__"]).shape[0] == 2
    assert all(call["prompt"].startswith("custom cached task") for call in provider.calls)


def test_generate_features_from_texts_cached_passes_on_error_to_the_batch_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root = tmp_path / "root"
    (root / "A").mkdir(parents=True)
    (root / "A" / "a1.txt").write_text("alpha", encoding="utf-8")
    discovered_path = tmp_path / "discovered.json"
    discovered_path.write_text(json.dumps(discovered_features()), encoding="utf-8")
    seen = []
    real = batch_mod.generate_features_batch

    def spy(*args, **kwargs):
        seen.append(kwargs["on_error"])
        return real(*args, **kwargs)

    monkeypatch.setattr(batch_mod, "generate_features_batch", spy)
    for policy in ("fill", "raise"):
        batch_mod.generate_features_from_texts_cached(
            root_folder=root, discovered_features_path=discovered_path, provider=FakeBatchProvider(),
            output_dir=tmp_path / "out", on_error=policy,
        )
    assert seen == ["fill", "raise"]


def test_generate_features_from_texts_cached_uses_default_provider_and_custom_cache_without_merge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    root = tmp_path / "root"
    class_a = root / "A"
    class_a.mkdir(parents=True)
    (class_a / "a1.txt").write_text("alpha", encoding="utf-8")
    discovered_path = tmp_path / "discovered.json"
    discovered_path.write_text(json.dumps(discovered_features()), encoding="utf-8")
    provider = FakeBatchProvider()
    monkeypatch.setattr(batch_mod, "OpenAIProvider", lambda: provider)

    result = batch_mod.generate_features_from_texts_cached(
        root_folder=root,
        discovered_features_path=discovered_path,
        output_dir=tmp_path / "out",
        merge_to_single_csv=False,
        cache_file=tmp_path / "custom-cache.json",
    )

    assert set(result) == {"A"}
    assert (tmp_path / "custom-cache.json").exists()
    assert provider.calls[0]["texts"] == ["alpha"]


def test_generate_features_from_texts_cached_handles_empty_class_selection(tmp_path: Path):
    root = tmp_path / "root"
    root.mkdir()
    discovered_path = tmp_path / "discovered.json"
    discovered_path.write_text(json.dumps(discovered_features()), encoding="utf-8")

    result = batch_mod.generate_features_from_texts_cached(
        root_folder=root,
        discovered_features_path=discovered_path,
        provider=FakeBatchProvider(),
        classes=[],
        output_dir=tmp_path / "out",
        merge_to_single_csv=True,
    )

    assert result == {}
    assert not (tmp_path / "out" / "all_feature_values.csv").exists()


def test_generate_features_from_texts_cached_rejects_missing_class(tmp_path: Path):
    root = tmp_path / "root"
    root.mkdir()
    discovered_path = tmp_path / "discovered.json"
    discovered_path.write_text(json.dumps(discovered_features()), encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        batch_mod.generate_features_from_texts_cached(
            root_folder=root,
            discovered_features_path=discovered_path,
            provider=FakeBatchProvider(),
            classes=["missing"],
        )

class EchoProvider:
    """Custom provider that answers with its own model name."""

    def __init__(self, model):
        self.model = model

    def text_features(self, text_list, prompt=None):
        return [{"topic": self.model, "length": "5"} for _ in text_list]


def test_generate_features_batch_separates_cache_by_custom_model_attribute(tmp_path: Path):
    cache = batch_mod.BatchTextCache(tmp_path / "cache.json")
    answers = [
        batch_mod.generate_features_batch(
            ["alpha"], ["A"], discovered_features(), provider=EchoProvider(model), cache=cache
        )["topic"].tolist()
        for model in ["model-a", "model-b"]
    ]

    assert answers == [["model-a"], ["model-b"]]


def test_generate_features_batch_uses_cache_identity(tmp_path: Path):
    class WrappedProvider:
        def __init__(self, inner):
            self.inner = inner

        def cache_identity(self):
            return {"inner_model": self.inner.model}

        def text_features(self, text_list, prompt=None):
            return self.inner.text_features(text_list, prompt=prompt)

    cache = batch_mod.BatchTextCache(tmp_path / "cache.json")
    answers = [
        batch_mod.generate_features_batch(
            ["alpha"], ["A"], discovered_features(), provider=WrappedProvider(EchoProvider(model)), cache=cache
        )["topic"].tolist()
        for model in ["model-a", "model-b"]
    ]

    assert answers == [["model-a"], ["model-b"]]
    assert len(cache) == 2


@pytest.mark.parametrize("identity", [False, True])
def test_generate_features_batch_skips_cache_when_model_is_unknown(tmp_path: Path, identity: bool):
    class AnonymousProvider:
        def text_features(self, text_list, prompt=None):
            return [{"topic": "value", "length": "5"} for _ in text_list]

    if identity:
        AnonymousProvider.cache_identity = lambda self: None

    cache = batch_mod.BatchTextCache(tmp_path / "cache.json")
    with pytest.warns(UserWarning, match="caching is disabled"):
        df = batch_mod.generate_features_batch(
            ["alpha"], ["A"], discovered_features(), provider=AnonymousProvider(), cache=cache
        )

    assert df["topic"].tolist() == ["value"]
    assert len(cache) == 0
    assert not cache.cache_file.exists()


class SentinelProvider:
    model = "fake-model"

    def __init__(self):
        self.calls = 0

    def text_features(self, text_list, prompt=None, response_schema=None):
        self.calls += 1
        return [{"features": {"topic": batch_mod.MISSING_FEATURE_VALUE}} for _ in text_list]


def test_generate_features_batch_accepts_and_caches_a_missing_value_answer_the_list_lacks(tmp_path: Path):
    schema = {"proposed_features": [{"feature": "topic", "possible_values": ["business", "personal"]}]}
    cache = batch_mod.BatchTextCache(tmp_path / "cache.json")
    provider = SentinelProvider()

    for _ in range(2):
        df = batch_mod.generate_features_batch(
            texts=["alpha"], labels=["A"], discovered_features=schema,
            provider=provider, cache=cache, show_progress=False, on_error="raise",
        )

    assert df["topic"].tolist() == [batch_mod.MISSING_FEATURE_VALUE]
    assert df.attrs["failed_rows"] == []
    assert df.attrs["replaced_values"] == {}
    assert provider.calls == 1
    assert cache.get("alpha", generation_cache_hash(provider, schema)) == {"topic": batch_mod.MISSING_FEATURE_VALUE}
