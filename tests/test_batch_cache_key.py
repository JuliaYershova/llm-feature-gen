from llm_feature_gen import BatchTextCache


def test_batch_cache_distinguishes_prompt_and_model(tmp_path):
    cache = BatchTextCache(tmp_path / "cache.json")
    cache.set("row 1", "schema_h", {"features": {"f": "a"}}, prompt="prompt_v1", model="model_a")

    assert cache.get("row 1", "schema_h", prompt="prompt_v1", model="model_a") == {"features": {"f": "a"}}
    assert cache.get("row 1", "schema_h", prompt="prompt_v2", model="model_a") is None
    assert cache.get("row 1", "schema_h", prompt="prompt_v1", model="model_b") is None


def test_batch_cache_backwards_compatible_without_prompt_and_model(tmp_path):
    cache = BatchTextCache(tmp_path / "cache.json")
    cache.set("row 1", "schema_h", {"features": {"f": "legacy"}})
    assert cache.get("row 1", "schema_h") == {"features": {"f": "legacy"}}
