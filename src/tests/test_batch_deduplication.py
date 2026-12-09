from __future__ import annotations

from pathlib import Path
from llm_feature_gen import BatchTextCache, LLMFeatureTransformer
from llm_feature_gen.batch import generate_features_batch


class _CountingFakeProvider:
    def __init__(self, fail_once_for: str | None = None):
        self.text_model = "fake-model"
        self.calls = 0
        self.seen_texts: list[str] = []
        self._fail_once_for = fail_once_for
        self._failed_already = False

    def text_features(self, texts, **kwargs):
        self.calls += 1
        self.seen_texts.extend(texts)
        results = []
        for text in texts:
            if self._fail_once_for == text and not self._failed_already:
                self._failed_already = True
                results.append({})
            else:
                val = "val_a" if text.startswith("dup") else "val_b"
                results.append({"features": {"vlastnost": val}})
        return results


SCHEMA = {
    "proposed_features": [
        {
            "feature": "vlastnost",
            "description": "Test feature",
            "possible_values": ["val_a", "val_b"],
        }
    ]
}


def test_generate_features_batch_deduplicates_within_and_across_batches(tmp_path: Path):
    texts = ["dup", "unique", "dup", "dup"]
    labels = ["c0", "c1", "c2", "c3"]

    provider = _CountingFakeProvider()
    cache = BatchTextCache(tmp_path / "cache.json")
    df = generate_features_batch(
        texts=texts,
        labels=labels,
        discovered_features=SCHEMA,
        provider=provider,
        batch_size=2,
        cache=cache,
        show_progress=False,
    )

    assert provider.calls == 1
    assert provider.seen_texts == ["dup", "unique"]
    assert df["File"].tolist() == ["text_0", "text_1", "text_2", "text_3"]
    assert df["Class"].tolist() == labels
    assert df["vlastnost"].tolist() == ["val_a", "val_b", "val_a", "val_a"]


def test_transformer_one_by_one_and_no_cache_deduplicate_repeated_texts(tmp_path: Path):
    texts = ["dup", "dup", "unique", "dup"]

    p_one = _CountingFakeProvider()
    out_one = LLMFeatureTransformer(
        provider=p_one,
        discovered_features=SCHEMA,
        use_batch=False,
        cache=BatchTextCache(tmp_path / "one.json"),
        show_progress=False,
    ).fit_transform(texts)
    assert p_one.calls == 2
    assert p_one.seen_texts == ["dup", "unique"]
    assert out_one["vlastnost"].tolist() == ["val_a", "val_a", "val_b", "val_a"]

    p_nocache = _CountingFakeProvider()
    out_nocache = LLMFeatureTransformer(
        provider=p_nocache,
        discovered_features=SCHEMA,
        batch_size=4,
        cache=None,
        show_progress=False,
    ).fit_transform(texts)
    assert p_nocache.calls == 1
    assert p_nocache.seen_texts == ["dup", "unique"]
    assert out_nocache["vlastnost"].tolist() == ["val_a", "val_a", "val_b", "val_a"]


def test_deduplicated_retry_populates_all_duplicate_rows():
    provider = _CountingFakeProvider(fail_once_for="dup")
    df = generate_features_batch(
        texts=["dup", "unique", "dup"],
        labels=["0", "1", "0"],
        discovered_features=SCHEMA,
        provider=provider,
        batch_size=2,
        cache=None,
        show_progress=False,
    )
    assert provider.seen_texts == ["dup", "unique", "dup"]
    assert df["vlastnost"].tolist() == ["val_a", "val_b", "val_a"]