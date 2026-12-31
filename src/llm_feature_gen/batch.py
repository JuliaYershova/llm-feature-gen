# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
"""Batch text feature generation with optional JSON-backed caching."""

from __future__ import annotations

import hashlib
import json
import logging
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from .generate import (
    _build_prompt_for_generation,
    _build_generation_response_schema,
    _check_generation_features,
    _extract_feature_names,
    GenerationError,
    MISSING_FEATURE_VALUE,
    ON_ERROR_POLICIES,
    _provider_call_kwargs,
    load_discovered_features,
    parse_json_from_markdown,
)
from .prompts import text_generation_prompt
from .providers.openai_provider import OpenAIProvider

try:
    from tqdm import tqdm as _tqdm
except ImportError:  # pragma: no cover
    _tqdm = None

logger = logging.getLogger(__name__)

class BatchTextCache:
    """JSON-backed cache keyed by input text and discovered feature schema."""

    def __init__(self, cache_file: Union[str, Path] = "outputs/feature_cache.json") -> None:
        self.cache_file = Path(cache_file)
        self._store: Dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        if not self.cache_file.exists():
            return

        try:
            self._store = json.loads(self.cache_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            self._store = {}

    def save(self) -> None:
        """Persist all pending cache updates to disk."""
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        # Serialize a snapshot, clones share this store and may write meanwhile.
        self.cache_file.write_text(
            json.dumps(dict(self._store), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _hash(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]

    def _make_key(self, text: str, features_hash: str) -> str:
        return f"{self._hash(text)}_{features_hash}"

    def get(self, text: str, features_hash: str) -> Optional[Dict[str, Any]]:
        """Return cached feature values, or ``None`` when not cached."""
        return self._get_entry(text, features_hash)[0]

    def _get_entry(
        self, text: str, features_hash: str
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        entry = self._store.get(self._make_key(text, features_hash))
        # Older entries are flat dictionaries of string feature values.
        if isinstance(entry, dict) and isinstance(entry.get("validated"), dict):
            return entry["validated"], entry.get("raw_llm_output")
        return entry, None

    def set(
        self,
        text: str,
        features_hash: str,
        value: Dict[str, Any],
        *,
        persist: bool = True,
        raw_llm_output: Optional[str] = None,
    ) -> None:
        """Store feature values and, when available, the original provider JSON."""
        self._store[self._make_key(text, features_hash)] = (
            value if raw_llm_output is None else {"validated": value, "raw_llm_output": raw_llm_output}
        )
        if persist:
            self.save()

    def delete(self, text: str, features_hash: str, *, persist: bool = True) -> None:
        """Remove a cached response when it no longer matches the schema."""
        self._store.pop(self._make_key(text, features_hash), None)
        if persist:
            self.save()

    def __len__(self) -> int:
        return len(self._store)

    def __deepcopy__(self, memo: Dict[int, Any]) -> "BatchTextCache":
        """A cache is a store, not fitted state. sklearn's clone() deep-copies
        constructor params, so returning self lets clones share it.
        Shared on purpose so that multiple transformers can share one cache file.
        """
        return self

    def clear(self) -> None:
        """Remove all cached entries and delete the cache file if present."""
        self._store = {}
        if self.cache_file.exists():
            self.cache_file.unlink()


def _call_provider_batch(
    provider: OpenAIProvider,
    texts: List[str],
    prompt: str,
    response_schema: Optional[Dict[str, Any]] = None,
    system_prompt: Optional[str] = None,
) -> List[Dict[str, Any]]:
    return provider.text_features(
        texts,
        prompt=prompt,
        **_provider_call_kwargs(provider, system_prompt, response_schema),
    )


def _provider_identity(provider: Any) -> Optional[Dict[str, Any]]:
    """Describe the provider for cache keys, or return None if the model is unknown.

    Providers can define ``cache_identity()`` to state their identity explicitly,
    for example a wrapper that delegates to another provider. Returning None from
    it turns caching off.
    """
    provider_type = f"{type(provider).__module__}.{type(provider).__qualname__}"
    cache_identity = getattr(provider, "cache_identity", None)
    if callable(cache_identity):
        identity = cache_identity()
        return None if identity is None else {"type": provider_type, "identity": identity}

    provider_identity = {
        "type": provider_type,
        "model": getattr(provider, "default_model", None) or getattr(provider, "model", None),
        "text_model": getattr(provider, "text_model", None),
        "endpoint": getattr(provider, "endpoint", None),
        "base_url": getattr(provider, "base_url", None),
        "temperature": getattr(provider, "temperature", None),
        "max_completion_tokens": getattr(provider, "max_completion_tokens", None),
        "max_tokens": getattr(provider, "max_tokens", None),
        "reasoning_effort": getattr(provider, "reasoning_effort", None),
    }

    if not (provider_identity["model"] or provider_identity["text_model"]):
        return None
    return provider_identity

def _generation_cache_hash(
    provider: Any,
    prompt: str,
    system_prompt: Optional[str],
) -> Optional[str]:
    """Fingerprint the prompt and provider settings, or return None if caching is unsafe."""
    provider_identity = _provider_identity(provider)
    if provider_identity is None:
        return None
    payload = {
        # Entries written before #84 may hold repaired values saved as an answer.
        "cache_format": 2,
        "prompt": prompt,
        "system_prompt": system_prompt,
        "provider": provider_identity,
    }
    return BatchTextCache._hash(json.dumps(payload, sort_keys=True, default=str))


def _raw_output(response: Any) -> str:
    try:
        return json.dumps(response, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        # A non-JSON reply from a custom provider must still follow on_error.
        return "null"


def _normalise_provider_response(response: Any) -> Dict[str, Any]:
    if isinstance(response, dict) and "features" in response and isinstance(response["features"], str):
        response = {"features": parse_json_from_markdown(response["features"])}

    if isinstance(response, dict):
        inner = response.get("features", response)
        return inner if isinstance(inner, dict) else {}

    return {}


def _checked_provider_response(
    response: Any, discovered_features: Dict[str, Any]
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Normalize one provider response and check it against the discovered schema.

    Returns the features and the values that had to be replaced because they
    were not on a feature's allowed list.
    """
    inner = _normalise_provider_response(response)
    return _check_generation_features(inner, discovered_features)


def generate_features_batch(
    texts: Sequence[str],
    labels: Sequence[str],
    discovered_features: Union[str, Path, Dict[str, Any]],
    provider: Optional[OpenAIProvider] = None,
    batch_size: int = 8,
    output_csv: Optional[Union[str, Path]] = None,
    cache: Optional[BatchTextCache] = None,
    retry_delay: float = 1.0,
    system_prompt: Optional[str] = None,
    prompt: Optional[str] = None,
    show_progress: bool = True,
    on_error: str = "fill",
) -> pd.DataFrame:
    """Generate validated text features in chunks with optional caching.

    ``prompt`` replaces the bundled generation task while ``system_prompt``
    controls model behavior. The discovered feature specification is appended
    to the task prompt automatically.

    Cache entries are scoped to the prompt, system instruction, provider type,
    model, endpoint, and common generation settings so a transformer can safely
    reuse one cache across differently configured providers.

    ``raw_llm_output`` contains the last provider reply for each text before
    validation, or JSON null if unavailable. ``df.attrs["legacy_cache_rows"]``
    lists positions served from cache entries without the original reply.

    Status messages go to the ``llm_feature_gen.batch`` logger. The progress
+   bar is shown only when ``show_progress`` is true and some texts are not cached.

    ``on_error`` says what happens when a text gets no usable answer or an answer
    has a value outside a feature's allowed list. With ``"fill"`` (the default) the
    row keeps ``not given by LLM`` for those features. With ``"raise"`` a
    ``GenerationError`` is raised instead, so nothing downstream is fitted on
    placeholders. Either way the result has ``df.attrs["failed_rows"]`` (positions
    of texts without a usable answer) and ``df.attrs["replaced_values"]`` (values
    that were replaced, by position and feature name), which tell a failed row
    from a text whose features are genuinely ``not given by LLM``.
    """
    provider = provider or OpenAIProvider()
    texts = list(texts)
    labels = list(labels)

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    if on_error not in ON_ERROR_POLICIES:
        raise ValueError(f"on_error must be one of {ON_ERROR_POLICIES}, got {on_error!r}.")

    if len(texts) != len(labels):
        raise ValueError(f"texts and labels must have the same length ({len(texts)} vs {len(labels)})")

    if isinstance(discovered_features, (str, Path)):
        discovered_features = load_discovered_features(discovered_features)

    feature_names = _extract_feature_names(discovered_features)
    if not feature_names:
        raise ValueError("No feature names found in discovered_features.")

    full_prompt = _build_prompt_for_generation(
        prompt if prompt is not None else text_generation_prompt,
        discovered_features,
    )
    features_hash = _generation_cache_hash(provider, full_prompt, system_prompt)
    if cache is not None and features_hash is None:
        warnings.warn(
            f"Cannot tell which model {type(provider).__name__} uses, so caching is "
            "disabled. Define cache_identity() on the provider to enable it.",
            stacklevel=2,
        )
        cache = None
    response_schema = _build_generation_response_schema(discovered_features)
    all_columns = ["File", "Class"] + feature_names + ["raw_llm_output"]

    indices_to_process: List[int] = []
    cached_results: Dict[int, Dict[str, Any]] = {}
    raw_outputs = ["null"] * len(texts)
    legacy_cache_rows: List[int] = []
    cache_changed = False

    for index, text in enumerate(texts):
        if cache is not None:
            cached, raw = cache._get_entry(text, features_hash)
            if cached is not None:
                try:
                    validated_cached, replaced_cached = _check_generation_features(cached, discovered_features)
                    if replaced_cached:
                        raise ValueError("cached answer has values outside the allowed list")
                except ValueError:
                    # An unusable answer is not a result: forget it and ask again.
                    cache.delete(text, features_hash, persist=False)
                    cache_changed = True
                else:
                    # A usable cached answer is returned as it is stored, since
                    # validation either accepts it unchanged or rejects it above.
                    # It is not written again, so a fully cached run does not touch
                    # (or need write access to) the cache file.
                    cached_results[index] = validated_cached
                    if raw is None:
                        legacy_cache_rows.append(index)
                    else:
                        raw_outputs[index] = raw
                    continue
        indices_to_process.append(index)

    if cache is not None and cache_changed:
        cache.save()

    if cached_results:
        logger.info("Cache hits: %d / %d", len(cached_results), len(texts))

    total_batches = (len(indices_to_process) + batch_size - 1) // batch_size
    iterator = range(0, len(indices_to_process), batch_size)
    if show_progress and total_batches and _tqdm is not None:
        iterator = _tqdm(list(iterator), desc="Batch generation", unit="batch", total=total_batches)

    batch_responses: Dict[int, Dict[str, Any]] = {}
    failed_rows: List[int] = []
    replaced_values: Dict[int, Dict[str, str]] = {}

    for batch_start in iterator:
        batch_indices = indices_to_process[batch_start: batch_start + batch_size]
        batch_texts = [texts[index] for index in batch_indices]

        batch_failed = False
        responses: Sequence[Any]
        try:
            responses = _call_provider_batch(
                provider,
                batch_texts,
                full_prompt,
                response_schema,
                system_prompt,
            )
        except Exception as exc:
            logger.warning("Batch error (%s), retrying after %ss...", exc, retry_delay)
            time.sleep(retry_delay)
            try:
                responses = _call_provider_batch(
                    provider,
                    batch_texts,
                    full_prompt,
                    response_schema,
                    system_prompt,
                )
            except Exception as retry_exc:
                logger.warning("Batch failed again: %s. Skipping batch.", retry_exc)
                responses = [None] * len(batch_texts)
                batch_failed = True

        if len(responses) != len(batch_texts):
            # Answers are matched to texts by position, so a different number of
            # answers cannot be attached to any text. Ask for each text on its own.
            logger.warning(
                "Provider returned %d answers for %d texts; asking for each text separately.",
                len(responses),
                len(batch_texts),
            )
            responses = [None] * len(batch_texts)

        cache_changed = False
        for local_pos, global_index in enumerate(batch_indices):
            parsed = responses[local_pos]
            raw_outputs[global_index] = _raw_output(parsed)
            replaced: Dict[str, str] = {}
            try:
                inner, replaced = _checked_provider_response(parsed, discovered_features)
            except ValueError as exc:
                logger.warning("Invalid batch response for text_%d: %s", global_index, exc)
                if batch_failed:
                    inner = None
                else:
                    try:
                        retry_response = _call_provider_batch(
                            provider,
                            [texts[global_index]],
                            full_prompt,
                            response_schema,
                            system_prompt,
                        )[0]
                        raw_outputs[global_index] = _raw_output(retry_response)
                        inner, replaced = _checked_provider_response(retry_response, discovered_features)
                    except Exception as retry_exc:
                        logger.warning("Retry failed for text_%d: %s", global_index, retry_exc)
                        inner = None

            if inner is None:
                batch_responses[global_index] = {}
                failed_rows.append(global_index)
                continue

            batch_responses[global_index] = inner

            if replaced:
                replaced_values[global_index] = replaced
                # The row keeps the missing value, but it is not a successful answer:
                # leave it out of the cache so a recovered provider can be asked again.
                logger.info(
                    "text_%d: values outside the allowed list were replaced by %r and the answer was not cached: %s",
                    global_index,
                    MISSING_FEATURE_VALUE,
                    replaced,
                )
            elif cache is not None:
                cache.set(
                    texts[global_index], features_hash, inner,
                    raw_llm_output=raw_outputs[global_index], persist=False,
                )
                cache_changed = True

        if cache is not None and cache_changed:
            cache.save()

    failed_rows.sort()
    if on_error == "raise" and (failed_rows or replaced_values):
        raise GenerationError(
            f"{len(failed_rows)} of {len(texts)} texts got no usable answer and "
            f"{len(replaced_values)} had values outside the allowed list.",
            failed_rows,
            replaced_values,
        )
    if texts and len(failed_rows) == len(texts):
        warnings.warn(
            "No text got a usable answer, so every feature is "
            f"{MISSING_FEATURE_VALUE!r}. Pass on_error='raise' to stop instead.",
            RuntimeWarning,
            stacklevel=2,
        )

    rows: List[Dict[str, Any]] = []
    for index in range(len(texts)):
        inner = cached_results.get(index, batch_responses.get(index, {}))
        row: Dict[str, Any] = {
            "File": f"text_{index}",
            "Class": labels[index],
            "raw_llm_output": raw_outputs[index],
        }
        for feature in feature_names:
            row[feature] = inner.get(feature, "not given by LLM")
        rows.append(row)

    df = pd.DataFrame(rows, columns=all_columns)
    df.attrs["legacy_cache_rows"] = legacy_cache_rows
    df.attrs["failed_rows"] = failed_rows
    df.attrs["replaced_values"] = replaced_values

    if output_csv is not None:
        output_path = Path(output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info("Saved batch results to %s", output_path)

    return df


def generate_features_from_texts_cached(
    root_folder: Union[str, Path],
    discovered_features_path: Union[str, Path],
    provider: Optional[OpenAIProvider] = None,
    classes: Optional[List[str]] = None,
    output_dir: Union[str, Path] = "outputs",
    merge_to_single_csv: bool = True,
    merged_csv_name: str = "all_feature_values.csv",
    batch_size: int = 8,
    cache_file: Optional[Union[str, Path]] = None,
    system_prompt: Optional[str] = None,
    prompt: Optional[str] = None,
    on_error: str = "fill",
) -> Dict[str, str]:
    """Generate cached text features with optional task and system prompts.

    ``prompt`` replaces the bundled generation task; ``system_prompt`` controls
    model behavior. The discovered feature specification remains automatic.
    ``on_error`` is passed on to :func:`generate_features_batch`.
    """
    root_folder = Path(root_folder)
    output_dir = Path(output_dir)
    provider = provider or OpenAIProvider()

    if classes is None:
        classes = [path.name for path in root_folder.iterdir() if path.is_dir()]

    discovered_features = load_discovered_features(discovered_features_path)
    cache = BatchTextCache(cache_file=cache_file or (output_dir / "feature_cache.json"))

    csv_paths: Dict[str, str] = {}
    all_dfs: List[pd.DataFrame] = []

    for class_name in classes:
        class_folder = root_folder / class_name
        if not class_folder.exists():
            raise FileNotFoundError(f"Class folder not found: {class_folder}")

        files = sorted(class_folder.glob("*.txt"))
        texts = [file.read_text(encoding="utf-8").strip() for file in files]
        labels = [class_name] * len(texts)

        class_csv = output_dir / f"{class_name}_feature_values.csv"
        df = generate_features_batch(
            texts=texts,
            labels=labels,
            discovered_features=discovered_features,
            provider=provider,
            batch_size=batch_size,
            output_csv=class_csv,
            cache=cache,
            system_prompt=system_prompt,
            prompt=prompt,
            on_error=on_error,
        )
        df["File"] = [file.name for file in files]
        df.to_csv(class_csv, index=False)

        csv_paths[class_name] = str(class_csv)
        all_dfs.append(df)

    if merge_to_single_csv and all_dfs:
        merged_path = output_dir / merged_csv_name
        pd.concat(all_dfs, ignore_index=True).to_csv(merged_path, index=False)
        csv_paths["__merged__"] = str(merged_path)

    return csv_paths
