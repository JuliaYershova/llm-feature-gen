# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
"""Shared response contracts and validation helpers."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, TypedDict


class ProviderResponseError(ValueError):
    """Raised when a provider response cannot be used as feature data."""


class FeatureValuesPayload(TypedDict):
    """Normalized feature-generation payload."""

    features: Dict[str, Any]


class DiscoveryPayload(TypedDict):
    """Normalized discovery payload."""

    proposed_features: List[Dict[str, Any]]


_FENCED_BLOCK = re.compile(r"```[\w-]*[ \t]*\n?(.*?)```", re.DOTALL)


def _json_candidates(text: str) -> List[str]:
    """Return the parts of a reply that may hold the JSON object, best first."""
    candidates = [text]
    fenced = _FENCED_BLOCK.search(text)
    if fenced:
        candidates.append(fenced.group(1).strip())
    elif text.startswith("```"):
        # An opening fence that was never closed, e.g. a cut-off reply.
        candidates.append("\n".join(text.splitlines()[1:]).strip())
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start: end + 1])
    return candidates


def parse_json_object_from_markdown(text: str) -> Dict[str, Any]:
    r"""Parse a JSON object that may be wrapped in a Markdown code fence.

    Models often put a sentence before or after the JSON, so the object is
    also found when the fenced block is not the whole reply, or when the
    object is given in the text without a fence.

    Example:
        >>> parse_json_object_from_markdown('Here you go:\n```json\n{"odor": "foul"}\n```')
        {'odor': 'foul'}
    """
    if not text:
        raise ProviderResponseError("Empty JSON response")

    parsed: Any = None
    for candidate in _json_candidates(text.strip().lstrip("\ufeff")):
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        break
    else:
        raise ProviderResponseError("Invalid JSON response")

    if not isinstance(parsed, dict):
        raise ProviderResponseError("JSON response must be an object")

    return parsed


def normalize_feature_values_response(raw: Any) -> FeatureValuesPayload:
    """Normalize provider output into one validated feature-value payload.

    Accepted legacy shapes:
    - {"features": {"feature_name": "value"}}
    - {"features": "{\"feature_name\": \"value\"}"}
    - {"feature_name": "value"}
    - [{"feature_name": "value"}]

    Error payloads, empty outputs, non-object feature data, and plain text
    responses are rejected with ``ProviderResponseError``.
    """
    if isinstance(raw, list):
        if len(raw) == 1 and isinstance(raw[0], dict):
            raw = raw[0]
        else:
            raise ProviderResponseError("Feature response list must contain one object")

    if not isinstance(raw, dict) or not raw:
        raise ProviderResponseError("Feature response must be a non-empty object")

    if raw.get("error"):
        raise ProviderResponseError(str(raw["error"]))

    features = raw.get("features", raw)

    if isinstance(features, str):
        features = parse_json_object_from_markdown(features)

    if not isinstance(features, dict) or not features:
        raise ProviderResponseError("Feature response must contain a non-empty feature object")

    return {"features": features}

def instruct_variant_of(model: str) -> str:
    """The instruct tag for a model, or an empty string if it already is one."""
    if "instruct" in model.lower():
        return ""
    return f"{model}-instruct"


def explain_empty_reply(response: Any, message: Any, model: str, max_tokens: int) -> str:
    """Say why the model sent nothing back, and what to do about it.

    Nearly always this is a "thinking" model variant: it reasons until the
    token budget runs out and never reaches an answer. There is nothing to
    parse in that case, so the useful thing to do is name the cause and the fix.
    """
    reasoning = getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None)
    tokens_used = getattr(getattr(response, "usage", None), "completion_tokens", 0) or 0

    if not reasoning and tokens_used < max_tokens:
        return (
            f"The model '{model}' returned an empty reply after {tokens_used} tokens. "
            "Check that the model is loaded and that it supports the requested "
            "JSON output format."
        )

    cause = (
        "it returned reasoning but no answer"
        if reasoning
        else f"it used all {max_tokens} tokens without reaching an answer"
    )
    instruct = instruct_variant_of(model)
    fix = (
        f"Use the instruct variant instead ('{instruct}'), or raise max_tokens."
        if instruct
        else "Raise max_tokens so it has room to finish."
    )
    return (
        f"The model '{model}' returned no content: {cause}. "
        f"That is how 'thinking' model variants behave. {fix}"
    )
