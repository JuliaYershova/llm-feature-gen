# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from llm_feature_gen.providers.base_provider import Usage, BaseProvider
from llm_feature_gen.providers import local_provider as local_mod
from llm_feature_gen.providers import openai_provider as openai_mod
from llm_feature_gen.contracts import (
    ProviderResponseError,
    explain_empty_reply,
    instruct_variant_of,
)


class DummyRateLimitError(Exception):
    pass


class DummyBadRequestError(Exception):
    pass


class FakeCreate:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=item))])


def make_chat_client(responses):
    create = FakeCreate(responses)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client, create


def make_openai_provider(monkeypatch: pytest.MonkeyPatch, **kwargs):
    monkeypatch.setattr(openai_mod, "OpenAI", lambda api_key: object())
    return openai_mod.OpenAIProvider(
        api_key="test-key",
        default_deployment_name="model",
        **kwargs,
    )


def test_openai_provider_init_paths(monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(ValueError, match="only one"):
        openai_mod.OpenAIProvider(max_completion_tokens=100, max_tokens=50)
    with pytest.raises(ValueError, match="reasoning_effort"):
        openai_mod.OpenAIProvider(reasoning_effort="turbo")

    fake_azure_client = object()
    monkeypatch.setattr(openai_mod.openai, "AzureOpenAI", lambda **kwargs: fake_azure_client)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "k")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "v")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example")
    monkeypatch.setenv("AZURE_OPENAI_GPT41_DEPLOYMENT_NAME", "gpt")
    monkeypatch.setenv("AZURE_OPENAI_WHISPER_DEPLOYMENT", "whisper")
    provider = openai_mod.OpenAIProvider()
    assert provider.is_azure is True
    assert provider.client is fake_azure_client
    assert provider.max_completion_tokens == 2048
    assert provider.max_tokens == 2048
    assert provider.reasoning_effort is None
    assert provider._reasoning_effort_support == {}

    assert openai_mod.OpenAIProvider(max_tokens=4096).max_completion_tokens == 4096
    assert openai_mod.OpenAIProvider(max_completion_tokens=1024).max_completion_tokens == 1024
    assert openai_mod.OpenAIProvider(reasoning_effort="HIGH").reasoning_effort == "high"
    assert openai_mod.OpenAIProvider(reasoning_effort=None).reasoning_effort is None
    positional_audio = openai_mod.OpenAIProvider(
        None, None, None, None, 5, 0.0, 512, "legacy-whisper"
    )
    assert positional_audio.max_completion_tokens == 512
    assert positional_audio.audio_model == "legacy-whisper"

    monkeypatch.delenv("AZURE_OPENAI_WHISPER_DEPLOYMENT")
    provider = openai_mod.OpenAIProvider()
    assert provider.is_azure is True
    assert provider.audio_model is None

    monkeypatch.delenv("AZURE_OPENAI_API_KEY")
    with pytest.raises(EnvironmentError):
        openai_mod.OpenAIProvider()

    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_MODEL", "gpt")
    monkeypatch.setattr(openai_mod, "OpenAI", lambda api_key: "personal-client")
    provider = openai_mod.OpenAIProvider()
    assert provider.is_azure is False
    assert provider.client == "personal-client"
    assert provider.audio_model == "whisper-1"

    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(EnvironmentError):
        openai_mod.OpenAIProvider()

    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.delenv("OPENAI_MODEL")
    with pytest.raises(EnvironmentError):
        openai_mod.OpenAIProvider()


def test_openai_provider_chat_and_public_methods(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    assert openai_mod.OpenAIProvider.supports_response_schema is True

    provider = make_openai_provider(
        monkeypatch,
        max_retries=2,
        temperature=0.1,
        max_completion_tokens=50,
        reasoning_effort="low",
        default_audio_model="audio-model",
    )

    client, create = make_chat_client(['{"ok": 1}'])
    provider.client = client
    assert provider._chat_json("m", "system", [{"type": "text", "text": "u"}], json_mode=True) == {"ok": 1}
    assert create.calls[0]["response_format"] == {"type": "json_object"}
    assert create.calls[0]["max_completion_tokens"] == 50
    assert create.calls[0]["reasoning_effort"] == "low"
    assert "temperature" not in create.calls[0]

    client, create = make_chat_client(['{"proposed_features": []}'])
    provider.client = client
    assert provider._chat_json(
        "m",
        "system",
        [{"type": "text", "text": "u"}],
        json_mode=True,
        response_schema=openai_mod.FEATURE_DISCOVERY_SCHEMA,
    ) == {"proposed_features": []}
    response_format = create.calls[0]["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["schema"]["required"] == ["proposed_features"]

    client, _ = make_chat_client(["not-json"])
    provider.client = client
    assert provider._chat_json("m", "system", [{"type": "text", "text": "u"}]) == {"features": "not-json"}

    monkeypatch.setattr(openai_mod.openai, "RateLimitError", DummyRateLimitError)
    sleeps = []
    monkeypatch.setattr(openai_mod.time, "sleep", lambda seconds: sleeps.append(seconds))
    client, _ = make_chat_client([DummyRateLimitError(), '{"retry": true}'])
    provider.client = client
    assert provider._chat_json("m", "system", [{"type": "text", "text": "u"}]) == {"retry": True}
    assert sleeps == [2]

    client, _ = make_chat_client([DummyRateLimitError(), DummyRateLimitError()])
    provider.client = client
    with pytest.raises(ProviderResponseError, match="Rate limit"):
        provider._chat_json("m", "system", [{"type": "text", "text": "u"}])

    client, _ = make_chat_client([RuntimeError("boom")])
    provider.client = client
    with pytest.raises(ProviderResponseError, match="boom"):
        provider._chat_json("m", "system", [{"type": "text", "text": "u"}])

    monkeypatch.setattr(openai_mod.openai, "BadRequestError", DummyBadRequestError)
    client, create = make_chat_client(
        [
            DummyBadRequestError("response_format json_schema is unsupported"),
            '{"proposed_features": []}',
        ]
    )
    provider.client = client
    assert provider._chat_json(
        "m",
        "system",
        [{"type": "text", "text": "u"}],
        json_mode=True,
        response_schema=openai_mod.FEATURE_DISCOVERY_SCHEMA,
    ) == {"proposed_features": []}
    assert create.calls[0]["response_format"]["type"] == "json_schema"
    assert create.calls[1]["response_format"] == {"type": "json_object"}
    assert provider._response_schema_support["m"] is False
    assert provider._should_fallback_to_json_mode(RuntimeError("response_format unsupported")) is False

    client, create = make_chat_client(['{"proposed_features": []}'])
    provider.client = client
    assert provider._chat_json(
        "m",
        "system",
        [{"type": "text", "text": "u"}],
        json_mode=True,
        response_schema=dict(openai_mod.FEATURE_DISCOVERY_SCHEMA),
    ) == {"proposed_features": []}
    assert create.calls[0]["response_format"] == {"type": "json_object"}

    client, create = make_chat_client([DummyBadRequestError("response_format has invalid schema")])
    provider.client = client
    with pytest.raises(ProviderResponseError, match="invalid schema"):
        provider._chat_json(
            "no-json-mode",
            "system",
            [{"type": "text", "text": "u"}],
            response_schema={"type": "object"},
        )
    assert len(create.calls) == 1

    client, create = make_chat_client(
        [DummyBadRequestError("json_schema is unsupported"), '{"ok": true}']
    )
    provider.client = client
    assert provider._chat_json(
        "no-json-mode",
        "system",
        [{"type": "text", "text": "u"}],
        response_schema={"type": "object"},
    ) == {"ok": True}
    assert "response_format" not in create.calls[1]

    client, _ = make_chat_client(
        [
            json.dumps(
                {
                    "proposed_features": [
                        {
                            "name": "task_type",
                            "feature": "task_type",
                            "description": "desc",
                            "possible_values": [],
                        }
                    ]
                }
            )
        ]
    )
    provider.client = client
    with pytest.raises(ProviderResponseError, match="unexpected keys"):
        provider._chat_json(
            "m",
            "system",
            [{"type": "text", "text": "u"}],
            json_mode=True,
            response_schema=dict(openai_mod.FEATURE_DISCOVERY_SCHEMA),
        )

    client, _ = make_chat_client(["not-json"])
    provider.client = client
    with pytest.raises(ProviderResponseError, match="Invalid JSON.*not-json") as error:
        provider._chat_json(
            "m",
            "system",
            [{"type": "text", "text": "u"}],
            json_mode=True,
            response_schema=openai_mod.FEATURE_DISCOVERY_SCHEMA,
        )
    assert error.value.__cause__ is None

    provider.reasoning_effort = "none"
    client, create = make_chat_client(['{"ok": true}'])
    provider.client = client
    assert provider._chat_json("m", "system", [{"type": "text", "text": "u"}]) == {"ok": True}
    assert create.calls[0]["reasoning_effort"] == "none"
    assert "temperature" not in create.calls[0]

    provider.max_retries = 0
    provider.client = make_chat_client(['{"unused": true}'])[0]
    with pytest.raises(ProviderResponseError, match="Unknown failure"):
        provider._chat_json("m", "system", [{"type": "text", "text": "u"}], json_mode=True)

    captured = []
    provider._chat_json = lambda deployment, system_prompt, user_content, json_mode=False, response_schema=None: captured.append(
        {
            "deployment": deployment,
            "system_prompt": system_prompt,
            "user_content": user_content,
            "json_mode": json_mode,
            "response_schema": response_schema,
        }
    ) or {"features": "x"}
    assert provider.image_features(["a", "b"], feature_gen=True) == [{"features": "x"}, {"features": "x"}]
    assert "strict JSON" in captured[0]["system_prompt"]
    assert captured[0]["user_content"][0]["type"] == "image_url"

    captured.clear()
    assert provider.image_features(["a", "b"], as_set=True, extra_context="ctx") == [{"features": "x"}]
    assert "ADDITIONAL CONTEXT" in captured[0]["user_content"][-1]["text"]

    captured.clear()
    assert provider.text_features(["hello"], prompt="prompt", feature_gen=True) == [{"features": "x"}]
    assert "structured JSON" in captured[0]["system_prompt"]
    captured.clear()
    assert provider.text_features(["hello"], feature_gen=True) == [{"features": "x"}]
    assert "tabular dataset construction" not in captured[0]["system_prompt"]
    captured.clear()
    assert provider.text_features(["hello"], prompt="plain", feature_gen=False) == [{"features": "x"}]
    assert captured[0]["system_prompt"] == "plain"
    assert captured[0]["response_schema"] is None

    captured.clear()
    assert provider.text_features(["hello"], prompt='{"proposed_features": []}') == [{"features": "x"}]
    assert captured[0]["response_schema"] is None

    captured.clear()
    assert provider.text_features(
        ["hello"],
        prompt='{"proposed_features": []}',
        response_schema=openai_mod.FEATURE_DISCOVERY_SCHEMA,
    ) == [{"features": "x"}]
    assert captured[0]["response_schema"] == openai_mod.FEATURE_DISCOVERY_SCHEMA

    captured.clear()
    assert provider.image_features(["a"], prompt="image task", system_prompt="custom vision system") == [{"features": "x"}]
    assert captured[0]["system_prompt"] == "custom vision system"
    assert captured[0]["user_content"][-1]["text"] == "image task"

    captured.clear()
    assert provider.text_features(["hello"], prompt="text task", system_prompt="custom text system") == [{"features": "x"}]
    assert captured[0]["system_prompt"] == "custom text system"
    assert captured[0]["user_content"][0]["text"] == "text task\n\nTEXT:\nhello"

    captured.clear()
    assert provider.text_features(["hello"], prompt="text task", system_prompt="") == [{"features": "x"}]
    assert captured[0]["system_prompt"] == ""
    assert captured[0]["user_content"][0]["text"] == "text task\n\nTEXT:\nhello"

    with pytest.raises(FileNotFoundError, match="not found"):
        provider.transcribe_audio(str(tmp_path / "missing.wav"))

    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"audio")

    provider.is_azure = True
    provider.audio_model = None
    with pytest.raises(EnvironmentError, match="WHISPER"):
        provider.transcribe_audio(str(audio_path))

    provider.is_azure = False
    provider.audio_model = "audio-model"
    provider.client = SimpleNamespace(
        audio=SimpleNamespace(
            transcriptions=SimpleNamespace(
                create=lambda model, file: SimpleNamespace(text="transcribed")
            )
        )
    )
    assert provider.transcribe_audio(str(audio_path)) == "transcribed"

    provider.client = SimpleNamespace(
        audio=SimpleNamespace(
            transcriptions=SimpleNamespace(
                create=lambda model, file: (_ for _ in ()).throw(DummyRateLimitError())
            )
        )
    )
    with pytest.raises(DummyRateLimitError):
        provider.transcribe_audio(str(audio_path))

    provider.client = SimpleNamespace(
        audio=SimpleNamespace(
            transcriptions=SimpleNamespace(
                create=lambda model, file: (_ for _ in ()).throw(RuntimeError("bad"))
            )
        )
    )
    with pytest.raises(RuntimeError, match="bad"):
        provider.transcribe_audio(str(audio_path))


def test_openai_provider_retries_completion_token_parameter(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(openai_mod.openai, "BadRequestError", DummyBadRequestError)

    provider = make_openai_provider(monkeypatch, max_retries=1, max_completion_tokens=50)

    assert provider._token_limit_fallback(
        "max_completion_tokens",
        RuntimeError("not a bad request"),
    ) is None
    assert provider._token_limit_fallback(
        "max_completion_tokens",
        DummyBadRequestError("different bad request"),
    ) is None
    assert provider._token_limit_fallback(
        "other",
        DummyBadRequestError("max_tokens max_completion_tokens"),
    ) is None

    client, create = make_chat_client(
        [
            DummyBadRequestError(
                "Unsupported parameter: 'max_completion_tokens'. Use 'max_tokens' instead."
            ),
            '{"ok": true}',
        ]
    )
    provider.client = client

    assert provider._chat_json("deployment-alias", "system", [{"type": "text", "text": "u"}]) == {"ok": True}
    assert "max_completion_tokens" in create.calls[0]
    assert "max_tokens" not in create.calls[0]
    assert "max_completion_tokens" not in create.calls[1]
    assert create.calls[1]["max_tokens"] == 50
    assert provider._completion_token_parameter == "max_tokens"

    client, create = make_chat_client(['{"remembered": true}'])
    provider.client = client
    assert provider._chat_json("another-alias", "system", [{"type": "text", "text": "u"}]) == {"remembered": True}
    assert "max_completion_tokens" not in create.calls[0]
    assert create.calls[0]["max_tokens"] == 50

    provider._completion_token_parameter = "max_tokens"
    client, create = make_chat_client(
        [
            DummyBadRequestError(
                "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead."
            ),
            '{"modern": true}',
        ]
    )
    provider.client = client
    assert provider._chat_json("modern-alias", "system", [{"type": "text", "text": "u"}]) == {"modern": True}
    assert create.calls[1]["max_completion_tokens"] == 50
    assert provider._completion_token_parameter == "max_completion_tokens"


def test_openai_provider_falls_back_when_reasoning_effort_is_unsupported(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(openai_mod.openai, "BadRequestError", DummyBadRequestError)

    provider = make_openai_provider(
        monkeypatch,
        max_retries=1,
        temperature=0.25,
        max_completion_tokens=50,
        reasoning_effort="none",
    )

    assert provider._should_fallback_without_reasoning_effort(
        RuntimeError("reasoning_effort unsupported")
    ) is False
    assert provider._should_fallback_without_reasoning_effort(
        DummyBadRequestError("another bad request")
    ) is False

    client, create = make_chat_client(
        [
            DummyBadRequestError("Unsupported parameter: reasoning_effort"),
            '{"ok": true}',
        ]
    )
    provider.client = client

    assert provider._chat_json(
        "legacy-model", "system", [{"type": "text", "text": "u"}]
    ) == {"ok": True}
    assert create.calls[0]["reasoning_effort"] == "none"
    assert "temperature" not in create.calls[0]
    assert "reasoning_effort" not in create.calls[1]
    assert create.calls[1]["temperature"] == 0.25
    assert provider._reasoning_effort_support["legacy-model"] is False

    client, create = make_chat_client(['{"remembered": true}'])
    provider.client = client
    assert provider._chat_json(
        "legacy-model", "system", [{"type": "text", "text": "u"}]
    ) == {"remembered": True}
    assert "reasoning_effort" not in create.calls[0]
    assert create.calls[0]["temperature"] == 0.25


def test_openai_provider_validates_discovery_schema_payload(monkeypatch: pytest.MonkeyPatch):
    provider = make_openai_provider(monkeypatch)

    provider._validate_feature_discovery_payload(
        {
            "proposed_features": [
                {
                    "feature": "task_type",
                    "description": "desc",
                    "possible_values": ["a", "b"],
                }
            ]
        }
    )

    invalid_payloads = [
        [],
        {"unexpected": []},
        {"proposed_features": "not a list"},
        {"proposed_features": ["not an object"]},
        {"proposed_features": [{"feature": "x", "description": "desc", "possible_values": [], "type": "extra"}]},
        {"proposed_features": [{"feature": "x", "description": "desc"}]},
        {"proposed_features": [{"feature": 1, "description": "desc", "possible_values": []}]},
        {"proposed_features": [{"feature": "x", "description": 1, "possible_values": []}]},
        {"proposed_features": [{"feature": "x", "description": "desc", "possible_values": [1]}]},
    ]

    for payload in invalid_payloads:
        with pytest.raises(ProviderResponseError):
            provider._validate_feature_discovery_payload(payload)


def test_local_provider_extract_json_and_chat(monkeypatch: pytest.MonkeyPatch):
    assert local_mod.LocalProvider.supports_response_schema is False
    monkeypatch.setattr(local_mod, "OpenAI", lambda **kwargs: "client")
    provider = local_mod.LocalProvider()

    assert provider._extract_json('{"a": 1}') == {"a": 1}
    assert provider._extract_json("```json\n{\"a\": 1}\n```") == {"a": 1}
    assert provider._extract_json("prefix [1, 2] suffix") == [1, 2]
    assert provider._extract_json("```json\n{bad}\n```") is None
    assert provider._extract_json("prefix {bad} suffix") is None
    assert provider._extract_json("nothing here") is None

    monkeypatch.setattr(local_mod, "BadRequestError", DummyBadRequestError)
    monkeypatch.setattr(local_mod.openai, "RateLimitError", DummyRateLimitError)
    monkeypatch.setattr(local_mod.time, "sleep", lambda seconds: None)

    provider.max_retries = 2
    provider.temperature = 0.0
    provider.max_tokens = 100

    client, _ = make_chat_client(['{"ok": 1}'])
    provider.client = client
    assert provider._chat_json("m", "system", [{"type": "text", "text": "u"}], json_mode=True) == {"ok": 1}

    client, _ = make_chat_client(["before ```json\n[1,2]\n``` after"])
    provider.client = client
    assert provider._chat_json("m", "system", [{"type": "text", "text": "u"}]) == {"features": [1, 2]}

    client, _ = make_chat_client([DummyBadRequestError("json_object unsupported"), '{"fallback": true}'])
    provider.client = client
    assert provider._chat_json("m", "system", [{"type": "text", "text": "u"}], json_mode=True) == {"fallback": True}

    client, _ = make_chat_client([DummyBadRequestError("other")])
    provider.client = client
    with pytest.raises(DummyBadRequestError, match="other"):
        provider._chat_json("m", "system", [{"type": "text", "text": "u"}], json_mode=True)

    client, _ = make_chat_client([DummyRateLimitError(), DummyRateLimitError()])
    provider.client = client
    with pytest.raises(DummyRateLimitError):
        provider._chat_json("m", "system", [{"type": "text", "text": "u"}])

    client, _ = make_chat_client([RuntimeError("boom")])
    provider.client = client
    with pytest.raises(RuntimeError, match="boom"):
        provider._chat_json("m", "system", [{"type": "text", "text": "u"}])

    client, _ = make_chat_client(["plain words"])
    provider.client = client
    assert provider._chat_json("m", "system", [{"type": "text", "text": "u"}]) == {"features": "plain words"}

    client, _ = make_chat_client(["plain words"])
    provider.client = client
    with pytest.raises(ValueError, match="Invalid JSON response"):
        provider._chat_json("m", "system", [{"type": "text", "text": "u"}], json_mode=True)


    client, _ = make_chat_client(["prefix {\"a\": 1} suffix"])
    provider.client = client
    assert provider._chat_json("m", "system", [{"type": "text", "text": "u"}]) == {"a": 1}

    provider.max_retries = 0
    with pytest.raises(RuntimeError, match="Unknown failure"):
        provider._chat_json("m", "system", [{"type": "text", "text": "u"}])

def test_local_provider_public_methods_and_transcription(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(local_mod, "OpenAI", lambda **kwargs: "client")
    provider = local_mod.LocalProvider(default_text_model="txt-model", default_vision_model="vision-model")

    captured = []
    provider._chat_json = lambda deployment, system_prompt, user_content, json_mode=False: captured.append(
        {
            "deployment": deployment,
            "system_prompt": system_prompt,
            "user_content": user_content,
            "json_mode": json_mode,
        }
    ) or {"features": "x"}

    assert provider.image_features(["a"], feature_gen=True) == [{"features": "x"}]
    assert captured[-1]["deployment"] == "vision-model"
    assert provider.image_features(["a", "b"], as_set=True, extra_context="ctx") == [{"features": "x"}]
    assert "ADDITIONAL CONTEXT" in captured[-1]["user_content"][-1]["text"]

    assert provider.text_features(["hello"], prompt="prompt", feature_gen=True) == [{"features": "x"}]
    assert captured[-1]["deployment"] == "txt-model"
    assert provider.text_features(["hello"], feature_gen=True) == [{"features": "x"}]
    assert provider.text_features(["hello"], prompt="plain", feature_gen=False) == [{"features": "x"}]
    assert provider.text_features(["hello"], prompt="task", system_prompt="local custom") == [{"features": "x"}]
    assert captured[-1]["system_prompt"] == "local custom"
    assert captured[-1]["user_content"][0]["text"] == "task\n\nTEXT:\nhello"

    assert provider.text_features(["hello"], prompt="task", system_prompt="") == [{"features": "x"}]
    assert captured[-1]["system_prompt"] == ""
    assert captured[-1]["user_content"][0]["text"] == "task\n\nTEXT:\nhello"

    monkeypatch.setattr(local_mod, "HAS_LOCAL_WHISPER", False)
    with pytest.raises(ImportError, match="not installed"):
        provider.transcribe_audio("audio.wav")

    monkeypatch.setattr(local_mod, "HAS_LOCAL_WHISPER", True)

    class BrokenWhisper:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("init failed")

    monkeypatch.setattr(local_mod, "WhisperModel", BrokenWhisper, raising=False)
    provider._whisper_model = None
    with pytest.raises(RuntimeError, match="init failed"):
        provider.transcribe_audio("audio.wav")

    class Segment:
        def __init__(self, text):
            self.text = text

    class WorkingWhisper:
        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, audio_path, beam_size=5):
            return [Segment("hello"), Segment("world")], None

    monkeypatch.setattr(local_mod, "WhisperModel", WorkingWhisper, raising=False)
    provider._whisper_model = None
    assert provider.transcribe_audio("audio.wav") == "hello world"

    class FailingWhisper(WorkingWhisper):
        def transcribe(self, audio_path, beam_size=5):
            raise RuntimeError("oops")

    provider._whisper_model = FailingWhisper()
    with pytest.raises(RuntimeError, match="oops"):
        provider.transcribe_audio("audio.wav")


def test_local_provider_module_can_import_with_fake_faster_whisper(monkeypatch: pytest.MonkeyPatch):
    fake_fw = ModuleType("faster_whisper")
    fake_fw.WhisperModel = object
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
    reloaded = importlib.reload(local_mod)
    assert reloaded.HAS_LOCAL_WHISPER is True
    monkeypatch.delitem(sys.modules, "faster_whisper", raising=False)
    importlib.reload(local_mod)


class _Usage:
    def __init__(self, prompt_tokens=0, completion_tokens=0):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class _Response:
    def __init__(self, usage=None):
        self.usage = usage


class _Tracker(BaseProvider):
    """Bare mixin user — deliberately no __init__, to prove the lazy counter."""


def test_usage_dataclass_reports_totals():
    usage = Usage(calls=2, prompt_tokens=100, completion_tokens=25)
    assert usage.total_tokens == 125
    assert usage.as_dict() == {
        "calls": 2,
        "prompt_tokens": 100,
        "completion_tokens": 25,
        "total_tokens": 125,
    }


def test_record_usage_accumulates_across_calls():
    tracker = _Tracker()
    assert tracker.usage_summary()["calls"] == 0

    tracker._record_usage(_Response(_Usage(100, 25)))
    tracker._record_usage(_Response(_Usage(40, 10)))

    assert tracker.usage_summary() == {
        "calls": 2,
        "prompt_tokens": 140,
        "completion_tokens": 35,
        "total_tokens": 175,
    }


def test_record_usage_counts_calls_without_token_payload():
    tracker = _Tracker()
    tracker._record_usage(_Response(usage=None))
    tracker._record_usage(_Response(_Usage(None, None)))

    summary = tracker.usage_summary()
    assert summary["calls"] == 2
    assert summary["total_tokens"] == 0


def test_reset_usage_clears_counters():
    tracker = _Tracker()
    tracker._record_usage(_Response(_Usage(10, 5)))
    tracker.reset_usage()
    assert tracker.usage_summary() == {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }

def test_usage_counter_can_be_replaced():
    tracker = _Tracker()
    tracker._record_usage(_Response(_Usage(10, 5)))

    tracker._usage = Usage(calls=7, prompt_tokens=1, completion_tokens=2)

    assert tracker.usage_summary() == {
        "calls": 7,
        "prompt_tokens": 1,
        "completion_tokens": 2,
        "total_tokens": 3,
    }

def test_local_provider_raises_a_useful_error_on_an_empty_reply(monkeypatch: pytest.MonkeyPatch):
    """An empty reply must name the cause, not surface as invalid JSON."""
    monkeypatch.setattr(local_mod, "OpenAI", lambda **kwargs: object())
    provider = local_mod.LocalProvider(max_retries=1)

    client, _ = make_chat_client([""])
    provider.client = client

    with pytest.raises(ProviderResponseError, match="empty reply"):
        provider._chat_json("m", "system", [{"type": "text", "text": "u"}], json_mode=True)


def test_explain_empty_reply_names_the_cause_and_the_fix():
    class Message:
        def __init__(self, reasoning=None):
            self.reasoning = reasoning

    class Usage:
        def __init__(self, completion_tokens):
            self.completion_tokens = completion_tokens

    class Response:
        def __init__(self, completion_tokens):
            self.usage = Usage(completion_tokens)

    explain = explain_empty_reply

    # reasoning came back instead of an answer -> point at the instruct tag
    thinking = explain(Response(2048), Message("reasoning..."), "qwen3-vl:32b", 2048)
    assert "reasoning but no answer" in thinking
    assert "qwen3-vl:32b-instruct" in thinking

    # no reasoning field, but the budget ran out -> same conclusion
    exhausted = explain(Response(2048), Message(), "qwen3-vl:32b", 2048)
    assert "all 2048 tokens" in exhausted
    assert "qwen3-vl:32b-instruct" in exhausted

    # already an instruct model -> suggest more room, not another tag
    instruct = explain(Response(2048), Message(), "qwen3-vl:32b-instruct", 2048)
    assert "Raise max_tokens" in instruct
    assert "instruct variant" not in instruct

    # empty for some other reason -> say so rather than guess
    unknown = explain(Response(7), Message(), "qwen3-vl:32b", 2048)
    assert "empty reply after 7 tokens" in unknown


def test_instruct_variant_of_skips_models_that_already_are_one():
    assert instruct_variant_of("qwen3-vl:32b") == "qwen3-vl:32b-instruct"
    assert instruct_variant_of("qwen3-vl:32b-instruct") == ""

def test_openai_provider_raises_a_useful_error_on_an_empty_reply(monkeypatch: pytest.MonkeyPatch):
    """The OpenAI path needs the same explanation as the local one."""
    provider = make_openai_provider(monkeypatch, max_retries=1)

    client, _ = make_chat_client([""])
    provider.client = client

    with pytest.raises(ProviderResponseError, match="empty reply"):
        provider._chat_json("m", "system", [{"type": "text", "text": "u"}], json_mode=True)


def test_openai_provider_surfaces_structured_output_refusals(monkeypatch: pytest.MonkeyPatch):
    provider = make_openai_provider(monkeypatch, max_retries=1, max_completion_tokens=128)

    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=None, refusal="unsafe request"))]
    )
    provider.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: response)
        )
    )

    with pytest.raises(ProviderResponseError, match="Model refused.*unsafe request"):
        provider._chat_json(
            "m",
            "system",
            [{"type": "text", "text": "u"}],
            json_mode=True,
            response_schema={"type": "object", "properties": {}, "additionalProperties": False},
        )


def test_local_provider_json_fallback_does_not_use_up_a_retry(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(local_mod, "BadRequestError", DummyBadRequestError)
    monkeypatch.setattr(local_mod, "OpenAI", lambda **kwargs: object())
    provider = local_mod.LocalProvider(max_retries=1)
    client, create = make_chat_client(
        [
            DummyBadRequestError("json_object response_format not supported"),
            '{"ok": true}',
        ]
    )
    provider.client = client
    assert provider._chat_json("m", "sys", [{"type": "text", "text": "u"}], json_mode=True) == {"ok": True}
    assert len(create.calls) == 2
    assert "response_format" not in create.calls[1]


def test_openai_provider_strips_markdown_fences_and_retries_audio_rate_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(openai_mod.openai, "RateLimitError", DummyRateLimitError)
    monkeypatch.setattr(openai_mod.time, "sleep", lambda _: None)
    provider = make_openai_provider(monkeypatch, max_retries=2)
    provider.client, _ = make_chat_client(['```json\n{"ok": true}\n```'])
    assert provider._chat_json("m", "sys", [{"type": "text", "text": "u"}], json_mode=True) == {"ok": True}

    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(b"wav")
    attempts = {"n": 0}

    def create_audio(model, file):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise DummyRateLimitError()
        return SimpleNamespace(text="retried transcript")

    provider.client = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create_audio)))
    assert provider.transcribe_audio(str(audio_path)) == "retried transcript"
    assert attempts["n"] == 2


@pytest.mark.parametrize(
    "setting, expected",
    [
        (None, ("cpu", "int8")),
        ("cpu", ("cpu", "int8")),
        ("cuda", ("cuda", "float16")),
        ("auto", ("auto", "default")),
        (" AUTO ", ("auto", "default")),
        ("gpu", ("cpu", "int8")),
    ],
)
def test_local_provider_passes_the_whisper_device_setting_on(
    monkeypatch: pytest.MonkeyPatch, setting, expected
):
    monkeypatch.setattr(local_mod, "OpenAI", lambda **kwargs: object())
    monkeypatch.setattr(local_mod, "HAS_LOCAL_WHISPER", True)
    if setting is None:
        monkeypatch.delenv("LOCAL_WHISPER_DEVICE", raising=False)
    else:
        monkeypatch.setenv("LOCAL_WHISPER_DEVICE", setting)
    captured = {}

    class RecordingWhisper:
        def __init__(self, size, device=None, compute_type=None):
            captured["settings"] = (device, compute_type)

        def transcribe(self, audio_path, beam_size=5):
            return [SimpleNamespace(text="ok")], None

    monkeypatch.setattr(local_mod, "WhisperModel", RecordingWhisper, raising=False)

    assert local_mod.LocalProvider().transcribe_audio("audio.wav") == "ok"
    assert captured["settings"] == expected


def _concurrency_probe(release_after: int):
    """Fake _chat_json that records how many requests overlap.

    The first ``release_after`` requests wait for each other at a barrier, so the
    test fails with BrokenBarrierError when requests are sent one by one. Earlier
    texts also finish later, so a result order taken from completion time would
    not match the input order.
    """
    import threading
    import time as time_mod

    state = {"in_flight": 0, "peak": 0}
    lock = threading.Lock()
    barrier = threading.Barrier(release_after, timeout=5) if release_after > 1 else None

    def fake_chat_json(deployment, system_prompt, user_content, json_mode=False):
        index = int(user_content[0]["text"])
        with lock:
            state["in_flight"] += 1
            state["peak"] = max(state["peak"], state["in_flight"])
        if barrier is not None and index < release_after:
            barrier.wait()
        time_mod.sleep(0.01 * max(0, 10 - index))
        with lock:
            state["in_flight"] -= 1
        if index == 99:
            raise RuntimeError("request 99 failed")
        return {"index": index}

    return fake_chat_json, state


def test_local_provider_text_features_sends_requests_concurrently_in_input_order(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(local_mod, "OpenAI", lambda **kwargs: "client")
    provider = local_mod.LocalProvider(default_text_model="txt-model", max_concurrency=3)
    provider._chat_json, state = _concurrency_probe(release_after=3)

    result = provider.text_features([str(i) for i in range(7)])

    assert result == [{"index": i} for i in range(7)]
    assert state["peak"] == 3


def test_local_provider_text_features_is_sequential_by_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(local_mod, "OpenAI", lambda **kwargs: "client")
    provider = local_mod.LocalProvider(default_text_model="txt-model")
    assert provider.max_concurrency == 1
    provider._chat_json, state = _concurrency_probe(release_after=1)

    assert provider.text_features([str(i) for i in range(4)]) == [{"index": i} for i in range(4)]
    assert state["peak"] == 1

    provider.max_concurrency = 4
    assert provider.text_features(["5"]) == [{"index": 5}]
    assert provider.text_features([]) == []


def test_local_provider_text_features_concurrent_error_propagates(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(local_mod, "OpenAI", lambda **kwargs: "client")
    provider = local_mod.LocalProvider(default_text_model="txt-model", max_concurrency=2)
    provider._chat_json, _ = _concurrency_probe(release_after=1)

    with pytest.raises(RuntimeError, match="request 99 failed"):
        provider.text_features(["1", "99", "2"])


@pytest.mark.parametrize("bad_value", [0, -1, True, 2.5, "4"])
def test_local_provider_rejects_invalid_max_concurrency(monkeypatch: pytest.MonkeyPatch, bad_value):
    monkeypatch.setattr(local_mod, "OpenAI", lambda **kwargs: "client")
    with pytest.raises(ValueError, match="max_concurrency must be a positive integer"):
        local_mod.LocalProvider(max_concurrency=bad_value)


def test_record_usage_counts_every_call_from_many_threads(monkeypatch: pytest.MonkeyPatch):
    import threading

    # Switch threads as often as possible to expose unsynchronised += updates.
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        provider = BaseProvider()
        response = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=2, completion_tokens=1))

        def worker():
            for _ in range(2000):
                provider._record_usage(response)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(previous)

    assert provider.usage_summary() == {
        "calls": 16000,
        "prompt_tokens": 32000,
        "completion_tokens": 16000,
        "total_tokens": 48000,
    }
