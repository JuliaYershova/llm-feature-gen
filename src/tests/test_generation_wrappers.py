# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
from __future__ import annotations

import inspect
from pathlib import Path

import pytest

from llm_feature_gen import generate as gen


WRAPPERS = [
    (gen.generate_features_from_tabular, "outputs/discovered_tabular_features.json"),
    (gen.generate_features_from_texts, "outputs/discovered_text_features.json"),
    (gen.generate_features_from_images, "outputs/discovered_image_features.json"),
    (gen.generate_features_from_videos, "outputs/discovered_video_features.json"),
]


@pytest.mark.parametrize(("wrapper", "default_schema"), WRAPPERS)
@pytest.mark.parametrize("how", ["omitted", "positional", "keyword"])
def test_wrappers_forward_schema_and_video_options(monkeypatch, wrapper, default_schema, how):
    signature = inspect.signature(gen.generate_features)
    calls = []

    def fake_generate(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        calls.append(bound.arguments)
        return {"example": "out.csv"}

    monkeypatch.setattr(gen, "generate_features", fake_generate)
    root = Path("data")
    schema = Path("custom.json")
    output = Path("out")
    if how == "omitted":
        result = wrapper(root, output_dir=output)
    elif how == "positional":
        result = wrapper(root, schema, output, None, None, False, "merged.csv", False)
    else:
        result = wrapper(
            root_folder=root,
            discovered_features_path=schema,
            output_dir=output,
            use_audio=False,
            prompt="Custom task",
        )

    assert result == {"example": "out.csv"}
    (call,) = calls
    assert call["root_folder"] == root
    assert call["discovered_features_path"] == (default_schema if how == "omitted" else schema)
    assert call["output_dir"] == output
    assert call["use_audio"] is (how == "omitted")
    assert call["prompt"] == ("Custom task" if how == "keyword" else None)


@pytest.mark.parametrize(("wrapper", "default_schema"), WRAPPERS)
def test_wrappers_expose_the_generic_typed_signature_with_a_schema_default(wrapper, default_schema):
    generic = inspect.signature(gen.generate_features)
    parameters = [
        param.replace(default=default_schema) if name == "discovered_features_path" else param
        for name, param in generic.parameters.items()
    ]
    assert inspect.signature(wrapper) == generic.replace(parameters=parameters)
