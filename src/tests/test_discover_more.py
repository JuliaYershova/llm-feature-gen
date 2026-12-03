# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
import pytest

from llm_feature_gen import discover as discover_mod


class TextProvider:
    def __init__(self) -> None:
        self.calls = []

    def text_features(self, text_list, prompt=None, system_prompt=None):
        self.calls.append({"texts": list(text_list), "prompt": prompt, "system_prompt": system_prompt})
        return [{"proposed_features": [{"feature": "x"}]} for _ in text_list]


class ImageProvider:
    def __init__(self) -> None:
        self.calls = []

    def image_features(self, image_base64_list, prompt=None, as_set=False, extra_context=None, system_prompt=None):
        self.calls.append(
            {
                "images": list(image_base64_list),
                "prompt": prompt,
                "as_set": as_set,
                "extra_context": extra_context,
                "system_prompt": system_prompt,
            }
        )
        return [{"proposed_features": [{"feature": "img"}]} for _ in image_base64_list] if not as_set else [{"proposed_features": [{"feature": "img"}]}]


def test_discover_texts_from_file_and_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    provider = TextProvider()

    text_file = tmp_path / "doc.txt"
    text_file.write_text("ignored", encoding="utf-8")
    monkeypatch.setattr(discover_mod, "extract_text_from_file", lambda path: ["one", "two"])

    result = discover_mod.discover_features_from_texts(text_file, provider=provider, as_set=True, output_dir=tmp_path / "out1")
    assert "proposed_features" in result
    assert provider.calls[0]["texts"] == ["one\n\n---\n\ntwo"]

    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "a.txt").write_text("a", encoding="utf-8")
    (folder / "b.bin").write_text("b", encoding="utf-8")
    (folder / "nested").mkdir()

    def fake_extract(path: Path):
        if path.suffix == ".bin":
            raise ValueError("unsupported")
        return [path.stem]

    monkeypatch.setattr(discover_mod, "extract_text_from_file", fake_extract)
    result = discover_mod.discover_features_from_texts(folder, provider=provider, as_set=False, output_dir=tmp_path / "out2")
    assert isinstance(result, list)
    assert provider.calls[-1]["texts"] == ["a"]

    custom_file = tmp_path / "custom.txt"
    custom_file.write_text("x", encoding="utf-8")
    monkeypatch.setattr(discover_mod, "extract_text_from_file", lambda path: ["single"])
    discover_mod.discover_features_from_texts(
        custom_file,
        provider=provider,
        as_set=True,
        output_dir=tmp_path / "out3",
        output_filename="custom_text.json",
    )
    assert (tmp_path / "out3" / "custom_text.json").exists()

    raw_text_result = discover_mod.discover_features_from_texts(
        "fresh basil, bright acidity, and chewy crust",
        provider=provider,
        as_set=False,
        output_dir=tmp_path / "out4",
    )
    assert isinstance(raw_text_result, list)
    assert provider.calls[-1]["texts"] == ["fresh basil, bright acidity, and chewy crust"]

    file_result = discover_mod.discover_features_from_texts(
        str(custom_file),
        provider=provider,
        as_set=True,
        output_dir=tmp_path / "out5",
    )
    assert "proposed_features" in file_result

    monkeypatch.setattr(discover_mod, "extract_text_from_file", fake_extract)
    folder_result = discover_mod.discover_features_from_texts(
        str(folder),
        provider=provider,
        as_set=False,
        output_dir=tmp_path / "out6",
    )
    assert isinstance(folder_result, list)


def test_discover_texts_allows_custom_min_features(tmp_path: Path):
    provider = TextProvider()

    discover_mod.discover_features_from_texts(
        "raw text",
        provider=provider,
        min_features=3,
        output_dir=tmp_path / "out",
    )

    assert "Provide at least 3 distinct features." in provider.calls[0]["prompt"]
    assert "Provide at least 10 distinct features." not in provider.calls[0]["prompt"]
    assert '"proposed_features"' in provider.calls[0]["prompt"]

    with pytest.raises(ValueError, match="min_features"):
        discover_mod.discover_features_from_texts(
            "raw text",
            provider=provider,
            min_features=0,
            output_dir=tmp_path / "bad",
        )


def test_discovery_forwards_custom_system_prompt(tmp_path: Path):
    text_provider = TextProvider()
    discover_mod.discover_features_from_texts(
        "raw text",
        provider=text_provider,
        output_dir=tmp_path / "text_out",
        system_prompt="custom discovery system",
    )
    assert text_provider.calls[0]["system_prompt"] == "custom discovery system"

    image_path = tmp_path / "one.png"
    from PIL import Image
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(image_path)

    image_provider = ImageProvider()
    discover_mod.discover_features_from_images(
        image_path,
        provider=image_provider,
        output_dir=tmp_path / "image_out",
        system_prompt="custom vision discovery system",
    )
    assert image_provider.calls[0]["system_prompt"] == "custom vision discovery system"


def test_discovery_passes_schema_to_schema_capable_provider(tmp_path: Path):
    class SchemaTextProvider:
        supports_response_schema = True

        def __init__(self):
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
            return [{"proposed_features": [{"feature": "x"}]}]

    provider = SchemaTextProvider()
    discover_mod.discover_features_from_texts(
        "raw text",
        prompt="custom prompt without magic schema key",
        provider=provider,
        output_dir=tmp_path / "schema_out",
    )

    assert provider.calls[0]["response_schema"] is discover_mod.FEATURE_DISCOVERY_SCHEMA


def test_discover_texts_warns_and_errors_when_only_file_is_empty(tmp_path: Path):
    provider = TextProvider()
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")

    with pytest.warns(UserWarning, match="empty.txt.*empty or contains only whitespace"):
        with pytest.raises(ValueError, match="No non-empty text inputs"):
            discover_mod.discover_features_from_texts(
                empty_file,
                provider=provider,
                output_dir=tmp_path / "out",
            )

    assert provider.calls == []


def test_discover_texts_warns_and_skips_whitespace_only_file_in_folder(tmp_path: Path):
    provider = TextProvider()
    folder = tmp_path / "texts"
    folder.mkdir()
    (folder / "valid.txt").write_text("useful content", encoding="utf-8")
    (folder / "blank.txt").write_text(" \n\t ", encoding="utf-8")

    with pytest.warns(UserWarning, match="blank.txt.*empty or contains only whitespace"):
        discover_mod.discover_features_from_texts(
            folder,
            provider=provider,
            as_set=False,
            output_dir=tmp_path / "out",
        )

    assert provider.calls[0]["texts"] == ["useful content"]


def test_discover_texts_warns_and_errors_when_raw_input_is_whitespace_only(tmp_path: Path):
    provider = TextProvider()

    with pytest.warns(UserWarning, match="text input.*empty or contains only whitespace"):
        with pytest.raises(ValueError, match="No non-empty text inputs"):
            discover_mod.discover_features_from_texts(
                " \n\t ",
                provider=provider,
                output_dir=tmp_path / "out",
            )

    assert provider.calls == []


def test_discover_texts_warns_and_errors_when_multiple_inputs_are_empty(tmp_path: Path):
    provider = TextProvider()

    with pytest.warns(UserWarning) as warnings:
        with pytest.raises(ValueError, match="No non-empty text inputs"):
            discover_mod.discover_features_from_texts(
                ["", " \n\t"],
                provider=provider,
                output_dir=tmp_path / "out",
            )

    warning_messages = [str(warning.message) for warning in warnings]
    assert any("text input at index 0" in message for message in warning_messages)
    assert any("text input at index 1" in message for message in warning_messages)
    assert provider.calls == []


def test_discover_texts_filters_blank_chunks_from_supported_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    provider = TextProvider()
    text_file = tmp_path / "doc.txt"
    text_file.write_text("ignored", encoding="utf-8")
    monkeypatch.setattr(discover_mod, "extract_text_from_file", lambda path: ["", "kept", " \n"])

    discover_mod.discover_features_from_texts(
        text_file,
        provider=provider,
        as_set=False,
        output_dir=tmp_path / "out",
    )

    assert provider.calls[0]["texts"] == ["kept"]


def test_discover_texts_error_paths_and_invalid_special_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(FileNotFoundError):
        discover_mod.discover_features_from_texts(tmp_path / "missing.txt", provider=TextProvider())

    with pytest.raises(FileNotFoundError):
        discover_mod.discover_features_from_texts("missing.txt", provider=TextProvider())

    with pytest.raises(ValueError):
        discover_mod.discover_features_from_texts([], provider=TextProvider())

    class FakePath:
        def __init__(self, raw):
            self.raw = raw

        def exists(self):
            return True

        def is_file(self):
            return False

        def is_dir(self):
            return False

        def __str__(self):
            return self.raw

    monkeypatch.setattr(discover_mod, "Path", FakePath)
    with pytest.raises(ValueError):
        discover_mod.discover_features_from_texts(FakePath("weird.txt"), provider=TextProvider())

    monkeypatch.setattr(discover_mod, "Path", FakePath)
    with pytest.raises(ValueError):
        discover_mod.discover_features_from_texts("./weird.txt", provider=TextProvider())


def test_discover_images_single_file_and_video_edge_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    img_path = tmp_path / "one.png"
    from PIL import Image
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(img_path)

    image_provider = ImageProvider()
    result = discover_mod.discover_features_from_images(
        img_path,
        provider=image_provider,
        as_set=True,
        output_dir=tmp_path / "imgout",
        min_features=4,
    )
    assert "proposed_features" in result
    assert len(image_provider.calls[0]["images"]) == 1
    assert "Provide at least 4 distinct features." in image_provider.calls[0]["prompt"]

    with pytest.raises(ValueError, match="min_features"):
        discover_mod.discover_features_from_images(
            img_path,
            provider=image_provider,
            output_dir=tmp_path / "badimgout",
            min_features=0,
        )

    default_text_provider = TextProvider()
    monkeypatch.setattr(discover_mod, "OpenAIProvider", lambda: default_text_provider)
    discover_mod.discover_features_from_texts(["raw"], output_dir=tmp_path / "textout")
    assert default_text_provider.calls

    video_provider = ImageProvider()
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"audio")

    frames_map = {
        "good1.mp4": ["f1"] * 3,
        "good2.mp4": ["f2"] * 3,
    }

    def fake_extract_frames(path: str, frame_limit: int = 5):
        name = Path(path).name
        if name == "bad.mp4":
            raise RuntimeError("boom")
        return frames_map[name]

    def fake_extract_audio(path: str):
        if Path(path).name == "good2.mp4":
            raise RuntimeError("audio-bad")
        return str(audio_path)

    downsample_calls = []
    monkeypatch.setattr(discover_mod, "extract_key_frames", fake_extract_frames)
    monkeypatch.setattr(discover_mod, "extract_audio_track", fake_extract_audio)
    monkeypatch.setattr(discover_mod, "downsample_batch", lambda frames, target: downsample_calls.append((list(frames), target)) or frames[:target])
    monkeypatch.setattr(discover_mod.random, "sample", lambda seq, k: list(seq)[:k])

    video_dir = tmp_path / "videos"
    video_dir.mkdir()
    for name in ["bad.mp4", "good1.mp4", "good2.mp4"]:
        (video_dir / name).write_bytes(b"video")

    result = discover_mod.discover_features_from_videos(
        video_dir,
        provider=video_provider,
        as_set=False,
        output_dir=tmp_path / "vidout",
        max_videos_to_sample=2,
        max_total_frames_payload=2,
        min_features=6,
    )
    assert isinstance(result, list)
    assert video_provider.calls[0]["as_set"] is False
    assert downsample_calls
    assert "Provide at least 6 distinct features." in video_provider.calls[0]["prompt"]

    list_provider = ImageProvider()
    monkeypatch.setattr(discover_mod, "OpenAIProvider", lambda: list_provider)
    monkeypatch.setattr(discover_mod, "extract_key_frames", lambda path, frame_limit=5: ["x"])
    monkeypatch.setattr(discover_mod, "extract_audio_track", lambda path: str(audio_path))
    result = discover_mod.discover_features_from_videos(
        [str(video_dir / "good1.mp4")],
        as_set=False,
        use_audio=False,
        output_dir=tmp_path / "vidout2",
    )
    assert isinstance(result, list)
    assert list_provider.calls[0]["images"] == ["x"]

    short_provider = ImageProvider()

    def short_transcribe(_path: str) -> str:
        return "short"

    short_provider.transcribe_audio = short_transcribe  # type: ignore[attr-defined]
    monkeypatch.setattr(discover_mod, "extract_key_frames", lambda path, frame_limit=5: ["x"])
    monkeypatch.setattr(discover_mod, "extract_audio_track", lambda path: str(audio_path))
    discover_mod.discover_features_from_videos(
        str(video_dir / "good1.mp4"),
        provider=short_provider,
        output_dir=tmp_path / "vidout3",
        output_filename="custom_video.json",
    )
    assert (tmp_path / "vidout3" / "custom_video.json").exists()


def test_discover_videos_warns_when_provider_has_no_transcriber(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    provider = ImageProvider()
    video_path = tmp_path / "solo.mp4"
    video_path.write_bytes(b"video")
    audio_path = tmp_path / "solo.wav"
    audio_path.write_bytes(b"audio")

    monkeypatch.setattr(discover_mod, "extract_key_frames", lambda path, frame_limit=5: ["frame"])
    monkeypatch.setattr(discover_mod, "extract_audio_track", lambda path: str(audio_path))

    result = discover_mod.discover_features_from_videos(
        video_path,
        provider=provider,
        use_audio=True,
        output_dir=tmp_path / "warnout",
    )
    assert "proposed_features" in result


def test_discover_videos_seeded_sampling_is_reproducible(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    video_dir = tmp_path / "seeded_videos"
    video_dir.mkdir()
    for name in ["a.mp4", "b.mp4", "c.mp4", "d.mp4", "e.mp4", "f.mp4"]:
        (video_dir / name).write_bytes(b"video")

    monkeypatch.setattr(
        discover_mod,
        "extract_key_frames",
        lambda path, frame_limit=5: [Path(path).stem],
    )

    provider_one = ImageProvider()
    provider_two = ImageProvider()

    discover_mod.discover_features_from_videos(
        video_dir,
        provider=provider_one,
        as_set=False,
        use_audio=False,
        max_videos_to_sample=3,
        max_total_frames_payload=10,
        random_seed=11,
        output_dir=tmp_path / "seeded_out1",
    )
    discover_mod.discover_features_from_videos(
        video_dir,
        provider=provider_two,
        as_set=False,
        use_audio=False,
        max_videos_to_sample=3,
        max_total_frames_payload=10,
        random_seed=11,
        output_dir=tmp_path / "seeded_out2",
    )

    assert provider_one.calls[0]["images"] == provider_two.calls[0]["images"]


def test_discover_videos_handles_frame_errors_and_short_transcripts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bad_video = tmp_path / "bad.mp4"
    good_video = tmp_path / "good.mp4"
    bad_video.write_bytes(b"video")
    good_video.write_bytes(b"video")
    audio_path = tmp_path / "short.wav"
    audio_path.write_bytes(b"audio")

    def fake_extract_frames(path: str, frame_limit: int = 5):
        if Path(path).name == "bad.mp4":
            raise RuntimeError("frame failure")
        return ["good-frame"]

    monkeypatch.setattr(discover_mod, "extract_key_frames", fake_extract_frames)
    monkeypatch.setattr(discover_mod, "extract_audio_track", lambda path: str(audio_path))

    class ShortTranscriptProvider(ImageProvider):
        def transcribe_audio(self, audio_path: str) -> str:
            return "short"

    provider = ShortTranscriptProvider()

    result = discover_mod.discover_features_from_videos(
        [str(bad_video), str(good_video)],
        provider=provider,
        use_audio=True,
        as_set=False,
        output_dir=tmp_path / "shortcase",
    )

    assert isinstance(result, list)
    assert provider.calls[0]["images"] == ["good-frame"]
    assert provider.calls[0]["extra_context"] is None


def test_discover_videos_handles_audio_processing_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    video_path = tmp_path / "audio_fail.mp4"
    video_path.write_bytes(b"video")
    audio_path = tmp_path / "audio_fail.wav"
    audio_path.write_bytes(b"audio")

    monkeypatch.setattr(discover_mod, "extract_key_frames", lambda path, frame_limit=5: ["frame-a", "frame-b"])
    monkeypatch.setattr(discover_mod, "extract_audio_track", lambda path: str(audio_path))

    class BrokenTranscriptProvider(ImageProvider):
        def transcribe_audio(self, audio_path: str) -> str:
            raise RuntimeError("transcription failed")

    provider = BrokenTranscriptProvider()

    result = discover_mod.discover_features_from_videos(
        video_path,
        provider=provider,
        use_audio=True,
        as_set=False,
        output_dir=tmp_path / "audiofailout",
    )

    assert isinstance(result, list)
    assert provider.calls[0]["images"] == ["frame-a", "frame-b"]
    assert provider.calls[0]["extra_context"] is None
    assert not audio_path.exists()


def test_discover_tabular_supports_multiple_formats_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    folder = tmp_path / "tabular"
    folder.mkdir()
    for name in ["a.csv", "b.xlsx", "c.parquet", "d.json", "e.bin"]:
        (folder / name).write_text("x", encoding="utf-8")

    calls = []

    def fake_read_csv(path, sep=","):
        calls.append(("csv", sep))
        if sep == ",":
            raise ValueError("fallback")
        return pd.DataFrame({"text": ["c1", "c2"]})

    monkeypatch.setattr(pd, "read_csv", fake_read_csv)
    monkeypatch.setattr(pd, "read_excel", lambda path: pd.DataFrame({"text": ["x1"]}))
    monkeypatch.setattr(pd, "read_parquet", lambda path: pd.DataFrame({"text": ["p1"]}))
    monkeypatch.setattr(pd, "read_json", lambda path: pd.DataFrame({"text": ["j1"]}))

    captured = {}

    def fake_discover_texts(
        texts_or_file,
        prompt,
        provider,
        as_set,
        output_dir,
        output_filename,
        system_prompt=None,
    ):
        captured["texts"] = texts_or_file
        captured["output_filename"] = output_filename
        captured["prompt"] = prompt
        captured["system_prompt"] = system_prompt
        return {"ok": True}

    monkeypatch.setattr(discover_mod, "discover_features_from_texts", fake_discover_texts)

    result = discover_mod.discover_features_from_tabular(
        file_or_folder=folder,
        text_column="text",
        provider=TextProvider(),
        max_rows=3,
        min_features=7,
        random_seed=0,
    )
    assert result == {"ok": True}
    # max_rows samples from all files and keeps their order; it no longer means "the first rows"
    all_texts = ["c1", "c2", "x1", "p1", "j1"]
    assert len(captured["texts"]) == 3
    assert captured["texts"] == [text for text in all_texts if text in captured["texts"]]
    assert captured["output_filename"] == "discovered_tabular_features.json"
    assert "at least 7 distinct features" in captured["prompt"]
    assert calls == [("csv", ","), ("csv", ";")]

    subdir = folder / "subdir"
    subdir.mkdir()
    monkeypatch.setattr(pd, "read_csv", lambda path, sep=",": pd.DataFrame({"text": ["kept"]}))
    result = discover_mod.discover_features_from_tabular(
        file_or_folder=folder,
        text_column="text",
        provider=TextProvider(),
    )
    assert result == {"ok": True}
    assert captured["texts"] == ["kept", "x1", "p1", "j1"]

    with pytest.raises(FileNotFoundError):
        discover_mod.discover_features_from_tabular(tmp_path / "missing.csv", text_column="text", provider=TextProvider())

    single = tmp_path / "single.csv"
    single.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr(pd, "read_csv", lambda path, sep=",": pd.DataFrame({"other": ["x"]}))
    with pytest.raises(ValueError):
        discover_mod.discover_features_from_tabular(single, text_column="text", provider=TextProvider())

    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "a.bin").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError):
        discover_mod.discover_features_from_tabular(bad, text_column="text", provider=TextProvider())

    class FakePath:
        def __init__(self, raw):
            self.raw = raw

        def exists(self):
            return True

        def is_file(self):
            return False

        def is_dir(self):
            return False

        def __str__(self):
            return self.raw

    monkeypatch.setattr(discover_mod, "Path", FakePath)
    with pytest.raises(ValueError):
        discover_mod.discover_features_from_tabular("odd", text_column="text", provider=TextProvider())


def test_discover_functions_pass_custom_prompt_through_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A user-supplied prompt is sent verbatim; no default is built and no patching happens."""
    custom = "My fully custom discovery prompt."

    text_provider = TextProvider()
    discover_mod.discover_features_from_texts(
        "raw text",
        prompt=custom,
        provider=text_provider,
        output_dir=tmp_path / "t",
    )
    assert text_provider.calls[0]["prompt"] == custom

    from PIL import Image
    img_path = tmp_path / "one.png"
    Image.new("RGB", (8, 8), color=(1, 2, 3)).save(img_path)
    image_provider = ImageProvider()
    discover_mod.discover_features_from_images(
        img_path,
        prompt=custom,
        provider=image_provider,
        output_dir=tmp_path / "i",
    )
    assert image_provider.calls[0]["prompt"] == custom

    monkeypatch.setattr(discover_mod, "extract_key_frames", lambda path, frame_limit: [b"f1", b"f2"])
    monkeypatch.setattr(discover_mod, "downsample_batch", lambda frames, target: frames[:target])
    video_path = tmp_path / "v.mp4"
    video_path.write_bytes(b"video")
    video_provider = ImageProvider()
    discover_mod.discover_features_from_videos(
        [str(video_path)],
        prompt=custom,
        provider=video_provider,
        use_audio=False,
        output_dir=tmp_path / "v",
    )
    assert video_provider.calls[0]["prompt"] == custom

    csv_path = tmp_path / "data.csv"
    csv_path.write_text("text\nrow1\nrow2\n", encoding="utf-8")
    tabular_provider = TextProvider()
    discover_mod.discover_features_from_tabular(
        file_or_folder=csv_path,
        text_column="text",
        prompt=custom,
        provider=tabular_provider,
        output_dir=tmp_path / "tab",
    )
    assert tabular_provider.calls[0]["prompt"] == custom

def test_custom_prompt_can_use_the_same_placeholders(tmp_path: Path):
    """A caller-supplied prompt is treated as a template, so min_features and
    num_classes still apply when it uses the placeholders."""
    provider = TextProvider()
    discover_mod.discover_features_from_texts(
        "raw text",
        prompt="Split {n_classes} groups:\n{class_list}\nGive {min_features} features.",
        provider=provider,
        num_classes=3,
        min_features=25,
        output_dir=tmp_path / "out",
    )
    assert provider.calls[0]["prompt"] == (
        "Split 3 groups:\n  - category_1\n  - category_2\n  - category_3\nGive 25 features."
    )


def test_custom_prompt_without_placeholders_rejects_options_it_cannot_apply(tmp_path: Path):
    """Without placeholders the prompt goes out verbatim, so those options
    would be silently dropped; raise instead."""
    with pytest.raises(ValueError, match="min_features cannot be applied"):
        discover_mod.discover_features_from_texts(
            "raw text", prompt="plain custom prompt", provider=TextProvider(), min_features=25,
        )

    with pytest.raises(ValueError, match="num_classes and min_features cannot be applied"):
        discover_mod.discover_features_from_texts(
            "raw text", prompt="plain custom prompt", provider=TextProvider(),
            num_classes=3, min_features=25,
        )

    csv_path = tmp_path / "data.csv"
    csv_path.write_text("text\nrow1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="num_classes cannot be applied"):
        discover_mod.discover_features_from_tabular(
            file_or_folder=csv_path, text_column="text", prompt="plain custom prompt",
            provider=TextProvider(), num_classes=4,
        )


def _rows_sent_to_discovery(provider: TextProvider) -> list:
    """Split the single joint discovery request back into the rows it contains."""
    assert len(provider.calls) == 1
    (combined,) = provider.calls[0]["texts"]
    return combined.split("\n\n---\n\n")


def _write_class_files(folder: Path, rows_per_class: int = 50) -> list:
    folder.mkdir()
    rows = []
    for label in ["computer", "mobile"]:
        texts = [f"{label} record {i}" for i in range(rows_per_class)]
        pd.DataFrame({"text": texts}).to_csv(folder / f"{label}.csv", index=False)
        rows.extend(texts)
    return rows


def test_discover_tabular_max_rows_samples_every_file_not_only_the_first(tmp_path: Path):
    all_rows = _write_class_files(tmp_path / "by_class")
    provider = TextProvider()
    random.seed(0)  # default call without random_seed, made deterministic for the test

    discover_mod.discover_features_from_tabular(
        tmp_path / "by_class",
        text_column="text",
        provider=provider,
        max_rows=20,
        output_dir=tmp_path / "out",
    )

    sent = _rows_sent_to_discovery(provider)
    assert len(sent) == 20
    assert any(row.startswith("computer") for row in sent)
    assert any(row.startswith("mobile") for row in sent)
    # a subset of the input rows, in their original order
    assert sent == [row for row in all_rows if row in sent]


def test_discover_tabular_max_rows_sample_is_reproducible_with_seed(tmp_path: Path):
    _write_class_files(tmp_path / "by_class")
    samples = []
    for seed in [7, 7, 8]:
        provider = TextProvider()
        discover_mod.discover_features_from_tabular(
            tmp_path / "by_class",
            text_column="text",
            provider=provider,
            max_rows=10,
            random_seed=seed,
            output_dir=tmp_path / "out",
        )
        samples.append(_rows_sent_to_discovery(provider))

    assert samples[0] == samples[1]
    assert samples[0] != samples[2]


def test_discover_tabular_max_rows_at_least_dataset_size_keeps_all_rows(tmp_path: Path):
    all_rows = _write_class_files(tmp_path / "by_class", rows_per_class=3)
    provider = TextProvider()

    discover_mod.discover_features_from_tabular(
        tmp_path / "by_class",
        text_column="text",
        provider=provider,
        max_rows=6,
        output_dir=tmp_path / "out",
    )

    assert _rows_sent_to_discovery(provider) == all_rows
