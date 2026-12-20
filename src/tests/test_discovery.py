# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
import json
import stat
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
from PIL import Image

from llm_feature_gen.discover import (
    _save_discovery_result,
    _validate_discovery_result,
    discover_features_from_images,
    discover_features_from_tabular,
    discover_features_from_videos,
    discover_features_from_texts,
)


class FakeProvider:
    """A minimal fake provider that mimics the interface used by discover.py.

    It does not perform any network calls. It only shapes the return value
    the way the real provider does, which is sufficient for unit testing
    the discovery workflow and file I/O.
    """

    def image_features(
        self,
        image_base64_list: List[str],
        prompt: Optional[str] = None,
        as_set: bool = False,
        extra_context: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if as_set:
            # Joint mode returns a single-item list with one dict
            return [
                {
                    "proposed_features": [
                        {"feature": "size", "type": "numeric"},
                        {"feature": "color", "type": "categorical"},
                    ],
                    "count": len(image_base64_list),
                    "has_context": extra_context is not None,
                }
            ]
        # Per-image mode returns one dict per image
        return [
            {"proposed_features": [{"feature": f"feat_{i}", "type": "text"}]}
            for i in range(len(image_base64_list))
        ]


def _make_image(path: Path, size: tuple[int, int] = (16, 16), color=(128, 64, 32)) -> None:
    """Create a small RGB image file for tests."""
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = np.array(color, dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    img.save(path)


@pytest.fixture()
def tmp_images_dir(tmp_path: Path) -> Path:
    """Create a temporary directory populated with a few test images."""
    d = tmp_path / "images"
    d.mkdir()
    _make_image(d / "a.jpg")
    _make_image(d / "b.jpeg")
    _make_image(d / "c.png")
    return d


def test_images_from_folder_as_set_saves_and_returns_first(tmp_images_dir: Path, tmp_path: Path):
    """When as_set=True, the function should return the single dict from the list
    and save the same structure to disk.
    """
    provider = FakeProvider()
    out_dir = tmp_path / "out"

    result = discover_features_from_images(
        str(tmp_images_dir), provider=provider, as_set=True, output_dir=out_dir
    )

    # Return type: dict (first element of the single-item list)
    assert isinstance(result, dict)
    assert "proposed_features" in result
    assert result.get("count") == 3

    # File saved with default name
    out_file = out_dir / "discovered_image_features.json"
    assert out_file.exists()
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert isinstance(saved, list) and len(saved) == 1
    assert saved[0].get("count") == 3


def test_images_from_list_per_image_returns_list_and_saves(tmp_images_dir: Path, tmp_path: Path):
    provider = FakeProvider()
    out_dir = tmp_path / "out"
    image_paths = [str(p) for p in sorted(tmp_images_dir.iterdir()) if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]

    result = discover_features_from_images(
        image_paths, provider=provider, as_set=False, output_dir=out_dir
    )

    # Return type: list with one item per image
    assert isinstance(result, list)
    assert len(result) == len(image_paths)
    assert all("proposed_features" in r for r in result)

    # File saved
    out_file = out_dir / "discovered_image_features.json"
    assert out_file.exists()
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert isinstance(saved, list)
    assert len(saved) == len(image_paths)


def test_raises_on_no_images(tmp_path: Path):
    """An empty folder should raise a ValueError about no images to process."""
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        discover_features_from_images(str(empty_dir), provider=FakeProvider())


def test_raises_on_invalid_path(tmp_path: Path):
    """A non-existent path should raise FileNotFoundError early."""
    bogus = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        discover_features_from_images(str(bogus), provider=FakeProvider())


def test_skips_unreadable_images_then_raises_if_none_loaded(tmp_path: Path):
    """If images cannot be opened, the function should end up raising RuntimeError."""
    d = tmp_path / "badimgs"
    d.mkdir()
    # Create files with image-like extensions but invalid content
    for name in ["x.jpg", "y.jpeg", "z.png"]:
        (d / name).write_bytes(b"not-an-image")

    with pytest.raises(RuntimeError):
        discover_features_from_images(str(d), provider=FakeProvider())


def test_custom_output_filename(tmp_images_dir: Path, tmp_path: Path):
    provider = FakeProvider()
    out_dir = tmp_path / "out"
    custom_name = "my_discovery.json"

    _ = discover_features_from_images(
        str(tmp_images_dir), provider=provider, as_set=True, output_dir=out_dir, output_filename=custom_name
    )

    out_file = out_dir / custom_name
    assert out_file.exists()


# ------------------------------
# Video discovery tests
# ------------------------------

def test_video_discovery_single_file_saves_with_default_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """For a single video file, the default output name should be used.

    We monkeypatch frame extraction and transcription to avoid heavy deps.
    """

    # Create a fake video file
    video_path = tmp_path / "sample.mp4"
    video_path.write_bytes(b"fake-video")

    # Monkeypatch helpers used by the function
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "x")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-02-15")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example")

    def fake_extract_key_frames(_vp: str, frame_limit: int = 5):
        # Return a few base64-like placeholders
        return ["b64frame1", "b64frame2"]

    def fake_extract_audio_track(_vp: str):
        audio_path = tmp_path / "sample.wav"
        audio_path.write_bytes(b"fake-audio")
        return str(audio_path)

    from llm_feature_gen import discover as discover_mod

    monkeypatch.setattr(discover_mod, "extract_key_frames", fake_extract_key_frames)
    monkeypatch.setattr(discover_mod, "extract_audio_track", fake_extract_audio_track)

    provider = FakeProvider()
    provider.transcribe_audio = lambda _path: "this is a transcript with enough length to be included"  # type: ignore[attr-defined]
    out_dir = tmp_path / "out"

    result = discover_features_from_videos(
        str(video_path), provider=provider, output_dir=out_dir, num_frames=3, use_audio=True
    )

    # Should return a dict (single joint call under the hood)
    assert isinstance(result, dict)
    assert result.get("count") == 2
    assert result.get("has_context") is True

    expected_name = out_dir / "discovered_video_features.json"
    assert expected_name.exists()


def test_video_discovery_folder_sampling_and_no_audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Folder with multiple videos: ensure it aggregates frames and skips audio when disabled."""
    folder = tmp_path / "videos"
    folder.mkdir()
    for name in ["a.mp4", "b.mov", "c.avi"]:
        (folder / name).write_bytes(b"fake")

    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "x")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-02-15")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example")

    def fake_extract_key_frames(_vp: str, frame_limit: int = 5):
        return ["f1", "f2", "f3"]

    from llm_feature_gen import discover as discover_mod
    monkeypatch.setattr(discover_mod, "extract_key_frames", fake_extract_key_frames)

    provider = FakeProvider()
    out_dir = tmp_path / "out"

    result = discover_features_from_videos(
        str(folder), provider=provider, output_dir=out_dir, num_frames=3, use_audio=False
    )

    # 3 videos * 3 frames each
    assert isinstance(result, dict)
    assert result.get("count") == 9
    assert result.get("has_context") is False

    # Output filename derived from folder name
    expected_name = out_dir / "discovered_video_features.json"
    assert expected_name.exists()


def test_video_discovery_raises_on_invalid_path(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        discover_features_from_videos(str(tmp_path / "nope.mp4"), provider=FakeProvider())


def test_video_discovery_raises_when_no_videos_in_folder(tmp_path: Path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        discover_features_from_videos(str(empty), provider=FakeProvider())


def test_video_discovery_raises_when_no_frames_extracted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    video_path = tmp_path / "v.mp4"
    video_path.write_bytes(b"fake")

    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "x")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-02-15")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example")

    def fake_extract_key_frames(_vp: str, frame_limit: int = 5):
        return []  # simulate failure to extract frames

    from llm_feature_gen import discover as discover_mod
    monkeypatch.setattr(discover_mod, "extract_key_frames", fake_extract_key_frames)

    with pytest.raises(ValueError):
        discover_features_from_videos(str(video_path), provider=FakeProvider())

def test_discovery_raises_on_error_payload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from llm_feature_gen import discover as disc

    class ErrorProvider:
        def text_features(self, text_list, prompt=None):
            return [{"error": "llama runner crashed"}]

        def image_features(self, image_base64_list, prompt=None, as_set=False, extra_context=None):
            return [{"error": "connection refused"}]

    with pytest.raises(ValueError, match="Provider returned an error"):
        disc.discover_features_from_texts(
            "some raw text",
            provider=ErrorProvider(),
            output_dir=tmp_path / "out",
        )

    d = tmp_path / "imgs"
    d.mkdir()
    _make_image(d / "a.png")
    with pytest.raises(ValueError, match="Provider returned an error"):
        discover_features_from_images(
            str(d),
            provider=ErrorProvider(),
            output_dir=tmp_path / "out",
        )

    monkeypatch.setattr(disc, "extract_key_frames", lambda path, frame_limit=5: ["f1"])
    monkeypatch.setattr(disc, "extract_audio_track", lambda path: None)
    video = tmp_path / "v.mp4"
    video.write_bytes(b"fake")
    with pytest.raises(ValueError, match="Provider returned an error"):
        disc.discover_features_from_videos(
            str(video),
            provider=ErrorProvider(),
            output_dir=tmp_path / "out2",
            use_audio=False,
        )


class _ProviderReturning:
    def __init__(self, result):
        self.result = result

    def text_features(self, texts, **kwargs):
        return self.result


@pytest.mark.parametrize(
    "bad_result",
    [
        [],
        ["not a dict"],
        [{"error": "boom"}],
        [{"proposed_features": []}],
        [{"something_else": 1}],
        [{"proposed_features": "abc"}],
        [{"proposed_features": [{}]}],
        [{"proposed_features": [{"name": "x"}]}],
        [{"proposed_features": [{"feature": "a"}, {}]}],
        [{"proposed_features": [{"feature": "a"}, {"feature": "a"}]}],
        [{"proposed_features": [{"feature": "a", "possible_values": "yes/no"}]}],
        [{"proposed_features": [{"feature": "a", "possible_values": [1, 2]}]}],
    ],
)
def test_failed_discovery_keeps_previous_file(tmp_path: Path, bad_result):
    out_file = tmp_path / "discovered_text_features.json"
    previous = '[{"proposed_features": [{"feature": "topic"}]}]'
    out_file.write_text(previous, encoding="utf-8")

    with pytest.raises(ValueError, match="Discovery failed"):
        discover_features_from_texts(
            ["some text"],
            provider=_ProviderReturning(bad_result),
            output_dir=tmp_path,
        )

    assert out_file.read_text(encoding="utf-8") == previous


def test_unserializable_discovery_keeps_previous_file(tmp_path: Path):
    out_file = tmp_path / "discovered_text_features.json"
    previous = '[{"proposed_features": [{"feature": "topic"}]}]'
    out_file.write_text(previous, encoding="utf-8")

    result = [{"proposed_features": [{"feature": "topic"}], "extra": object()}]

    with pytest.raises(TypeError):
        discover_features_from_texts(
            ["some text"],
            provider=_ProviderReturning(result),
            output_dir=tmp_path,
        )

    assert out_file.read_text(encoding="utf-8") == previous
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("as_set", [True, False])
def test_failed_image_discovery_keeps_previous_file(tmp_images_dir: Path, tmp_path: Path, as_set: bool):
    class EmptyProvider:
        def image_features(self, image_base64_list, **kwargs):
            return [{"proposed_features": []}]

    out_file = tmp_path / "discovered_image_features.json"
    previous = '[{"proposed_features": [{"feature": "topic"}]}]'
    out_file.write_text(previous, encoding="utf-8")

    with pytest.raises(ValueError, match="Discovery failed"):
        discover_features_from_images(
            str(tmp_images_dir), provider=EmptyProvider(), as_set=as_set, output_dir=tmp_path
        )

    assert out_file.read_text(encoding="utf-8") == previous


def test_failed_video_discovery_keeps_previous_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from llm_feature_gen import discover as disc

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not really a video")
    monkeypatch.setattr(disc, "extract_key_frames", lambda *args, **kwargs: ["frame"])

    class EmptyProvider:
        def image_features(self, image_base64_list, **kwargs):
            return [{"proposed_features": []}]

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    out_file = out_dir / "discovered_video_features.json"
    previous = '[{"proposed_features": [{"feature": "topic"}]}]'
    out_file.write_text(previous, encoding="utf-8")

    with pytest.raises(ValueError, match="Discovery failed"):
        discover_features_from_videos(
            str(video), provider=EmptyProvider(), output_dir=out_dir, use_audio=False
        )

    assert out_file.read_text(encoding="utf-8") == previous


def test_failed_per_item_discovery_with_no_result_does_not_save(tmp_images_dir: Path, tmp_path: Path):
    class EmptyProvider:
        def image_features(self, image_base64_list, prompt=None, as_set=False, extra_context=None):
            return []

    with pytest.raises(ValueError, match="Discovery failed"):
        discover_features_from_images(
            str(tmp_images_dir), provider=EmptyProvider(), as_set=False, output_dir=tmp_path / "out"
        )
    assert not (tmp_path / "out").exists()


def test_valid_discovery_replaces_previous_file(tmp_path: Path):
    out_file = tmp_path / "discovered_text_features.json"
    out_file.write_text('[{"proposed_features": [{"feature": "old"}]}]', encoding="utf-8")

    result = [{"proposed_features": [
        {"feature": "topic", "description": "d", "possible_values": ["a", "b"]},
    ]}]

    discover_features_from_texts(
        ["some text"], provider=_ProviderReturning(result), output_dir=tmp_path
    )

    assert json.loads(out_file.read_text(encoding="utf-8")) == result
    assert not list(tmp_path.glob("*.tmp"))


def test_discovery_with_fewer_features_than_min_features_warns_and_keeps_the_result(tmp_path: Path):
    result = [{"proposed_features": [{"feature": "only_one"}]}]

    with pytest.warns(UserWarning, match="1 distinct features, but at least 3 were asked for"):
        discover_features_from_texts(
            ["sample text"],
            provider=_ProviderReturning(result),
            min_features=3,
            output_dir=tmp_path,
        )

    assert json.loads((tmp_path / "discovered_text_features.json").read_text(encoding="utf-8")) == result


@pytest.mark.parametrize("min_features", [None, 1, 2])
def test_discovery_with_enough_features_does_not_warn(tmp_path: Path, min_features):
    result = [{"proposed_features": [{"feature": "a"}, {"feature": "b"}]}]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        discover_features_from_texts(
            ["sample text"],
            provider=_ProviderReturning(result),
            min_features=min_features,
            output_dir=tmp_path,
        )


def test_min_features_is_checked_against_the_smallest_per_item_result():
    results = [
        {"proposed_features": [{"feature": "a"}, {"feature": "b"}, {"feature": "c"}]},
        {"proposed_features": [{"feature": "a"}]},
    ]

    with pytest.warns(UserWarning, match="1 distinct features, but at least 2 were asked for"):
        _validate_discovery_result(results, min_features=2)


def test_saving_a_discovery_result_does_not_touch_another_runs_temp_file(tmp_path: Path):
    out_file = tmp_path / "discovered_text_features.json"
    other_runs_file = tmp_path / "discovered_text_features.json.tmp"
    other_runs_file.write_text("being written by another run", encoding="utf-8")
    (tmp_path / "plain.json").write_text("{}", encoding="utf-8")

    _save_discovery_result([{"proposed_features": [{"feature": "topic"}]}], out_file)

    assert other_runs_file.read_text(encoding="utf-8") == "being written by another run"
    assert json.loads(out_file.read_text(encoding="utf-8"))[0]["proposed_features"][0]["feature"] == "topic"
    assert sorted(p.name for p in tmp_path.glob("*.tmp")) == [other_runs_file.name]
    # the saved schema has the permissions of an ordinary new file, not those of a private temp file
    assert stat.S_IMODE(out_file.stat().st_mode) == stat.S_IMODE((tmp_path / "plain.json").stat().st_mode)


def test_a_failed_save_leaves_the_previous_file_and_no_temp_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out_file = tmp_path / "discovered_text_features.json"
    out_file.write_text("previous", encoding="utf-8")

    def failing_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("llm_feature_gen.discover.os.replace", failing_replace)

    with pytest.raises(OSError, match="disk full"):
        _save_discovery_result([{"proposed_features": [{"feature": "topic"}]}], out_file)

    assert out_file.read_text(encoding="utf-8") == "previous"
    assert not list(tmp_path.glob("*.tmp"))


def test_tabular_discovery_with_fewer_features_than_min_features_warns(tmp_path: Path):
    csv_path = tmp_path / "records.csv"
    csv_path.write_text("row_text\nalpha\nbeta\n", encoding="utf-8")
    result = [{"proposed_features": [{"feature": "only_one", "possible_values": ["a", "b"]}]}]

    with pytest.warns(UserWarning, match="1 distinct features, but at least 4 were asked for"):
        discovered = discover_features_from_tabular(
            csv_path,
            text_column="row_text",
            provider=_ProviderReturning(result),
            min_features=4,
            output_dir=tmp_path / "out",
        )

    assert discovered == result[0]
    assert json.loads((tmp_path / "out" / "discovered_tabular_features.json").read_text(encoding="utf-8")) == result

