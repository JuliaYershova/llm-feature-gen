from pathlib import Path
from PIL import Image
import llm_feature_gen.discover as discover_mod
from llm_feature_gen import (
    discover_features_from_images,
    discover_features_from_tabular,
    discover_features_from_videos,
    discover_features_multiclass_images,
    discover_features_multiclass_tabular,
    discover_features_multiclass_videos,
)


class _FakeProvider:
    def __init__(self):
        self.image_calls = []
        self.text_calls = []

    def image_features(self, image_base64_list, **kwargs):
        self.image_calls.append(list(image_base64_list))
        return [
            {
                "proposed_features": [
                    {
                        "feature": "dominant_color",
                        "description": "Main color in frame",
                        "possible_values": ["red", "blue"],
                    }
                ]
            }
        ]

    def text_features(self, text_list, **kwargs):
        self.text_calls.append(list(text_list))
        return [
            {
                "proposed_features": [
                    {
                        "feature": "sentiment",
                        "description": "Overall tone",
                        "possible_values": ["positive", "negative"],
                    }
                ]
            }
        ]


def test_discover_images_reads_subdirectories_sorted_and_ignores_dirs(tmp_path: Path):
    data_dir = tmp_path / "images"
    (data_dir / "cats").mkdir(parents=True)
    (data_dir / "dogs").mkdir(parents=True)
    (data_dir / "not_a_file.png").mkdir()

    Image.new("RGB", (16, 16), "red").save(data_dir / "cats" / "cat1.png")
    Image.new("RGB", (16, 16), "blue").save(data_dir / "dogs" / "dog1.jpg")

    provider = _FakeProvider()
    result = discover_features_from_images(
        data_dir, provider=provider, output_dir=tmp_path / "out1"
    )
    assert result["proposed_features"][0]["feature"] == "dominant_color"
    assert len(provider.image_calls) == 1
    assert len(provider.image_calls[0]) == 2

    mc_result = discover_features_multiclass_images(
        data_dir,
        classes=["cats", "dogs"],
        provider=_FakeProvider(),
        output_dir=tmp_path / "out2",
    )
    assert mc_result["proposed_features"][0]["feature"] == "dominant_color"


def test_discover_tabular_reads_subdirectories(tmp_path: Path):
    data_dir = tmp_path / "tabular"
    (data_dir / "pos").mkdir(parents=True)
    (data_dir / "neg").mkdir(parents=True)
    (data_dir / "pos" / "a.csv").write_text("text\ngreat item\n", encoding="utf-8")
    (data_dir / "neg" / "b.csv").write_text("text\nbroken item\n", encoding="utf-8")

    provider = _FakeProvider()
    result = discover_features_from_tabular(
        data_dir, text_column="text", provider=provider, output_dir=tmp_path / "out1"
    )
    assert result["proposed_features"][0]["feature"] == "sentiment"
    assert "great item" in provider.text_calls[0][0]
    assert "broken item" in provider.text_calls[0][0]

    mc_result = discover_features_multiclass_tabular(
        data_dir,
        text_column="text",
        classes=["pos", "neg"],
        provider=_FakeProvider(),
        output_dir=tmp_path / "out2",
    )
    assert mc_result["proposed_features"][0]["feature"] == "sentiment"


def test_discover_videos_reads_subdirectories(tmp_path: Path, monkeypatch):
    data_dir = tmp_path / "videos"
    (data_dir / "walk").mkdir(parents=True)
    (data_dir / "run").mkdir(parents=True)
    (data_dir / "fake.mp4").mkdir()
    (data_dir / "walk" / "clip1.mp4").write_bytes(b"fake")
    (data_dir / "run" / "clip2.mov").write_bytes(b"fake")

    seen_paths = []

    def _fake_extract(video_path: str, frame_limit: int = 5):
        seen_paths.append(Path(video_path).name)
        return ["ZmFrZV9mcmFtZQ=="]

    monkeypatch.setattr(discover_mod, "extract_key_frames", _fake_extract)

    provider = _FakeProvider()
    result = discover_features_from_videos(
        data_dir,
        provider=provider,
        use_audio=False,
        output_dir=tmp_path / "out1",
    )
    assert result["proposed_features"][0]["feature"] == "dominant_color"
    assert sorted(seen_paths) == ["clip1.mp4", "clip2.mov"]

    mc_result = discover_features_multiclass_videos(
        data_dir,
        classes=["walk", "run"],
        provider=_FakeProvider(),
        use_audio=False,
        output_dir=tmp_path / "out2",
    )
    assert mc_result["proposed_features"][0]["feature"] == "dominant_color"
