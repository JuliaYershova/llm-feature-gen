# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from PIL import Image

from llm_feature_gen import (
    auto_discover_features,
    auto_generate_features,
    detect_input_type,
)


class FixtureProvider:
    """Return fixed values and record which provider method was used."""

    def __init__(self):
        self.calls = []
        self.text_inputs = []

    def _reply(self, mode, prompt):
        self.calls.append(mode)
        if "DISCOVERED_FEATURES_SPEC:" in prompt:
            return [{"example_feature": "present"}]
        return [{"proposed_features": [{
            "feature": "example_feature",
            "description": "A predictable value for exercising the export.",
            "possible_values": ["present", "missing"],
        }]}]

    def text_features(self, texts, prompt=None, **options):
        self.text_inputs.extend(texts)
        return self._reply("text", prompt)

    def image_features(self, image_base64_list, prompt=None, **options):
        return self._reply("image", prompt)


class AutoFeaturesTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def _check_export(self, input_type, filename, write_input):
        train = self.root / input_type / "train"
        test = self.root / input_type / "test"
        output = self.root / input_type / "output"
        for split in (train, test):
            folder = split / "0"
            folder.mkdir(parents=True)
            write_input(folder / filename)

        provider = FixtureProvider()
        self.assertEqual(detect_input_type(train), input_type)
        auto_discover_features(train, provider=provider, output_dir=output, min_features=1)
        schema_path = output / f"discovered_{input_type}_features.json"
        self.assertTrue(schema_path.is_file())
        paths = auto_generate_features(
            test, schema_path, provider=provider, output_dir=output,
        )
        with Path(paths["__merged__"]).open(newline="", encoding="utf-8") as file:
            records = list(csv.DictReader(file))
        mode = "text" if input_type in ("text", "tabular") else "image"
        self.assertEqual(provider.calls, [mode, mode])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["Class"], "0")
        self.assertEqual(records[0]["example_feature"], "present")

    def test_text_discovery_and_generation(self):
        self._check_export(
            "text", "sample.txt", lambda path: path.write_text("A short note", encoding="utf-8"),
        )

    def test_tabular_discovery_and_generation(self):
        self._check_export(
            "tabular", "sample.csv",
            lambda path: pd.DataFrame({"text": ["Age: 35"]}).to_csv(path, index=False),
        )

    def test_image_discovery_and_generation(self):
        self._check_export(
            "image", "sample.png", lambda path: Image.new("RGB", (32, 32)).save(path),
        )

    def test_video_uses_frames_without_audio(self):
        # Místo dekódování používáme pevné testovací snímky.
        with (
            patch("llm_feature_gen.discover.extract_key_frames", return_value=["frame"]) as discovery,
            patch("llm_feature_gen.generate.extract_key_frames", return_value=["frame"]) as generation,
            patch("llm_feature_gen.discover.extract_audio_track") as discovery_audio,
            patch("llm_feature_gen.generate.extract_audio_track") as generation_audio,
        ):
            self._check_export("video", "sample.mp4", lambda path: path.touch())
        self.assertEqual(discovery.call_args.kwargs["frame_limit"], 5)
        self.assertEqual(generation.call_args.kwargs["frame_limit"], 5)
        discovery_audio.assert_not_called()
        generation_audio.assert_not_called()

    def test_rejects_mixed_and_empty_inputs(self):
        with self.assertRaisesRegex(ValueError, "No input files"):
            detect_input_type(self.root)
        (self.root / "sample.csv").touch()
        (self.root / "sample.png").touch()
        with self.assertRaisesRegex(ValueError, "one input type"):
            detect_input_type(self.root)

    def test_rejects_unsupported_and_missing_inputs(self):
        unsupported = self.root / "sample.bin"
        unsupported.touch()
        with self.assertRaisesRegex(ValueError, "Unsupported input"):
            detect_input_type(unsupported)
        with self.assertRaises(FileNotFoundError):
            detect_input_type(self.root / "missing.csv")

    def test_tabular_subfolders_keep_duplicate_names_and_custom_column(self):
        train = self.root / "train"
        for label, text in (("0", "Short flight"), ("1", "Long flight")):
            path = train / label / "same.csv"
            path.parent.mkdir(parents=True)
            pd.DataFrame({"review": [text], "label": [label]}).to_csv(path, index=False)
        (train / ".DS_Store").touch()
        provider = FixtureProvider()
        # Ověříme kopii pro systémy, které nepovolí symbolické odkazy.
        with patch("pathlib.Path.symlink_to", side_effect=PermissionError):
            auto_discover_features(
                train, text_column="review", provider=provider,
                output_dir=self.root / "output",
            )
        self.assertEqual(provider.text_inputs, ["Short flight\n\n---\n\nLong flight"])

    def test_tabular_generation_uses_custom_column(self):
        test = self.root / "test"
        folder = test / "0"
        folder.mkdir(parents=True)
        path = folder / "sample.csv"
        pd.DataFrame({"review": ["Only this text should be sent"], "label": ["0"]}).to_csv(
            path, index=False,
        )
        provider = FixtureProvider()
        output = self.root / "output"
        auto_discover_features(path, text_column="review", provider=provider, output_dir=output)
        result = auto_generate_features(
            test, output / "discovered_tabular_features.json",
            text_column="review", provider=provider, output_dir=output,
        )
        self.assertTrue(Path(result["__merged__"]).is_file())
        self.assertEqual(provider.text_inputs, ["Only this text should be sent"] * 2)

    def test_json_manifest_makes_image_folder_mixed(self):
        (self.root / "manifest.json").touch()
        (self.root / "sample.png").touch()
        with self.assertRaisesRegex(ValueError, "one input type"):
            detect_input_type(self.root)

    def test_generation_requires_a_class_folder_root(self):
        path = self.root / "sample.csv"
        path.touch()
        with self.assertRaises(NotADirectoryError):
            auto_generate_features(path, self.root / "schema.json")

    def test_generation_rejects_invalid_class_layout(self):
        schema = self.root / "schema.json"
        with self.assertRaisesRegex(ValueError, "once"):
            auto_generate_features(self.root, schema, classes=["0", "0"])
        with self.assertRaisesRegex(ValueError, "class folder name"):
            auto_generate_features(self.root, schema, classes=[".."])
        with self.assertRaises(FileNotFoundError):
            auto_generate_features(self.root, schema, classes=["missing"])
        folder = self.root / "0" / "nested"
        folder.mkdir(parents=True)
        (folder / "sample.csv").touch()
        with self.assertRaisesRegex(ValueError, "directly in the class folder"):
            auto_generate_features(self.root, schema, classes=["0"])

    def test_media_sampling_uses_a_stable_limit(self):
        for suffix, function, option in (
            (".png", "discover_features_from_images", "max_images_to_sample"),
            (".mp4", "discover_features_from_videos", "max_videos_to_sample"),
        ):
            with self.subTest(suffix=suffix):
                folder = self.root / suffix.removeprefix(".")
                folder.mkdir()
                for index in range(6):
                    (folder / f"clip_{index}{suffix}").touch()
                with patch(f"llm_feature_gen.auto.{function}") as discover:
                    auto_discover_features(folder, random_seed=42, **{option: 2})
                    first = discover.call_args.args[0]
                    auto_discover_features(folder, random_seed=42, **{option: 2})
                    self.assertEqual(len(first), 2)
                    self.assertEqual(discover.call_args.args[0], first)

    def test_media_sampling_rejects_zero_limit(self):
        image = self.root / "sample.png"
        image.touch()
        with self.assertRaisesRegex(ValueError, "at least one"):
            auto_discover_features(image, max_images_to_sample=0)

    def test_generation_rejects_schema_named_for_another_type(self):
        folder = self.root / "0"
        folder.mkdir()
        (folder / "test.csv").touch()
        provider = FixtureProvider()
        schema = self.root / "discovered_image_features.json"
        with self.assertRaisesRegex(ValueError, "image schema for tabular"):
            auto_generate_features(self.root, schema, provider=provider)
        self.assertEqual(provider.calls, [])

    def test_generation_rejects_hidden_data_files(self):
        folder = self.root / "0"
        folder.mkdir()
        (folder / ".hidden.csv").touch()
        with self.assertRaisesRegex(ValueError, "hidden data files"):
            auto_generate_features(self.root, self.root / "schema.json")


if __name__ == "__main__":
    unittest.main()
