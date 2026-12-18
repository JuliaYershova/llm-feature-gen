# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
"""Regression tests: photos with an EXIF orientation tag reach the model upright.
 
Phones usually save the pixels in sensor orientation and add an EXIF
"Orientation" tag that tells viewers how to turn the picture. Image viewers
honour it, so the user sees an upright photo, but ``Image.open(...)`` does not.
Without ``ImageOps.exif_transpose`` the model is sent the photo lying on its side.
No network or LLM is used: the provider is a fake that only records its input.
"""
 
import base64
import io
from pathlib import Path
from typing import Any, Dict, List
 
from PIL import Image
 
import llm_feature_gen.generate as gen
from llm_feature_gen.discover import discover_features_from_images
 
EXIF_ORIENTATION = 0x0112
ROTATE_90_CW = 6  # "turn the stored picture 90 degrees clockwise to view it"
 
 
def _save_phone_style_photo(path: Path) -> None:
    """Store a 40x20 (wide) picture that should be shown as 20x40 (tall)."""
    img = Image.new("RGB", (40, 20), color=(200, 30, 30))
    exif = Image.Exif()
    exif[EXIF_ORIENTATION] = ROTATE_90_CW
    img.save(path, format="JPEG", exif=exif)
 
 
def _decoded_size(b64: str) -> tuple:
    return Image.open(io.BytesIO(base64.b64decode(b64))).size
 
 
class RecordingProvider:
    """Fake provider: remembers the images it gets, never calls a model."""
 
    def __init__(self) -> None:
        self.images: List[str] = []
 
    def image_features(self, image_base64_list: List[str], **kwargs: Any) -> List[Dict[str, Any]]:
        self.images.extend(image_base64_list)
        return [{"proposed_features": [{"feature": "shape", "possible_values": ["tall", "wide"]}]}]
 
 
def test_discovery_sends_exif_rotated_photo_upright(tmp_path: Path) -> None:
    photo = tmp_path / "photo.jpg"
    _save_phone_style_photo(photo)
    provider = RecordingProvider()
 
    discover_features_from_images(str(photo), provider=provider, output_dir=tmp_path / "out")
 
    assert len(provider.images) == 1
    assert _decoded_size(provider.images[0]) == (20, 40)
 
 
def test_generation_sends_exif_rotated_photo_upright(tmp_path: Path) -> None:
    photo = tmp_path / "photo.jpg"
    _save_phone_style_photo(photo)
 
    b64_list, context = gen._prepare_image_inputs(photo)
 
    assert context is None
    assert _decoded_size(b64_list[0]) == (20, 40)
 
 
def test_photo_without_exif_tag_is_unchanged(tmp_path: Path) -> None:
    photo = tmp_path / "plain.png"
    Image.new("RGB", (40, 20), color=(30, 30, 200)).save(photo)
 
    b64_list, _ = gen._prepare_image_inputs(photo)
 
    assert _decoded_size(b64_list[0]) == (40, 20)
 
