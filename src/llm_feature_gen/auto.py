# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
"""Choose discovery and generation functions from the input files."""

from pathlib import Path
from random import Random
from shutil import copy2
from tempfile import TemporaryDirectory

from .discover import (
    discover_features_from_images,
    discover_features_from_tabular,
    discover_features_from_texts,
    discover_features_from_videos,
)
from .generate import (
    generate_features_from_images,
    generate_features_from_tabular,
    generate_features_from_texts,
    generate_features_from_videos,
)
from .utils.text import extract_text_from_file


SUFFIXES_BY_TYPE = {
    "text": {".txt", ".md", ".pdf", ".docx", ".html"},
    "tabular": {".csv", ".xlsx", ".xls", ".parquet", ".json"},
    "image": {".jpg", ".jpeg", ".png"},
    "video": {".mp4", ".mov", ".avi", ".mkv"},
}
SCHEMA_TYPES = {
    f"discovered_{input_type}_features.json": input_type
    for input_type in SUFFIXES_BY_TYPE
}
SUPPORTED_SUFFIXES = set().union(*SUFFIXES_BY_TYPE.values())


def _find_files(path):
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Input does not exist: {path}")
    return sorted(
        file for file in path.rglob("*")
        if file.is_file()
        and not any(part.startswith(".") for part in file.relative_to(path).parts)
    )


def _detect_files(files):
    input_types = set()
    for file in files:
        for input_type, suffixes in SUFFIXES_BY_TYPE.items():
            if file.suffix.lower() in suffixes:
                input_types.add(input_type)
                break
        else:
            raise ValueError(f"Unsupported input file type: {file.name}")

    if not input_types:
        raise ValueError("No input files found.")
    if len(input_types) > 1:
        raise ValueError(f"Use one input type per run. Found: {', '.join(sorted(input_types))}")
    return input_types.pop()


def detect_input_type(source):
    """Return 'text', 'tabular', 'image' or 'video' for a file or folder.

    Keep schema and manifest files outside the input folder. JSON is treated
    as a table, and all visible files in a folder must have the same type.
    """
    return _detect_files(_find_files(Path(source)))


def _sample_files(files, limit, seed):
    if limit < 1:
        raise ValueError("The number of discovery inputs must be at least one.")
    if len(files) <= limit:
        return files
    return sorted(Random(seed).sample(files, limit))


def auto_discover_features(
    source, *, text_column="text", use_audio=False, num_frames=5,
    max_images_to_sample=8, max_videos_to_sample=5, random_seed=42, **kwargs
):
    """Discover a schema and use a seeded sample when a media limit is reached."""
    source = Path(source)
    files = _find_files(source)
    input_type = _detect_files(files)

    if input_type == "text":
        texts = [chunk for file in files for chunk in extract_text_from_file(file)]
        return discover_features_from_texts(texts, **kwargs)
    if input_type == "image":
        images = _sample_files(files, max_images_to_sample, random_seed)
        return discover_features_from_images([str(file) for file in images], **kwargs)
    if input_type == "video":
        videos = _sample_files(files, max_videos_to_sample, random_seed)
        return discover_features_from_videos(
            videos, use_audio=use_audio, num_frames=num_frames, **kwargs
        )

    if source.is_file():
        return discover_features_from_tabular(source, text_column=text_column, **kwargs)

    # Tabulkové rozhraní čte jednu úroveň složky. Připravíme společnou složku.
    with TemporaryDirectory(prefix="llm-feature-gen-") as temp_dir:
        for index, file in enumerate(files):
            staged_name = f"{index:08d}_{file.stem[:100]}{file.suffix.lower()}"
            staged_file = Path(temp_dir) / staged_name
            try:
                staged_file.symlink_to(file.resolve())
            except OSError:
                # Pokud systém nepovolí symbolický odkaz, soubor zkopírujeme.
                copy2(file, staged_file)
        return discover_features_from_tabular(temp_dir, text_column=text_column, **kwargs)


def auto_generate_features(
    root_folder, discovered_features_path, *, classes=None, text_column="text",
    use_audio=False, num_frames=5, merge_to_single_csv=True, **kwargs
):
    """Generate feature values for a folder containing one subfolder per class."""
    root = Path(root_folder)
    if not root.is_dir():
        raise NotADirectoryError(f"Expected a folder with class subfolders: {root}")

    if classes is None:
        classes = sorted(
            child.name for child in root.iterdir()
            if child.is_dir() and not child.name.startswith(".")
        )
    else:
        classes = list(classes)
    if not classes or len(set(classes)) != len(classes):
        raise ValueError("Provide at least one class folder, and list each class once.")

    files = []
    for class_name in classes:
        if Path(class_name).name != class_name or class_name in ("", ".", ".."):
            raise ValueError(f"Expected a class folder name: {class_name}")
        folder = root / class_name
        if not folder.is_dir():
            raise FileNotFoundError(f"Class folder not found: {folder}")
        if any(
            file.is_file() and file.name.startswith(".") and file.suffix.lower() in SUPPORTED_SUFFIXES
            for file in folder.iterdir()
        ):
            raise ValueError(f"Remove hidden data files from the class folder: {folder}")
        class_files = _find_files(folder)
        if not class_files or any(file.parent != folder for file in class_files):
            raise ValueError(f"Put input files directly in the class folder: {folder}")
        files.extend(class_files)

    input_type = _detect_files(files)
    schema_type = SCHEMA_TYPES.get(Path(discovered_features_path).name)
    if schema_type is not None and schema_type != input_type:
        raise ValueError(f"Cannot use a {schema_type} schema for {input_type} inputs.")
    generators = {
        "text": generate_features_from_texts,
        "tabular": generate_features_from_tabular,
        "image": generate_features_from_images,
        "video": generate_features_from_videos,
    }

    if input_type == "tabular":
        kwargs["text_column"] = text_column
    elif input_type == "video":
        kwargs.update(use_audio=use_audio, num_frames=num_frames)

    return generators[input_type](
        root_folder=root,
        discovered_features_path=discovered_features_path,
        classes=classes,
        merge_to_single_csv=merge_to_single_csv,
        **kwargs,
    )
