# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
"""Shared readers for discovery and generation of tabular features."""

from pathlib import Path

import pandas as pd


def read_tabular_csv(file_path: Path, text_column: str) -> pd.DataFrame:
    """Prefer commas unless semicolons are needed to find the text column."""
    try:
        frame = pd.read_csv(file_path)
    except pd.errors.ParserError:
        return pd.read_csv(file_path, sep=";")

    if text_column in frame.columns:
        return frame

    # Pandas can parse a semicolon-delimited header as a single comma-CSV column.
    try:
        alternative = pd.read_csv(file_path, sep=";")
    except pd.errors.ParserError:
        return frame
    return alternative if text_column in alternative.columns else frame
