# SPDX-License-Identifier: MIT
"""Regression tests for the text loader, with no network calls."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from llm_feature_gen.utils.text import extract_text_from_file


class TextEncodingTests(unittest.TestCase):
    def check_file(self, suffix, encoding, content):
        with TemporaryDirectory() as directory:
            path = Path(directory) / ("sample" + suffix)
            path.write_bytes(content.encode(encoding))
            self.assertEqual(extract_text_from_file(path), [content])

    def test_txt_with_signature(self):
        self.check_file(".txt", "utf-8-sig", "Žluťoučký kůň\n")

    def test_markdown_with_signature(self):
        self.check_file(".md", "utf-8-sig", "# Přehled\n")

    def test_preserve_interior_character(self):
        self.check_file(".txt", "utf-8", "a\ufeffb")

    def test_plain_utf8(self):
        self.check_file(".md", "utf-8", "# Přehled\n")


if __name__ == "__main__":
    unittest.main()
