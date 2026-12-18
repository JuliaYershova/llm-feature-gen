# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from llm_feature_gen import discover_features_from_tabular


class FixtureProvider:
    def __init__(self):
        self.prompt = None

    def text_features(self, texts, prompt=None, **options):
        self.prompt = prompt
        return [{"proposed_features": [{
            "feature": "distance_band",
            "description": "Distance of at most 50 is short, otherwise long.",
            "possible_values": ["short", "long"],
        }]}]


class TabularPromptTests(unittest.TestCase):
    def test_tabular_prompt_contains_assignment_rules(self):
        provider = FixtureProvider()
        with TemporaryDirectory() as work:
            path = Path(work) / "train.csv"
            path.write_text("text\nDistance: 35\nDistance: 60\n", encoding="utf-8")
            discover_features_from_tabular(
                path, text_column="text", provider=provider,
                output_dir=work, num_classes=2, min_features=1,
            )

        # Ověříme prompt, který se skutečně předal poskytovateli.
        self.assertIn("assignment rule for every value", provider.prompt)
        self.assertIn("includes the boundary", provider.prompt)
        self.assertIn("unseen combinations", provider.prompt)
        self.assertIn("Reserve 'unknown' for missing inputs", provider.prompt)
        self.assertIn("Provide at least 1 distinct features", provider.prompt)
        example = json.loads(provider.prompt.split("Output format:", 1)[1])
        self.assertEqual(len(example["proposed_features"]), 1)


if __name__ == "__main__":
    unittest.main()
