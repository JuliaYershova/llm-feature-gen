import re
import unittest

import pandas as pd
from llm_feature_gen import LLMFeatureTransformer


class TextColumnTest(unittest.TestCase):
    def setUp(self):
        self.transformer = LLMFeatureTransformer(
            provider=object(),
            discovered_features={"proposed_features": [{"feature": "product"}]},
            text_column="message",
        )

    def test_duplicate_selected_column_is_rejected_at_fit(self):
        data = pd.DataFrame([["First", "Second"]], columns=["message", "message"])
        expected_message = "Column 'message' must uniquely identify one text column."
        with self.assertRaisesRegex(ValueError, re.escape(expected_message)):
            self.transformer.fit(data)

    def test_duplicate_selected_column_is_rejected_at_transform(self):
        self.transformer.fit(pd.DataFrame({"message": ["First"]}))
        data = pd.DataFrame([["First", "Second"]], columns=["message", "message"])
        expected_message = "Column 'message' must uniquely identify one text column."
        with self.assertRaisesRegex(ValueError, re.escape(expected_message)):
            self.transformer.transform(data)

    def test_unique_selected_column_is_allowed(self):
        data = pd.DataFrame(
            [["First", 1, 2]], columns=["message", "metadata", "metadata"]
        )
        fitted = self.transformer.fit(data)
        self.assertEqual(fitted.get_feature_names_out().tolist(), ["product"])


if __name__ == "__main__":
    unittest.main()
