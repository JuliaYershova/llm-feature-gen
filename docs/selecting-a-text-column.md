# Selecting a text column

For a pandas DataFrame with several columns, set `text_column` to the name
of the one column containing the text. The selected name must occur once.
If two columns share that name after a merge, give them distinct names
before calling `fit` or `transform`.

```python
import pandas as pd
from llm_feature_gen import LLMFeatureTransformer

data = pd.DataFrame(
    [["The item arrived damaged", "The box was intact"]],
    columns=["message", "message"],
)
data.columns = ["customer_message", "agent_note"]

transformer = LLMFeatureTransformer(text_column="customer_message")
# With a configured provider, use transformer.fit_transform(data).
```
