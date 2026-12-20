# Quickstart

This example creates a tiny text dataset, discovers a shared schema, and then generates per-class feature values.

```python
from pathlib import Path

from llm_feature_gen import (
    discover_features_from_texts,
    generate_features_from_texts,
)

discover_samples = {
    "demo_discover_texts/sample1.txt": "The dish was rich, spicy, and served in a deep bowl.",
    "demo_discover_texts/sample2.txt": "The dessert was light, creamy, and topped with fresh fruit.",
}

generation_samples = {
    "demo_texts/positive/review1.txt": "The meal was vibrant, aromatic, and beautifully plated.",
    "demo_texts/negative/review1.txt": "The service was slow and the food arrived cold.",
}

for relative_path, text in {**discover_samples, **generation_samples}.items():
    path = Path(relative_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

discovered = discover_features_from_texts("demo_discover_texts")
csv_paths = generate_features_from_texts(
    root_folder="demo_texts",
    merge_to_single_csv=True,
)

print(discovered)
print(csv_paths)
```

Expected outputs:

- `outputs/discovered_text_features.json`
- `outputs/positive_feature_values.csv`
- `outputs/negative_feature_values.csv`
- `outputs/all_feature_values.csv`

## Common patterns

Use a provider explicitly when you want to switch backends:

```python
from llm_feature_gen import discover_features_from_images
from llm_feature_gen.providers import LocalProvider

provider = LocalProvider()
result = discover_features_from_images(
    image_paths_or_folder="discover_images",
    provider=provider,
)
```

For tabular datasets, pass the text-bearing column during both discovery and generation:

```python
from llm_feature_gen import (
    discover_features_from_tabular,
    generate_features_from_tabular,
)

discover_features_from_tabular("discover_tabular/test.csv", text_column="review")
generate_features_from_tabular(
    root_folder="tabular",
    text_column="review",
    label_column="label",
)
```


## Repeated measurements: split by participant

When several rows belong to one person, device, or recording, split on that
group before discovering a schema or fitting a classifier. A random row split
can put the same participant in both sets. A group split evaluates predictions
for participants absent from training. Keep the target and any column used to
derive it out of the text sent to the provider.

The example below runs without a server or API key. `DemoProvider` applies one
fixed rule to demonstrate the data flow; it does not measure an LLM's benefit.
For real extraction, replace it with a configured provider. The feature schema
is specified manually here. If you discover a schema, pass training records
only and reuse the resulting schema for test records.

```python
import json
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from llm_feature_gen import LLMFeatureTransformer

# Synthetic repeated measurements: three days per participant.
data = pd.DataFrame([
    {"participant": f"p{person}", "day": day,
     "sleep_hours": 5 + (person + day) % 4,
     "caffeine_mg": 50 * ((2 * person + day) % 5),
     "target": int((person + day) % 3 == 0)}
    for person in range(12) for day in range(3)
])
splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
train_pos, test_pos = next(splitter.split(data, groups=data["participant"]))
train, test = data.iloc[train_pos], data.iloc[test_pos]
assert set(train.participant).isdisjoint(test.participant)

columns = ["sleep_hours", "caffeine_mg"]  # excludes target, participant, day
train_text = train[columns].apply(lambda row: row.to_json(), axis=1)
test_text = test[columns].apply(lambda row: row.to_json(), axis=1)
schema = {"proposed_features": [{"feature": "sleep_profile",
    "description": "short if sleep_hours < 7; otherwise longer",
    "possible_values": ["short", "longer"]}]}

class DemoProvider:
    def text_features(self, texts, **kwargs):
        return [{"features": {"sleep_profile":
                 "short" if json.loads(text)["sleep_hours"] < 7 else "longer"}}
                for text in texts]

extractor = LLMFeatureTransformer(provider=DemoProvider(),
    discovered_features=schema, show_progress=False)
extractor.fit(train_text)  # test never participates in fit
train_features = extractor.transform(train_text).set_axis(train.index)
test_features = extractor.transform(test_text).set_axis(test.index)

for use_features in (False, True):
    X_train, X_test = train[columns].copy(), test[columns].copy()
    transforms = [("numeric", StandardScaler(), columns)]
    if use_features:
        X_train = X_train.join(train_features.add_prefix("llm_"))
        X_test = X_test.join(test_features.add_prefix("llm_"))
        transforms.append(("llm", OneHotEncoder(handle_unknown="ignore"),
                           ["llm_sleep_profile"]))
    model = make_pipeline(ColumnTransformer(transforms),
                          LogisticRegression(C=1, max_iter=1000, random_state=42))
    model.fit(X_train, train["target"])
    prediction = model.predict(X_test)
    print("with features:", use_features,
          "test F1:", f1_score(test["target"], prediction, zero_division=0))
```

Both variants use the same train/test rows and classifier settings. The
`.set_axis(...)` calls explicitly restore row labels and also support releases
that returned a new `RangeIndex`. If you tune prompts or model settings, use
group-aware validation within training, such as `GroupKFold`, and reserve test
for final evaluation. Use a separate cache when changing extraction settings
unless your installed version includes those settings in its cache identity.
