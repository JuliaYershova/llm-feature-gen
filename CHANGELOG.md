# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added

- `on_error` option for `generate_features_batch` and `LLMFeatureTransformer`: `"fill"` (the default, as before) or `"raise"`, which raises the new `GenerationError` when a text gets no usable answer or an answer has a value outside the allowed list, so nothing downstream is fitted on placeholders. The results list the failed rows and the replaced values in `df.attrs["failed_rows"]` and `df.attrs["replaced_values"]`; `not given by LLM` itself is always accepted as an answer, because the prompts tell the model to give it when no listed value applies (#83, #90).
- `assign_feature_values_from_folder`, `generate_features`, `generate_features_multiclass` and `generate_features_from_texts_cached` take the same `on_error` option for files, tabular rows and cached text batches: `"fill"` (the default, as before) saves `not given by LLM` for a value outside a feature's allowed list and now logs a warning to the `llm_feature_gen.generate` logger that names the file or row and the replaced values; `"raise"` raises `GenerationError` at the first such value and at the first file or row that fails, and the CSV then holds only the rows written before the error (#90).
- Newsgroup snapshot builder `examples/tools/build_newsgroups_snapshot.py`, which leaves out posts that contain email addresses or telephone numbers and keeps repeated posts once.
- scikit-learn example: `examples/sklearn_pipeline.py` with offline replay of recorded responses (the model that produced them is stored in `result.json`) and a test that runs the replay, plus `examples/sklearn_pipeline.ipynb`, whose recorded run (result, discovered schema and per-document feature table) is checked in under `examples/expected/sklearn_notebook/`.
- Contributor documentation and GitHub issue templates.
- Cross-platform CI coverage for Linux, macOS, and Windows, with Python 3.9, 3.11, and 3.13 exercised in GitHub Actions.
- Explicit support documentation via `SUPPORT.md`, a docs support matrix, and PyPI classifiers for supported operating systems and Python versions.
- Lightweight offline integration and smoke tests covering discovery output artifacts, generation CSV output, local-provider compatibility, and optional parser behavior.
- Configurable `min_features` discovery parameter for text, tabular, image, and video workflows.
- `LLMFeatureTransformer` follows the scikit-learn estimator contract more closely (#152): `transform` and `get_feature_names_out` raise `NotFittedError` (a `ValueError` subclass, so existing `except ValueError` code keeps working) before `fit`; `fit` records `feature_names_in_` for a DataFrame with string column names; `get_feature_names_out(input_features)` checks `input_features` against what `fit` saw; and the transformer declares scikit-learn tags (string input, no sparse input).
- A fitted `LLMFeatureTransformer` can be pickled together with `LocalProvider` and `OpenAIProvider` (also Azure); the client connection is dropped when pickling and created again on loading, so `cross_val_score(..., n_jobs=2)` and `joblib` work. `output_dir=None` skips writing the discovered schema, which avoids parallel workers writing one file.
- Image, video and text discovery now emit a `UserWarning` when the provider returns fewer distinct features than the `min_features` that was asked for, and keep the result. `min_features` is a request in the prompt, so a shorter schema is not thrown away after the call has been paid for (#156).

### Changed

- `possible_values` or `allowed_values` that is not a list of strings now raises `ValueError` in `generate_features_batch` and in `LLMFeatureTransformer.fit`, before any text is sent. A single string such as `"low/high"` used to be split into characters, so every valid answer became `not given by LLM` (#215), and numbers such as `[1, 2, 3]` were dropped without a warning, which turned the allowed-value check for that feature off (#177).
- README contributor guidance now points to the contributing guide, changelog, and issue templates.
- Project metadata now makes platform and interpreter support claims explicit for publication and review.
- Optional text-parser failures now raise clearer dependency guidance for PDF, DOCX, and HTML inputs.
- Provider response handling now uses a shared feature-value contract so generation rejects error and invalid payloads consistently.
- OpenAI and Azure providers now prefer structured outputs while falling back to JSON-object mode for deployments that do not support JSON Schema.
- `max_completion_tokens` is the preferred completion limit; `max_tokens` remains a compatible alias.
- Discovery and generation helpers accept custom system prompts, and invalid batch responses are no longer cached.
- `LLMFeatureTransformer.fit` passes the class names derived from `y` to discovery in sorted order, so the same labels give the same discovery prompt whatever the order of the rows. Before, the order of first appearance in `y` was used; pass `classes=` to choose the order yourself. `transform` now raises a `ValueError` when `X` has a different number of columns than the data given to `fit` (#152).
- `LLMFeatureTransformer.transform` returns the result with the index of a pandas `Series` or `DataFrame` it was given, where it used to return a new `0..n-1` index. Lists and arrays are unchanged (#82).

### Fixed

- Saving a discovered schema writes through a temp file with a name of its own, so two runs that save to the same path at the same time no longer write into one `.tmp` file, and a failed save removes its temp file. The saved schema keeps the usual file permissions (#156).
- `LocalProvider` passes `LOCAL_WHISPER_DEVICE=auto` on to Faster-Whisper, as the documentation says, instead of using the CPU. The default stays `cpu`, as documented, so nothing changes unless `auto` is set (#159).
- `LocalProvider` falls back from `response_format={"type": "json_object"}` for a server that does not support it without using up one of its `max_retries`; with `max_retries=1` the fallback request was never sent (#159).
- `OpenAIProvider` removes a Markdown code fence around a JSON answer before it gives up on parsing it, and `transcribe_audio` retries a rate-limit error like the chat calls do (#159).
- A video from which no usable frames could be taken (unreadable, very short or blurry) is now treated as a failed file in `assign_feature_values_from_folder`: with `on_error="raise"` it raises `GenerationError`, and with `"fill"` it counts towards `failure_threshold`. Before, it was skipped without a trace, so a run that skipped every video looked successful. Three such files in a row now stop a run with the default `failure_threshold=3` (#157).
- Video generation takes the audio track only when the provider can transcribe it, and no longer puts `(Audio transcription not supported by provider)` into the prompt for a provider without `transcribe_audio` (#157).
- `generate_features(..., merge_to_single_csv=True)` copies the values of the per-class CSV files into the merged file as they were saved. Before, pandas read `NA`, `None` and `null` as missing values and wrote empty cells, and turned `007` into `7` and `1.10` into `1.1` (#155).
- A run in which every answer comes from the cache no longer writes the cache file again, so a complete cache can be used read-only, for example when it is shared together with course materials, and clones that share one cache do not all rewrite the same file (#112).
- `LLMFeatureTransformer` accepts a saved discovery schema loaded with `json.load` (a list with one schema object) instead of failing with "discovered_features must include at least one feature name".
- A custom discovery prompt with literal braces, such as a JSON output example, no longer makes `LLMFeatureTransformer.fit()` and the multiclass discovery helpers fail with `KeyError`; only the `{n_classes}`, `{class_list}` and `{min_features}` placeholders are filled.
- Preserve pandas input indices in both transformer generation modes, avoiding label misalignment and inconsistent row counts in mixed-column pandas outputs (#82).
- The API reference now lists the `batch`, `multiclass`, `sklearn` and `contracts` modules and `providers.base_provider`; `docs/outputs-schema.md` shows the keys a schema is checked for (`feature`, `description`, `possible_values`) instead of `name` and `type`; and `SUPPORT.md` and `docs/support.md` list the CI matrix as it is, with the full test suite on every runner (#161).
- Improved offline test coverage for higher-level workflows so support claims are backed by end-to-end checks, not only unit tests.
- Added a generation circuit breaker so repeated provider/output failures abort long runs instead of wasting the whole batch.
- Documented the required Jupyter kernel restart after notebook installs to avoid immediate `ModuleNotFoundError` imports.
- The benchmark notebook no longer rounds run means and per-fold scores to four decimals before averaging them, which printed the AG News mean as 0.793 instead of 0.794. The archived results were re-scored with `benchmarks/rescore_ours.py` (#108).
- A batch answer with a value outside a feature's allowed list is no longer stored in the cache as a successful result, and a cached answer with such a value is discarded, so a provider that has recovered is asked again. The cache key now carries a format number, so entries written by earlier versions, which may hold repaired values saved as answers, are not reused (#84).
- When a provider returns a different number of answers than texts, none of the answers is attached to a text by position any more; each text is asked for on its own (#90).
- A call in which no text got a usable answer now emits a `RuntimeWarning` instead of returning only `not given by LLM` silently (#83).
- Text, image, video and tabular discovery now refuse a result without usable `proposed_features` (an error payload, no features, a feature without a name, duplicate names, or `possible_values` that is not a list of strings) and write the file through a temporary file, so a failed discovery leaves a previously saved schema unchanged instead of overwriting it (#86, #90). The validation and the atomic write follow #94.
- The last example cell of the benchmark notebook no longer fails with a `KeyError` on runs with other discovered feature names: it now picks the feature that says most about the class from the run itself (#107).
- Video key-frame selection is reproducible: K-Means now starts from a fixed OpenCV seed, so the same clip gives the same frames on every run and regardless of which clips were processed before it (#110).
- The UCF-101 part of the benchmark notebook no longer lets clips of one recording fall on both sides of a split: the discovery and evaluation samples are drawn by recording (`gNN` in the file name), and the video cross-validation uses `StratifiedGroupKFold` on the same grouping for ours and the baseline. The other modalities are split as before. The benchmark was re-run with this notebook for qwen3-vl:32b-instruct and qwen3.8:27b, and `benchmarks/results/` now holds these two runs, each with a `selection.txt` that lists the drawn files and a `video_folds.csv` that records the grouped test folds (`rescore_ours.py --folds`), instead of the earlier ones that used clip-level folds (#109).

## [0.1.8]

### Added

- Initial `0.1.8` release of `llm-feature-gen`.
