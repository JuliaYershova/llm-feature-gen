# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added

- Contributor documentation and GitHub issue templates.
- Cross-platform CI coverage for Linux, macOS, and Windows, with Python 3.9, 3.11, and 3.13 exercised in GitHub Actions.
- Explicit support documentation via `SUPPORT.md`, a docs support matrix, and PyPI classifiers for supported operating systems and Python versions.
- Lightweight offline integration and smoke tests covering discovery output artifacts, generation CSV output, local-provider compatibility, and optional parser behavior.
- Configurable `min_features` discovery parameter for text, tabular, image, and video workflows.

### Changed

- README contributor guidance now points to the contributing guide, changelog, and issue templates.
- Project metadata now makes platform and interpreter support claims explicit for publication and review.
- Optional text-parser failures now raise clearer dependency guidance for PDF, DOCX, and HTML inputs.
- Provider response handling now uses a shared feature-value contract so generation rejects error and invalid payloads consistently.
- OpenAI and Azure providers now prefer structured outputs while falling back to JSON-object mode for deployments that do not support JSON Schema.
- `max_completion_tokens` is the preferred completion limit; `max_tokens` remains a compatible alias.
- Discovery and generation helpers accept custom system prompts, and invalid batch responses are no longer cached.

### Fixed

- `LLMFeatureTransformer.fit()` and `transform()` now reject missing text values (`None`, `NaN`, `pd.NA`) with a `ValueError` that reports their positions and index labels. Previously they were sent to the LLM as the literal texts `"None"` or `"nan"` (pandas 2.x and plain lists), or failed later with an `AttributeError` (pandas 3).
- Improved offline test coverage for higher-level workflows so support claims are backed by end-to-end checks, not only unit tests.
- Added a generation circuit breaker so repeated provider/output failures abort long runs instead of wasting the whole batch.
- Documented the required Jupyter kernel restart after notebook installs to avoid immediate `ModuleNotFoundError` imports.
- The benchmark notebook no longer rounds run means and per-fold scores to four decimals before averaging them, which printed the AG News mean as 0.793 instead of 0.794. The archived results were re-scored with `benchmarks/rescore_ours.py` (#108).
- The last example cell of the benchmark notebook no longer fails with a `KeyError` on runs with other discovered feature names: it now picks the feature that says most about the class from the run itself (#107).
- Video key-frame selection is reproducible: K-Means now starts from a fixed OpenCV seed, so the same clip gives the same frames on every run and regardless of which clips were processed before it (#110).

## [0.1.8]

### Added

- Initial `0.1.8` release of `llm-feature-gen`.
