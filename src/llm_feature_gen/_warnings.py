# SPDX-License-Identifier: MIT
# Licensed under the MIT License. See the LICENSE file in the repository root.
"""Emit warnings that point to the user's code instead of package internals."""
from __future__ import annotations

import os
import sys
import warnings
from typing import Type

_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep


def _internal_prefixes() -> tuple:
    """Directories whose frames are skipped: this package and scikit-learn wrappers."""
    prefixes = [_PACKAGE_DIR]
    sklearn = sys.modules.get("sklearn")
    if sklearn is not None and getattr(sklearn, "__file__", None):
        prefixes.append(os.path.dirname(os.path.abspath(sklearn.__file__)) + os.sep)
    return tuple(prefixes)


def warn_caller(message: str, category: Type[Warning] = UserWarning) -> None:
    """Warn with ``stacklevel`` set to the first frame outside the package.

    A fixed ``stacklevel=2`` points to package code whenever the warning is
    raised through a wrapper (for example ``LLMFeatureTransformer``) or a nested
    helper. Walking the stack keeps the reported file and line in user code.
    Frames from scikit-learn are skipped too, because ``fit_transform`` is
    wrapped by scikit-learn's output-container machinery.
    """
    prefixes = _internal_prefixes()
    frame = sys._getframe(1)
    level = 2
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(prefixes):
        frame = frame.f_back
        level += 1
    warnings.warn(message, category, stacklevel=level)
