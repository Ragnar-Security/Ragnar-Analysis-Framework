"""Binary Ninja plugin entry point.

Binary Ninja loads the repo root as a package. Make the sibling library
importable and delegate UI registration to the package-local plugin glue.
"""

from __future__ import annotations

import os
import sys

# Make the `ragnar_analysis_framework` package importable from BN's Python
# without requiring the user to `pip install -e .` or wire BN's interpreter
# at a venv that has it. BN loads this file by path, so we know where `src/`
# lives relative to it: a sibling directory. Insert it once, idempotently.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "src")
if os.path.isdir(_SRC) and _SRC not in sys.path:
    sys.path.insert(0, _SRC)

try:
    from .plugin import register_commands

    register_commands()
except Exception as exc:  # pragma: no cover - reported by the BN plugin loader
    print(f"ragnar_analysis_framework: plugin registration failed: {exc}", file=sys.stderr)
