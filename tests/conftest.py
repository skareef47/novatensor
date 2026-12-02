"""Make this directory importable, so tests can share `torch_stub.py` by name.

pytest's default import mode happens to do this, but `--import-mode=importlib`
does not, and a sibling-import that works in one mode and not another is a
fragile thing to leave in a test suite.
"""

import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
