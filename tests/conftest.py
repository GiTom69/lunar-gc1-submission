"""Add `<repo>/code` to sys.path so tests import the shipped `lunar` package directly."""
import sys
from pathlib import Path

_CODE = str(Path(__file__).resolve().parents[1] / "code")
if _CODE not in sys.path:
    sys.path.insert(0, _CODE)
