"""The card modules import ttnn at the top, and GitHub CI has no ttnn. When the real one is missing, a stand-in takes
its place for the host tests; test_blocks.py, the one file that needs the card, skips on it."""

import importlib.util
import sys
import types
from unittest.mock import MagicMock

if importlib.util.find_spec("ttnn") is None:
    stand_in = types.ModuleType("ttnn")
    stand_in.STAND_IN = True
    stand_in.__getattr__ = lambda name: MagicMock(name=f"ttnn.{name}")
    sys.modules["ttnn"] = stand_in
