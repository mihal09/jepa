"""Toy testbed for JEPA collapse, grounding and hierarchy experiments."""

import os
from pathlib import Path

# Has to be set before torch is imported: operators that the Apple GPU backend lacks
# then run on the CPU instead of raising.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# Likewise before pygame is imported (the interactive viewer): no greeting on every start.
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

ROOT = Path(__file__).resolve().parent.parent  # the project directory: results/ and data/ live here

__version__ = "0.1.0"
