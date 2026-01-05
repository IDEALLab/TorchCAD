"""Make sibling test modules (shared helpers and fixtures) importable."""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
