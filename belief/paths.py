"""Pythia path bootstrap.

Imported first by every belief module/script so that:

* ``import analysis.*`` resolves to ``Pythia/analysis`` regardless of the
  working directory,
* ``import mahjong`` resolves to the vendored MIT copy in ``Pythia/vendor``
  (the exact 2.0.0 snapshot the analyzer was validated against), and
* JAX stays off the GPU and does not pre-allocate.  Pythia is CPU-only.

The vendor path is inserted only when the vendored package is present.  A
development checkout without ``vendor/`` can still fall back to a pip-installed
``mahjong`` package.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.6")

_ROOT = Path(__file__).resolve().parent.parent  # Pythia/
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_VENDOR = _ROOT / "vendor"
if (_VENDOR / "mahjong" / "shanten.py").exists() and str(_VENDOR) not in sys.path:
    # Put the vendored third-party package ahead of any pip-installed copy.
    sys.path.insert(0, str(_VENDOR))
