"""Utilities of the multi-agent debate (MAD) engine.

* :mod:`utils.llm`   -- LLM provider backends.
* :mod:`utils.agent` -- MAD debate agents built on those backends.
* :mod:`utils.media` -- crops, audio/video clipping and temporal compression.

The MAD scripts are run from inside ``MAD/`` (``python Debate.py ...``) and import these modules
as ``from utils.llm import ...``; this is the canonical import style. Importing this package puts
the repository root on ``sys.path`` (so that the shared :mod:`aim` library is importable) and the
``MAD/`` folder (so that ``Creds``, ``Configs`` and ``DataLoaders`` resolve the same way).
Submodules are not imported here, to keep ``import utils`` free of heavy dependencies.
"""
from __future__ import annotations

import sys
from pathlib import Path

_MAD_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _MAD_DIR.parent

# The repository root goes first so that this repository's ``aim`` package wins over any
# unrelated installed distribution of the same name.
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_MAD_DIR) not in sys.path:
    sys.path.append(str(_MAD_DIR))
