"""Analyses of trained routers and instance tables.

* :mod:`aim.analysis.shap_analysis` — SHAP feature importance of the correctness classifiers and
  token-cost regressors on the router's held-out test split;
* :mod:`aim.analysis.best_combination` — distribution of the best combination per question type;
* :mod:`aim.analysis.cost` — token split, latency and data-collection cost.

Robustness under input perturbations is evaluated by ``python -m aim.evaluate --perturb``
(:mod:`aim.perturb`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = REPO_ROOT / "outputs" / "analysis"

#: Colour-blind-safe categorical colours in a fixed order (one per feature group).
GROUP_COLORS = {
    "evidence_requirement": "#2a78d6",
    "uncertainty": "#eb6834",
    "evidence_availability": "#1baf7a",
    "modality_gain": "#eda100",
    "cot": "#e87ba4",
}
#: Single-hue sequential ramp (light to dark) for heatmaps.
SEQUENTIAL_RAMP = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")
INK = "#222222"
MUTED_INK = "#666666"


def pyplot():
    """matplotlib.pyplot with the non-interactive Agg backend (imported lazily)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def json_safe(value: Any) -> Any:
    """JSON-serialisable copy: NaN / inf -> None, numpy scalars -> Python numbers."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(data: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(data), indent=2), encoding="utf-8")
    return path
