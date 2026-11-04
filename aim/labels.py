"""Best-combination labels.

The best combination of an instance is the correct combination with the lowest token cost, or
the lowest-cost combination if none is correct. It is computed from the outcomes of the seven
fixed combinations stored in an instance table (``aim.aggregate``):
``outcomes[c] = {"score": float, "correct": bool, "tokens": int}``.

Ties in token cost are broken by fewer interaction modalities and then by the canonical order
of :data:`aim.modalities.COMBINATIONS` (T, G, X, T+G, T+X, G+X, T+G+X). Missing outcomes are
ignored; an instance without any outcome has no label (``None``).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional

from aim.metrics import is_correct
from aim.modalities import COMBINATIONS, size

__all__ = ["best_combination", "outcome_correct", "outcome_score", "outcome_tokens"]


def outcome_score(outcome: Optional[Mapping[str, Any]]) -> Optional[float]:
    """Score in [0, 1] of one outcome (the correctness flag when no score is stored), or ``None``."""
    if not outcome:
        return None
    value = outcome.get("score")
    try:
        score = float(value) if value is not None else float("nan")
    except (TypeError, ValueError):
        score = float("nan")
    if math.isfinite(score):
        return score
    if outcome.get("correct") is not None:
        return 1.0 if outcome["correct"] else 0.0
    return None


def outcome_tokens(outcome: Optional[Mapping[str, Any]]) -> Optional[float]:
    """MAD tokens of one outcome, or ``None`` when the outcome or its token count is missing."""
    if not outcome:
        return None
    value = outcome.get("tokens")
    if value is None:
        return None
    try:
        tokens = float(value)
    except (TypeError, ValueError):
        return None
    return tokens if math.isfinite(tokens) else None


def outcome_correct(outcome: Mapping[str, Any]) -> bool:
    """Correctness of one outcome: the stored ``correct`` flag, else ``score >= CORRECT_THRESHOLD``."""
    if outcome.get("correct") is not None:
        return bool(outcome["correct"])
    return is_correct(outcome.get("score"))


def best_combination(outcomes: Mapping[str, Optional[Mapping[str, Any]]]) -> Optional[str]:
    """The correct combination with the lowest token cost, else the lowest-cost combination.

    Args:
        outcomes: ``{combination: {"score", "correct", "tokens"}}`` in ``T+G`` notation; combinations
            that are absent, ``None`` or lack a token count are ignored.

    Returns:
        The best combination, or ``None`` if no outcome is available. Ties in token cost go to the
        combination with fewer modalities, then to the earlier one in the canonical order.
    """
    unknown = sorted(set(outcomes) - set(COMBINATIONS))
    if unknown:
        raise KeyError(f"Unknown combination(s) {unknown}; expected keys from {COMBINATIONS}")
    available = [c for c in COMBINATIONS if outcome_tokens(outcomes.get(c)) is not None]
    if not available:
        return None
    correct = [c for c in available if outcome_correct(outcomes[c])]
    pool = correct or available
    return min(pool, key=lambda c: (outcome_tokens(outcomes[c]), size(c), COMBINATIONS.index(c)))
