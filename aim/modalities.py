"""The seven interaction-modality combinations.

A := {T, G, X, T+G, T+X, G+X, T+G+X}, where T = text-based, G = graph-based and
X = task-dependent modality interaction (image RoIs for VQA, audio segments for
Audio-QA, spatio-temporal clips for Video-QA). Combinations are written in this
notation everywhere in the code base (file names, table columns, CLI).
"""
from __future__ import annotations

from typing import Dict, FrozenSet, List, Tuple

MODALITIES: Tuple[str, ...] = ("T", "G", "X")

#: Candidate set A, in canonical order.
COMBINATIONS: Tuple[str, ...] = ("T", "G", "X", "T+G", "T+X", "G+X", "T+G+X")

_PARTS: Dict[str, FrozenSet[str]] = {c: frozenset(c.split("+")) for c in COMBINATIONS}


def parts(combination: str) -> FrozenSet[str]:
    """Return the set of modalities used by ``combination`` (e.g. "T+X" -> {"T", "X"})."""
    try:
        return _PARTS[combination]
    except KeyError:
        raise KeyError(f"Unknown combination {combination!r}; expected one of {COMBINATIONS}") from None


def size(combination: str) -> int:
    """Number of interaction modalities in ``combination``."""
    return len(parts(combination))


def uses(combination: str, modality: str) -> bool:
    """True if ``combination`` uses ``modality`` ("T", "G" or "X")."""
    return modality in parts(combination)


def is_strict_subset(a: str, s: str) -> bool:
    """``a ⊂ s``: s contains all modalities in a and at least one additional modality."""
    return parts(a) < parts(s)


def strict_supersets(a: str, candidates=COMBINATIONS) -> List[str]:
    """All combinations in ``candidates`` that strictly contain ``a``."""
    return [s for s in candidates if is_strict_subset(a, s)]


def canonical(name: str) -> str:
    """Normalise a combination name: accepts "T+X", "t+x", "TX", "X+T", or legacy action names
    such as "TextImage" / "AudioGraph" / "TextVideoGraph", and returns the canonical notation."""
    raw = str(name).strip()
    legacy = {"Text": "T", "Graph": "G", "Image": "X", "Audio": "X", "Video": "X"}
    if raw and all(ch.isalpha() for ch in raw) and any(raw.startswith(k) for k in legacy):
        found, rest = set(), raw
        while rest:
            for word, mod in legacy.items():
                if rest.startswith(word):
                    found.add(mod)
                    rest = rest[len(word):]
                    break
            else:
                raise KeyError(f"Cannot parse combination {name!r}")
        return _from_parts(found, name)
    letters = {ch for ch in raw.upper() if ch in MODALITIES}
    if not letters or any(ch not in "TGX+ " for ch in raw.upper()):
        raise KeyError(f"Cannot parse combination {name!r}")
    return _from_parts(letters, name)


def _from_parts(found, original) -> str:
    for comb in COMBINATIONS:
        if parts(comb) == frozenset(found):
            return comb
    raise KeyError(f"Cannot parse combination {original!r}")


def legacy_name(combination: str, family: str) -> str:
    """Long-form name used in output folder names, e.g. ("T+X", "vqa") -> "TextImage"."""
    x_word = {"vqa": "Image", "audio": "Audio", "video": "Video"}[family]
    words = {"T": "Text", "X": x_word, "G": "Graph"}
    order = [m for m in ("T", "X", "G") if m in parts(combination)]
    return "".join(words[m] for m in order)
