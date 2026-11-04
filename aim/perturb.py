"""Input perturbations for robustness evaluation; the router is never retrained.

``python -m aim.evaluate --perturb NAME --perturb_seed S`` calls :func:`apply` on the Phase-1
records before routing-feature extraction and :func:`apply_features` on the routing-feature
matrix after the router has filled its two fitted confidence columns. Each function returns the
data unchanged for perturbations of the other kind. Inputs are never modified in place.

Record-level perturbations (sigma = :data:`aim.config.PERTURB_SIGMA`):

* ``mask_statement`` — every content term of the missing-evidence statement (a token for which
  :func:`aim.textops.terms` yields a term, i.e. the operator that defines target nouns) is
  replaced by ``"[MASK]"``; punctuation, stop words and question words are kept. Cues that read
  the statement (e.g. the demand flags) change accordingly.
* ``shift_scores`` — independent N(0, sigma^2) noise is added to the self-reported confidence and,
  for every region, to each box coordinate and to the region confidence; start and end times are
  shifted by N(0, sigma^2) x the duration (x the largest region end when the duration is unknown).
  Values are clipped to their valid ranges ([0, 1]; [0, duration] for times). Each coordinate pair
  is re-ordered, and a pair that collapses to zero extent keeps its original values. The caption
  relevances receive the same noise inside feature extraction (``aim.evaluate`` passes
  ``relevance_noise_sigma``).
* ``wrong_confidence`` — the confidence is set to 1.0 for every instance whose Phase-1 answer is
  incorrect (``phase1_score < aim.metrics.CORRECT_THRESHOLD``); everything else is unchanged.
* ``mislocate_regions`` — a seeded random :data:`aim.config.MISLOCATE_FRACTION` of all regions
  (pooled over the records) is moved to a location of the same size that does not overlap the
  original: in space for image regions, in time for audio segments, and in time and space for
  video clips (in every dimension where such a location exists). Feature extraction and the media
  embeddings then use the moved regions.

Feature-level perturbations (only the columns present in the router's feature matrix change):

* ``flip_question_type`` — every ``demand_requires_*`` flag becomes 1 - x and the question
  categories are replaced by one different category of the family;
* ``shift_confidence`` — independent N(0, sigma^2) noise on ``text_confidence`` and
  ``router_text_confidence``, clipped to [0, 1];
* ``mask_missing_evidence`` — the missing-evidence statement is emptied, the numeric evidence
  availability cues become NaN and the textual ones become empty;
* ``shift_gain`` — independent N(0, sigma^2) noise on every numeric additional modality gain cue
  (not clipped).

Text columns that serialise perturbed values (``demand``, ``text``, ``router``) are rewritten so
that the router's text block sees the same change. The media embedding blocks are computed from
the media, not from the feature matrix, and are therefore not masked.

All randomness is reproducible from the seed: per-instance draws come from a generator keyed by
(perturbation, seed, instance key), so they do not depend on the record order.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from aim import feature_groups as fg
from aim import textops
from aim.config import MISLOCATE_FRACTION, PERTURB_SIGMA
from aim.features import _json as feature_json
from aim.metrics import CORRECT_THRESHOLD
from aim.router import instance_key

LOG = logging.getLogger(__name__)

MASK_TOKEN = "[MASK]"
RECORD_PERTURBATIONS: Tuple[str, ...] = ("mask_statement", "shift_scores", "wrong_confidence", "mislocate_regions")
FEATURE_PERTURBATIONS: Tuple[str, ...] = ("flip_question_type", "shift_confidence", "mask_missing_evidence",
                                          "shift_gain")
PERTURBATIONS: Tuple[str, ...] = RECORD_PERTURBATIONS + FEATURE_PERTURBATIONS

#: Tokens as in :func:`aim.textops.tokens` (maximal runs of letters and digits).
_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
#: Uncertainty columns shifted by ``shift_confidence`` (fixed order of the draws).
CONFIDENCE_COLUMNS: Tuple[str, ...] = ("text_confidence", "router_text_confidence")
STATEMENT_COLUMN = "text_evidence_to_confirm"


def _check_name(name: str) -> None:
    if name not in PERTURBATIONS:
        raise ValueError(f"Unknown perturbation {name!r}; record-level: {RECORD_PERTURBATIONS}, "
                         f"feature-level: {FEATURE_PERTURBATIONS}")


def _rng(name: str, seed: int, key: str) -> np.random.Generator:
    """Generator of one instance (or region), reproducible from the perturbation, the seed and the key."""
    digest = hashlib.sha256(f"aim.perturb:{name}:{seed}:{key}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _finite(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


# ---------------------------------------------------------------------------
# Record level
# ---------------------------------------------------------------------------

def mask_text(text: str) -> str:
    """Replace every content term of ``text`` by :data:`MASK_TOKEN`, keeping all other characters."""
    return _TOKEN.sub(lambda m: MASK_TOKEN if textops.terms(m.group(0)) else m.group(0), str(text or ""))


def _mask_statement(record: Dict[str, Any], phase1: Dict[str, Any], rng: np.random.Generator,
                    sigma: float) -> bool:
    critique = phase1.get("self_critique")
    if not isinstance(critique, dict) or not critique.get("missing_evidence"):
        return False
    masked = mask_text(critique["missing_evidence"])
    changed = masked != critique["missing_evidence"]
    critique["missing_evidence"] = masked
    return changed


def _wrong_confidence(record: Dict[str, Any], phase1: Dict[str, Any], rng: np.random.Generator,
                      sigma: float) -> bool:
    score = _finite(record.get("phase1_score"))
    if score is None or score >= CORRECT_THRESHOLD:
        return False
    phase1["confidence"] = 1.0
    return True


def _time_scale(record: Mapping[str, Any], regions: Sequence[Mapping[str, Any]]) -> Optional[float]:
    """Duration of the media, or the largest region end when the duration is unknown."""
    duration = _finite(record.get("duration"))
    if duration is not None and duration > 0:
        return duration
    ends = [e for e in (_finite(r.get("end")) for r in regions) if e is not None and e > 0]
    return max(ends) if ends else None


def _shift_pair(a: float, b: float, da: float, db: float, upper: float) -> Tuple[float, float, bool]:
    """Shift an interval's endpoints, clip to [0, upper], re-order; keep the original if it collapses."""
    lo, hi = sorted((min(upper, max(0.0, a + da)), min(upper, max(0.0, b + db))))
    if hi - lo <= 0:
        return a, b, False
    return lo, hi, True


def _shift_scores(record: Dict[str, Any], phase1: Dict[str, Any], rng: np.random.Generator,
                  sigma: float) -> bool:
    noise = rng.normal(0.0, sigma)
    conf = _finite(phase1.get("confidence"))
    if conf is not None:
        phase1["confidence"] = min(1.0, max(0.0, conf + noise))
    regions = [r for r in phase1.get("regions") or [] if isinstance(r, dict)]
    scale = _time_scale(record, regions)
    duration = _finite(record.get("duration"))
    upper = duration if duration is not None and duration > 0 else math.inf
    collapsed = 0
    for region in regions:
        d_box, d_time, d_conf = rng.normal(0.0, sigma, 4), rng.normal(0.0, sigma, 2), rng.normal(0.0, sigma)
        box = region.get("box")
        if isinstance(box, (list, tuple)) and len(box) == 4 and all(_finite(v) is not None for v in box):
            x1, x2, ok_x = _shift_pair(float(box[0]), float(box[2]), d_box[0], d_box[2], 1.0)
            y1, y2, ok_y = _shift_pair(float(box[1]), float(box[3]), d_box[1], d_box[3], 1.0)
            collapsed += (not ok_x) + (not ok_y)
            region["box"] = [x1, y1, x2, y2]
        start, end = _finite(region.get("start")), _finite(region.get("end"))
        if start is not None and end is not None and scale is not None:
            region["start"], region["end"], ok_t = _shift_pair(start, end, d_time[0] * scale, d_time[1] * scale,
                                                               upper)
            collapsed += not ok_t
        rconf = _finite(region.get("confidence"))
        if rconf is not None:
            region["confidence"] = min(1.0, max(0.0, rconf + d_conf))
    if collapsed:
        LOG.debug("%s: %d shifted coordinate pair(s) collapsed and kept their original values",
                  instance_key(record), collapsed)
    return True


def _move_interval(lo: float, hi: float, horizon: float, rng: np.random.Generator) -> Optional[Tuple[float, float]]:
    """Interval of the same length inside [0, horizon] that does not overlap [lo, hi], or None."""
    length = hi - lo
    strips = []
    if lo - length >= 0.0:
        strips.append((0.0, lo - length))           # before the original
    if horizon - length >= hi:
        strips.append((hi, horizon - length))       # after the original
    if not strips:
        return None
    a, b = strips[int(rng.integers(len(strips)))]
    start = float(rng.uniform(a, b)) if b > a else a
    return start, start + length


def _move_box(box: Sequence[float], rng: np.random.Generator) -> Optional[List[float]]:
    """Box of the same size inside the unit square that does not overlap ``box``, or None."""
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = x2 - x1, y2 - y1
    strips = []                                      # (x range, y range) of the new top-left corner
    if x1 - w >= 0.0:
        strips.append(((0.0, x1 - w), (0.0, 1.0 - h)))      # left
    if 1.0 - w >= x2:
        strips.append(((x2, 1.0 - w), (0.0, 1.0 - h)))      # right
    if y1 - h >= 0.0:
        strips.append(((0.0, 1.0 - w), (0.0, y1 - h)))      # above
    if 1.0 - h >= y2:
        strips.append(((0.0, 1.0 - w), (y2, 1.0 - h)))      # below
    if not strips:
        return None
    (ax, bx), (ay, by) = strips[int(rng.integers(len(strips)))]
    nx = float(rng.uniform(ax, bx)) if bx > ax else ax
    ny = float(rng.uniform(ay, by)) if by > ay else ay
    return [nx, ny, nx + w, ny + h]


def _move_region(region: Dict[str, Any], horizon: Optional[float], rng: np.random.Generator) -> bool:
    """Move ``region`` in every dimension (space: box; time: start/end) that admits a
    non-overlapping location of the same size. Returns False when no dimension does."""
    new_box = new_span = None
    box = region.get("box")
    if isinstance(box, (list, tuple)) and len(box) == 4 and all(_finite(v) is not None for v in box):
        new_box = _move_box(box, rng)
    start, end = _finite(region.get("start")), _finite(region.get("end"))
    if start is not None and end is not None and horizon is not None:
        new_span = _move_interval(start, end, horizon, rng)
    if new_box is None and new_span is None:
        return False
    if new_box is not None:
        region["box"] = new_box
    if new_span is not None:
        region["start"], region["end"] = new_span
    return True


def _mislocate_regions(records: List[Dict[str, Any]], seed: int, fraction: float) -> int:
    """Move a seeded random ``fraction`` of all regions; returns the number of moved regions.

    Every region gets a uniform draw keyed by (seed, instance key, region index); regions are
    visited in increasing order of the draw and moved until ``round(fraction * n)`` regions have
    been moved. Regions with no non-overlapping location of the same size are skipped, so the
    moved regions are a uniform sample of the movable ones.
    """
    pool = []
    for i, record in enumerate(records):
        phase1 = record.get("phase1")
        if not isinstance(phase1, dict):
            continue
        key = instance_key(record)
        for k, region in enumerate(phase1.get("regions") or []):
            if isinstance(region, dict):
                rng = _rng("mislocate_regions", seed, f"{key}#{k}")
                pool.append((float(rng.random()), key, k, i, rng))
    target = int(math.floor(fraction * len(pool) + 0.5))
    moved = skipped = 0
    for _, key, k, i, rng in sorted(pool, key=lambda item: (item[0], item[1], item[2])):
        if moved >= target:
            break
        record = records[i]
        regions = record["phase1"]["regions"]
        if _move_region(regions[k], _time_scale(record, regions), rng):
            moved += 1
        else:
            skipped += 1
    if moved < target:
        LOG.warning("mislocate_regions: only %d of the %d regions to move have a non-overlapping location of the "
                    "same size", moved, target)
    LOG.info("mislocate_regions: moved %d of %d regions (%d too large to move were skipped)", moved, len(pool),
             skipped)
    return moved


_RECORD_FUNCTIONS: Dict[str, Callable[[Dict[str, Any], Dict[str, Any], np.random.Generator, float], bool]] = {
    "mask_statement": _mask_statement,
    "shift_scores": _shift_scores,
    "wrong_confidence": _wrong_confidence,
}


def apply(records: Sequence[Mapping[str, Any]], name: str, seed: int, sigma: float = PERTURB_SIGMA,
          fraction: float = MISLOCATE_FRACTION) -> List[Dict[str, Any]]:
    """Perturbed deep copies of Phase-1 records (instance-table rows), one per input, in order.

    Records without a structured Phase-1 output (``phase1`` is null) are returned unchanged.
    Feature-level perturbations return unchanged copies.
    """
    _check_name(name)
    out = [copy.deepcopy(dict(record)) for record in records]
    if name not in RECORD_PERTURBATIONS:
        return out
    if name == "mislocate_regions":
        _mislocate_regions(out, seed, fraction)
        return out
    function = _RECORD_FUNCTIONS[name]
    changed = 0
    for record in out:
        phase1 = record.get("phase1")
        if isinstance(phase1, dict):
            changed += bool(function(record, phase1, _rng(name, seed, instance_key(record)), sigma))
    LOG.info("%s: modified %d of %d records", name, changed, len(out))
    return out


# ---------------------------------------------------------------------------
# Feature level
# ---------------------------------------------------------------------------

def _update_json(frame: pd.DataFrame, column: str, row: Any, update: Callable[[Dict[str, Any]], None]) -> None:
    """Rewrite the JSON object stored in ``frame.at[row, column]`` (skipped when absent or not an object)."""
    if column not in frame.columns:
        return
    try:
        obj = json.loads(frame.at[row, column])
    except (TypeError, ValueError):
        return
    if isinstance(obj, dict):
        update(obj)
        frame.at[row, column] = feature_json(obj)


def _categories(frame: pd.DataFrame, row: Any) -> List[str]:
    """Question categories of one row, from the list column, the demand record or the leading columns."""
    for column in ("demand_question_category", "demand"):
        if column in frame.columns:
            try:
                obj = json.loads(frame.at[row, column])
            except (TypeError, ValueError):
                continue
            cats = obj.get("question_category") if isinstance(obj, dict) else obj
            if isinstance(cats, list) and cats:
                return [str(c) for c in cats]
    return [str(frame.at[row, c]) for c in ("demand_question_category_0", "demand_question_category_1")
            if c in frame.columns and isinstance(frame.at[row, c], str) and frame.at[row, c]]


def _flip_question_type(frame: pd.DataFrame, seed: int, family: str, sigma: float) -> List[str]:
    flags = [f"demand_requires_{flag}" for flag in fg.DEMAND_FLAGS[family]]
    present = [c for c in flags if c in frame.columns]
    for column in present:
        frame[column] = 1.0 - frame[column].astype(float)
    category_columns = [c for c in ("demand_question_category", "demand_question_category_len",
                                    "demand_question_category_0", "demand_question_category_1", "demand")
                        if c in frame.columns]
    all_categories = list(textops.QUESTION_CATEGORIES[family])
    for row in frame.index:
        if "demand" in frame.columns:
            def flip(obj: Dict[str, Any]) -> None:
                for key, value in obj.items():
                    if key.startswith("requires_") and isinstance(value, bool):
                        obj[key] = not value
            _update_json(frame, "demand", row, flip)
        if not category_columns:
            continue
        cats = _categories(frame, row)
        if not cats:
            continue
        others = [c for c in all_categories if c not in cats] or [c for c in all_categories if c != cats[0]]
        new = others[int(_rng("flip_question_type", seed, str(row)).integers(len(others)))]
        if "demand_question_category" in frame.columns:
            frame.at[row, "demand_question_category"] = feature_json([new])
        if "demand_question_category_len" in frame.columns:
            frame.at[row, "demand_question_category_len"] = 1.0
        if "demand_question_category_0" in frame.columns:
            frame.at[row, "demand_question_category_0"] = new
        if "demand_question_category_1" in frame.columns:
            frame.at[row, "demand_question_category_1"] = ""
        _update_json(frame, "demand", row, lambda obj: obj.update(question_category=[new]))
    return present + category_columns


def _add_noise(frame: pd.DataFrame, columns: Sequence[str], name: str, seed: int, sigma: float,
               clip: Optional[Tuple[float, float]]) -> List[str]:
    """Add independent N(0, sigma^2) noise to the present ``columns`` (draws in the order of ``columns``)."""
    present = [c for c in columns if c in frame.columns]
    if not present or frame.empty:
        return present
    noise = np.vstack([_rng(name, seed, str(row)).normal(0.0, sigma, len(columns)) for row in frame.index])
    for j, column in enumerate(columns):
        if column in frame.columns:
            values = frame[column].astype(float).to_numpy() + noise[:, j]
            frame[column] = np.clip(values, *clip) if clip else values
    return present


def _shift_confidence(frame: pd.DataFrame, seed: int, family: str, sigma: float) -> List[str]:
    present = _add_noise(frame, CONFIDENCE_COLUMNS, "shift_confidence", seed, sigma, (0.0, 1.0))
    if "text_confidence" in frame.columns and "text" in frame.columns:
        for row in frame.index:
            value = _finite(frame.at[row, "text_confidence"])
            _update_json(frame, "text", row, lambda obj: obj.update(confidence=value))
    return present


def _shift_gain(frame: pd.DataFrame, seed: int, family: str, sigma: float) -> List[str]:
    columns = [c for c in fg.group_columns(family, "modality_gain") if fg.is_numeric(family, c)]
    present = _add_noise(frame, columns, "shift_gain", seed, sigma, None)
    if present and "router" in frame.columns:
        for row in frame.index:
            def update(obj: Dict[str, Any]) -> None:
                for key in obj:
                    if f"router_{key}" in frame.columns:
                        obj[key] = _finite(frame.at[row, f"router_{key}"])
            _update_json(frame, "router", row, update)
    return present


def _mask_missing_evidence(frame: pd.DataFrame, seed: int, family: str, sigma: float) -> List[str]:
    availability = fg.group_columns(family, "evidence_availability")
    numeric = [c for c in availability if c in frame.columns and fg.is_numeric(family, c)]
    text = [c for c in [STATEMENT_COLUMN] + availability if c in frame.columns and not fg.is_numeric(family, c)]
    for column in numeric:
        frame[column] = np.nan
    for column in text:
        frame[column] = ""
    return numeric + text


_FEATURE_FUNCTIONS: Dict[str, Callable[[pd.DataFrame, int, str, float], List[str]]] = {
    "flip_question_type": _flip_question_type,
    "shift_confidence": _shift_confidence,
    "mask_missing_evidence": _mask_missing_evidence,
    "shift_gain": _shift_gain,
}


def apply_features(frame: pd.DataFrame, name: str, seed: int, family: str,
                   sigma: float = PERTURB_SIGMA) -> pd.DataFrame:
    """Perturbed copy of a routing-feature matrix (rows indexed by instance key); the rows and
    columns are kept. Record-level perturbations return ``frame`` unchanged."""
    _check_name(name)
    if name not in FEATURE_PERTURBATIONS:
        return frame
    out = frame.copy()
    touched = _FEATURE_FUNCTIONS[name](out, seed, family, sigma)
    if not touched:
        LOG.warning("%s: the router uses none of the perturbed features; its inputs are unchanged", name)
    else:
        LOG.info("%s: perturbed %d feature column(s) of %d rows", name, len(touched), len(out))
    return out
