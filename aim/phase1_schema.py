"""Structured baseline output of Phase 1 — schema, parser and validator.

A single baseline agent returns ONE JSON object with three components:

(i)   an initial chain-of-thought answer with a self-reported confidence score::

        "answer": str, "reasoning": str, "confidence": float in [0, 1]

(ii)  a self-critique with a missing-evidence statement::

        "self_critique": {"counter_argument": str, "missing_evidence": str}

(iii) up to K = 3 task-dependent modality summaries, each with a brief caption and
      a confidence score::

        VQA      {"box": [x1, y1, x2, y2] normalised to [0, 1], "caption": str, "confidence": float}
        Audio-QA {"start": sec, "end": sec,                       "caption": str, "confidence": float}
        Video-QA {"box": [x1, y1, x2, y2], "start": sec, "end": sec, "caption": str, "confidence": float}

      stored under the key ``"regions"`` for every family.

The plain chain-of-thought prompt of the prompt ablation returns only
``{"reasoning": str, "answer": str}`` and is parsed by :func:`parse_cot_output`.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, List, Optional

from aim.config import K_REGIONS

REGION_FIELDS = {
    "vqa": ("box", "caption", "confidence"),
    "audio": ("start", "end", "caption", "confidence"),
    "video": ("box", "start", "end", "caption", "confidence"),
}


def empty_output() -> Dict[str, Any]:
    """The value used when a response cannot be parsed at all."""
    return {"answer": "", "reasoning": "", "confidence": float("nan"),
            "self_critique": {"counter_argument": "", "missing_evidence": ""}, "regions": []}


def extract_json_object(text: str, require: Optional[str] = None) -> Optional[dict]:
    """Return the first decodable JSON object in ``text`` (handles ```json fences and prose).

    With ``require`` set, only an object that contains that key is returned. A response cut off
    at the output-token limit leaves its outer object undecodable; the first complete object is
    then a nested one (the self-critique or a region), which must not pass as the response.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", cleaned):
        try:
            obj, _ = decoder.raw_decode(cleaned[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and (require is None or require in obj):
            return obj
    return None


def _to_float(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _clip01(value: Any) -> float:
    v = _to_float(value)
    return v if math.isnan(v) else min(1.0, max(0.0, v))


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(_text(v) for v in value).strip()
    if isinstance(value, dict):
        return " ".join(_text(v) for v in value.values()).strip()
    return str(value).strip()


def _box(value: Any) -> Optional[List[float]]:
    """Normalise a box to [x1, y1, x2, y2] in [0, 1]; accepts lists or dicts, fractions or percentages."""
    if isinstance(value, dict):
        if all(k in value for k in ("x1", "y1", "x2", "y2")):
            value = [value["x1"], value["y1"], value["x2"], value["y2"]]
        elif all(k in value for k in ("x", "y", "width", "height")):
            x, y = _to_float(value["x"]), _to_float(value["y"])
            value = [x, y, x + _to_float(value["width"]), y + _to_float(value["height"])]
        else:
            return None
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    coords = [_to_float(v) for v in value]
    if any(math.isnan(c) for c in coords):
        return None
    if max(coords) > 1.0:            # percentages (0-100) -> fractions
        coords = [c / 100.0 for c in coords]
    coords = [min(1.0, max(0.0, c)) for c in coords]
    x1, y1, x2, y2 = coords
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None
    return [x1, y1, x2, y2]


def _region(raw: Any, family: str) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    region: Dict[str, Any] = {
        "caption": _text(raw.get("caption", raw.get("description", ""))),
        "confidence": _clip01(raw.get("confidence", raw.get("score"))),
    }
    if family in ("vqa", "video"):
        box = _box(raw.get("box", raw.get("bbox")))
        if box is None and family == "vqa":
            return None
        region["box"] = box if box is not None else [0.0, 0.0, 1.0, 1.0]
    if family in ("audio", "video"):
        start, end = _to_float(raw.get("start")), _to_float(raw.get("end"))
        if math.isnan(start) or math.isnan(end):
            return None
        start, end = max(0.0, min(start, end)), max(start, end)
        if end <= start:
            return None
        region["start"], region["end"] = start, end
    return region


def normalise_output(obj: Optional[dict], family: str) -> Dict[str, Any]:
    """Coerce a decoded Phase-1 object into the canonical schema (types, ranges, K <= 3)."""
    if family not in REGION_FIELDS:
        raise KeyError(f"Unknown family {family!r}")
    out = empty_output()
    if not isinstance(obj, dict):
        return out
    out["answer"] = _text(obj.get("answer", obj.get("initial_answer", "")))
    out["reasoning"] = _text(obj.get("reasoning", obj.get("cot", "")))
    out["confidence"] = _clip01(obj.get("confidence"))
    critique = obj.get("self_critique", {})
    if isinstance(critique, str):
        critique = {"counter_argument": critique}
    if not isinstance(critique, dict):
        critique = {}
    out["self_critique"] = {
        "counter_argument": _text(critique.get("counter_argument", critique.get("reason", ""))),
        "missing_evidence": _text(critique.get("missing_evidence", obj.get("missing_evidence", ""))),
    }
    raw_regions = obj.get("regions", obj.get("segments", obj.get("clips", [])))
    regions = []
    if isinstance(raw_regions, list):
        for raw in raw_regions:
            region = _region(raw, family)
            if region is not None:
                regions.append(region)
            if len(regions) == K_REGIONS:
                break
    out["regions"] = regions
    return out


def parse_phase1_output(text: str, family: str) -> Dict[str, Any]:
    """Parse a raw Phase-1 LLM response into the canonical schema.

    Returns ``{"phase1": <schema dict>, "parse_ok": bool}``. Unparsable responses, including
    those without an ``answer`` object (e.g. cut off at the output-token limit), yield
    :func:`empty_output` with ``parse_ok=False`` so the instance is never silently dropped.
    """
    obj = extract_json_object(text, require="answer")
    return {"phase1": normalise_output(obj, family), "parse_ok": obj is not None}


def parse_cot_output(text: str) -> Dict[str, Any]:
    """Parse the plain chain-of-thought output ``{"reasoning", "answer"}``."""
    obj = extract_json_object(text) or {}
    return {"cot": {"reasoning": _text(obj.get("reasoning", text if not obj else "")),
                    "answer": _text(obj.get("answer", ""))},
            "parse_ok": bool(obj)}
