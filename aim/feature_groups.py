"""Canonical inventory of the Phase-2 routing features.

Every routing feature belongs to exactly one of four groups:

* ``evidence_requirement``  — evidence requirement cues (20 features in every family);
* ``uncertainty``           — uncertainty cues (16 features in every family);
* ``evidence_availability`` — task-dependent modality evidence availability cues
                              (52 VQA / 43 Audio-QA / 43 Video-QA);
* ``modality_gain``         — additional modality gain cues (21 VQA / 19 Audio-QA / 21 Video-QA).

:func:`columns` returns the 109 / 98 / 100 feature names (VQA / Audio-QA / Video-QA) in a
fixed canonical order. Names written with an index placeholder are expanded in
place: ``image_crop_k_box`` becomes ``image_crop_0_box, image_crop_1_box, image_crop_2_box``
(k = 0..2), and ``image_crop_k_box_{0..3}`` becomes ``image_crop_0_box_0 .. image_crop_0_box_3,
image_crop_1_box_0, ..`` (k-major, then the coordinate index j = 0..3 for x1, y1, x2, y2).

Each feature is either *numeric* (fed directly to the router models: 71 / 63 / 65) or *text*
(free text, lists and nested records that the router embeds and reduces by PCA: 38 / 35 / 35). Booleans are numeric (0/1); the confidence calibration flag is
numeric (-1 under-confident, 0 ok, +1 over-confident).

The four single-group adaptive routers each use one feature set;
:func:`feature_set` returns them. The two :data:`ROUTER_FITTED` columns are left empty (NaN)
by :func:`aim.features.extract_features` and filled by the router after it has fitted the
confidence calibrator on its training split.

The features of the plain chain-of-thought ablation form a separate group
``"cot"`` (:data:`COT_COLUMNS`), produced by :func:`aim.features.extract_cot_features`.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Tuple

from aim.config import FAMILIES, FEATURE_COUNTS, K_REGIONS

GROUPS: Tuple[str, ...] = ("evidence_requirement", "uncertainty", "evidence_availability", "modality_gain")

#: Display names of the groups. The availability group is named after X.
GROUP_DISPLAY: Dict[str, str] = {
    "evidence_requirement": "Evidence requirement cues",
    "uncertainty": "Uncertainty cues",
    "evidence_availability": "Task-dependent evidence availability cues",
    "modality_gain": "Additional modality gain cues",
}
_AVAILABILITY_DISPLAY = {
    "vqa": "Visual evidence availability cues",
    "audio": "Audio evidence availability cues",
    "video": "Video evidence availability cues",
}

#: Features filled by the router after fitting; NaN in the extracted feature table.
ROUTER_FITTED: Tuple[str, ...] = ("router_text_confidence", "router_confidence_calibration_flag")

#: Feature sets of :func:`feature_set` ("all" = AIM; the others are the single-group routers).
FEATURE_SETS: Tuple[str, ...] = ("all", "question_type", "confidence", "missing_evidence", "cost_aware")

NUMERIC = "numeric"
TEXT = "text"

#: Six task-family demand flags, in table order; column = ``demand_requires_<flag>``.
DEMAND_FLAGS: Dict[str, Tuple[str, ...]] = {
    "vqa": ("localization", "interaction", "spatial_reasoning", "color_or_texture", "ocr", "counting"),
    "audio": ("speech_content", "sound_identification", "temporal_reasoning", "emotion_or_tone",
              "speaker_identification", "counting"),
    "video": ("action_recognition", "temporal_reasoning", "spatial_reasoning", "appearance_recognition",
              "ocr", "counting"),
}

#: Demand flag reused as ``router_graph_attribute_loss_risk`` (a graph abstraction loses attributes).
ATTRIBUTE_FLAG: Dict[str, str] = {"vqa": "color_or_texture", "audio": "emotion_or_tone",
                                  "video": "appearance_recognition"}

#: Relevance buckets of the region relevance distribution.
RELEVANCE_BUCKETS: Tuple[str, ...] = ("very_low", "low", "medium", "high")

#: The eight graph cues shared by all families, in table order.
GRAPH_CUES: Tuple[str, ...] = (
    "router_graph_target_node_coverage", "router_graph_subgraph_confidence", "router_graph_relation_match",
    "router_graph_irrelevant_node_ratio", "router_graph_spurious_relation_risk", "router_graph_clutter_risk",
    "router_graph_attribute_loss_risk", "router_graph_marginal_relation_gain",
)

# Chain-of-thought ablation: features extractable from a plain chain-of-thought response.
COT_GROUP = "cot"
COT_NUMERIC_COLUMNS: Tuple[str, ...] = ("cot_answer_words", "cot_reasoning_words", "cot_completion_tokens")
COT_TEXT_COLUMNS: Tuple[str, ...] = ("cot_reasoning",)
COT_COLUMNS: Tuple[str, ...] = COT_NUMERIC_COLUMNS + COT_TEXT_COLUMNS

# Per-family naming of the task-dependent modality X and of its regions.
_X = {"vqa": "image", "audio": "audio", "video": "video"}
_REGION = {"vqa": "image_crop", "audio": "audio_clip", "video": "video_clip"}
_REGION_LIST = {"vqa": "image_crops", "audio": "audio_clips", "video": "video_clips"}
_AGG = {"vqa": "crop", "audio": "clip", "video": "clip"}          # router_<agg>_relevance_*
_CAPTION = {"vqa": "caption", "audio": "description", "video": "description"}


def _check_family(family: str) -> str:
    if family not in FAMILIES:
        raise KeyError(f"Unknown family {family!r}; expected one of {FAMILIES}")
    return family


def x_name(family: str) -> str:
    """Name of the task-dependent modality X in feature names ("image" | "audio" | "video")."""
    return _X[_check_family(family)]


def region_prefix(family: str) -> str:
    """Prefix of per-region features: ``image_crop`` | ``audio_clip`` | ``video_clip``."""
    return _REGION[_check_family(family)]


def region_list_column(family: str) -> str:
    """Column holding the list of region records: ``image_crops`` | ``audio_clips`` | ``video_clips``."""
    return _REGION_LIST[_check_family(family)]


def aggregate_name(family: str) -> str:
    """Word used in the aggregate names: ``crop`` (VQA) or ``clip`` (Audio-QA, Video-QA)."""
    return _AGG[_check_family(family)]


def caption_name(family: str) -> str:
    """Region text field: ``caption`` (VQA) or ``description`` (Audio-QA, Video-QA)."""
    return _CAPTION[_check_family(family)]


# ---------------------------------------------------------------------------
# Table construction
# ---------------------------------------------------------------------------

def _evidence_requirement(family: str) -> List[Tuple[str, str]]:
    rows = [("target_nouns", TEXT), ("target_nouns_len", NUMERIC)]
    rows += [(f"target_nouns_{i}", TEXT) for i in range(4)]
    rows += [("demand", TEXT), ("demand_question_category", TEXT), ("demand_question_category_len", NUMERIC)]
    rows += [(f"demand_question_category_{i}", TEXT) for i in range(2)]
    rows += [("demand_target_noun_count", NUMERIC)]
    rows += [(f"demand_requires_{flag}", NUMERIC) for flag in DEMAND_FLAGS[family]]
    rows += [("demand_relation_cue_count", NUMERIC), ("text_evidence_to_confirm", TEXT)]
    return rows


def _uncertainty(family: str) -> List[Tuple[str, str]]:
    return [
        ("text", TEXT), ("text_initial_answer", TEXT), ("text_confidence", NUMERIC), ("text_reasoning", TEXT),
        ("text_signals", TEXT), ("text_signals_has_hedges", NUMERIC), ("text_signals_hedge_terms_found", TEXT),
        ("text_signals_cites_visual_evidence", NUMERIC), ("text_signals_generic_priors", NUMERIC),
        ("text_signals_prior_terms_found", TEXT), ("text_signals_prior_terms_len", NUMERIC),
        ("text_signals_prior_terms_0", TEXT), ("text_self_critique", TEXT),
        ("text_self_critique_neg_reasoning", TEXT),
        ("router_text_confidence", NUMERIC), ("router_confidence_calibration_flag", NUMERIC),
    ]


def _per_region(prefix: str, fields: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Expand ``<prefix>_k_<field>`` rows for k = 0..K-1 (one table row per field, k inner)."""
    rows: List[Tuple[str, str]] = []
    for field, kind in fields:
        suffix = f"_{field}" if field else ""
        rows += [(f"{prefix}_{k}{suffix}", kind) for k in range(K_REGIONS)]
    return rows


def _evidence_availability(family: str) -> List[Tuple[str, str]]:
    x, r, agg = _X[family], _REGION[family], _AGG[family]
    rows = [(x, TEXT), (_REGION_LIST[family], TEXT)]
    if family == "vqa":
        rows += _per_region(r, [("", TEXT), ("box", TEXT)])
        rows += [(f"{r}_{k}_box_{j}", NUMERIC) for k in range(K_REGIONS) for j in range(4)]
        rows += _per_region(r, [("confidence", NUMERIC), ("caption", TEXT), ("caption_relevance", NUMERIC),
                                ("contains_targets", NUMERIC), ("matched_nouns", TEXT)])
        best = "router_best_caption_relevance"
    else:
        rows += _per_region(r, [("", TEXT), ("start", NUMERIC), ("end", NUMERIC), ("confidence", NUMERIC),
                                ("description", TEXT), ("description_relevance", NUMERIC),
                                ("contains_targets", NUMERIC), ("matched_nouns", TEXT)])
        best = "router_best_description_relevance"
    rows += [(f"{r}_0_matched_nouns_len", NUMERIC), (f"{r}_1_matched_nouns_len", NUMERIC),
             (f"{r}_0_matched_nouns_0", TEXT), (f"{r}_1_matched_nouns_0", TEXT),
             (f"{r}_0_matched_nouns_1", TEXT)]
    rows += [(best, NUMERIC)]
    rows += [(f"router_{agg}_relevance_{s}", NUMERIC) for s in ("mean", "std", "min", "max")]
    rows += [(f"router_low_relevance_{agg}_ratio", NUMERIC), (f"router_{agg}_confidence_variance", NUMERIC),
             (f"router_{agg}_relevance_distribution", TEXT)]
    rows += [(f"router_{agg}_rel_dist_{b}", NUMERIC) for b in RELEVANCE_BUCKETS]
    return rows


def _modality_gain(family: str) -> List[Tuple[str, str]]:
    x = _X[family]
    content = "content" if family == "audio" else "entity"
    context = "content" if family == "audio" else "context"
    rows = [("router", TEXT), (f"router_{x}_marginal_coverage_gain", NUMERIC), (f"router_text_{x}_overlap", NUMERIC),
            (f"router_{x}_irrelevant_{content}_risk", NUMERIC), (f"router_{x}_distracting_{context}_risk", NUMERIC)]
    rows += [(name, NUMERIC) for name in GRAPH_CUES]
    rows += [(f"router_{x}_graph_overlap", NUMERIC)]
    rows += [(f"similarity_q_{s}", NUMERIC) for s in ("initial", "critique", "evidence")]
    rows += [("similarity_q_caption" if family == "vqa" else "similarity_q_description", NUMERIC),
             ("similarity_q_all", NUMERIC)]
    if family == "vqa":
        rows += [("similarity_image_cropmean", NUMERIC), ("similarity_image_cropmax", NUMERIC)]
    elif family == "video":
        rows += [("similarity_video_clipmean", NUMERIC), ("similarity_video_clipmax", NUMERIC)]
    return rows


_BUILDERS = {
    "evidence_requirement": _evidence_requirement,
    "uncertainty": _uncertainty,
    "evidence_availability": _evidence_availability,
    "modality_gain": _modality_gain,
}


@lru_cache(maxsize=None)
def _table(family: str) -> Tuple[Tuple[str, str, str], ...]:
    """``(column, group, kind)`` rows of one family in canonical order."""
    _check_family(family)
    rows = []
    for group in GROUPS:
        rows += [(name, group, kind) for name, kind in _BUILDERS[group](family)]
    names = [r[0] for r in rows]
    if len(names) != len(set(names)):
        raise RuntimeError(f"Duplicate feature names for {family}")
    if len(names) != FEATURE_COUNTS[family]:
        raise RuntimeError(f"{family}: {len(names)} features, expected {FEATURE_COUNTS[family]}")
    return tuple(rows)


@lru_cache(maxsize=None)
def _index(family: str) -> Dict[str, Tuple[str, str]]:
    return {name: (group, kind) for name, group, kind in _table(family)}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def columns(family: str) -> List[str]:
    """All 109 / 98 / 100 routing-feature names of ``family`` in canonical order."""
    return [name for name, _, _ in _table(family)]


def numeric_columns(family: str) -> List[str]:
    """The 71 / 63 / 65 numeric features (fed directly to the router models), in table order."""
    return [name for name, _, kind in _table(family) if kind == NUMERIC]


def text_columns(family: str) -> List[str]:
    """The 38 / 35 / 35 free-text, list and nested-record features (embedded and PCA-reduced)."""
    return [name for name, _, kind in _table(family) if kind == TEXT]


def group_of(family: str, column: str) -> str:
    """Group of ``column`` (one of :data:`GROUPS`, or ``"cot"`` for the chain-of-thought features)."""
    if column in COT_COLUMNS:
        return COT_GROUP
    try:
        return _index(family)[column][0]
    except KeyError:
        raise KeyError(f"{column!r} is not a routing feature of family {family!r}") from None


def is_numeric(family: str, column: str) -> bool:
    """True for numeric features (including the numeric CoT features)."""
    if column in COT_COLUMNS:
        return column in COT_NUMERIC_COLUMNS
    try:
        return _index(family)[column][1] == NUMERIC
    except KeyError:
        raise KeyError(f"{column!r} is not a routing feature of family {family!r}") from None


def group_columns(family: str, group: str) -> List[str]:
    """Columns of one group, in table order (``group == "cot"`` returns :data:`COT_COLUMNS`)."""
    if group == COT_GROUP:
        return list(COT_COLUMNS)
    if group not in GROUPS:
        raise KeyError(f"Unknown group {group!r}; expected one of {GROUPS + (COT_GROUP,)}")
    return [name for name, g, _ in _table(family) if g == group]


def groups(family: str) -> Dict[str, List[str]]:
    """``{group: [columns]}`` for the four groups, in table order."""
    return {group: group_columns(family, group) for group in GROUPS}


def columns_without_group(family: str, group: str) -> List[str]:
    """All columns except those of ``group``."""
    if group not in GROUPS:
        raise KeyError(f"Unknown group {group!r}; expected one of {GROUPS}")
    return [name for name, g, _ in _table(family) if g != group]


def group_display(family: str, group: str) -> str:
    """Display name of a group (the availability group is named after X, e.g. "Visual ...")."""
    _check_family(family)
    if group == "evidence_availability":
        return _AVAILABILITY_DISPLAY[family]
    if group == COT_GROUP:
        return "Chain-of-thought features"
    return GROUP_DISPLAY[group]


def feature_set(family: str, name: str) -> List[str]:
    """Columns used by a router, in table order.

    * ``"all"``              — every feature (AIM);
    * ``"question_type"``    — evidence requirement cues without ``text_evidence_to_confirm``;
    * ``"confidence"``       — the 16 uncertainty cues;
    * ``"missing_evidence"`` — ``text_evidence_to_confirm`` + all task-dependent evidence availability cues;
    * ``"cost_aware"``       — the additional modality gain cues;
    * ``"cot"``              — the chain-of-thought ablation features (:data:`COT_COLUMNS`).
    """
    if name == COT_GROUP:
        return list(COT_COLUMNS)
    table = _table(family)
    if name == "all":
        return [n for n, _, _ in table]
    if name == "question_type":
        return [n for n, g, _ in table if g == "evidence_requirement" and n != "text_evidence_to_confirm"]
    if name == "confidence":
        return [n for n, g, _ in table if g == "uncertainty"]
    if name == "missing_evidence":
        return [n for n, g, _ in table if n == "text_evidence_to_confirm" or g == "evidence_availability"]
    if name == "cost_aware":
        return [n for n, g, _ in table if g == "modality_gain"]
    raise KeyError(f"Unknown feature set {name!r}; expected one of {FEATURE_SETS + (COT_GROUP,)}")


def counts(family: str) -> Dict[str, int]:
    """Summary counts (total, numeric, text and per group) — 109/71/38 + 20/16/52/21 for VQA."""
    out = {"total": len(columns(family)), "numeric": len(numeric_columns(family)),
           "text": len(text_columns(family))}
    out.update({group: len(cols) for group, cols in groups(family).items()})
    return out
