"""Phase 2 — interpretable routing feature extraction.

:func:`extract_features` turns structured baseline outputs of Phase 1 into the
routing-feature tables (VQA: 109 features, Audio-QA: 98, Video-QA: 100).
It is a local computation: no LLM query and no evaluation label is used. Every
feature is derived from the question, the options and the fields of the structured output
(answer, reasoning, confidence, self-critique, missing-evidence statement and up to K = 3
regions) with the fixed operators of :mod:`aim.textops`, plus cosine similarities between
frozen embeddings:

* text: all-MiniLM-L6-v2 (:class:`aim.embeddings.TextEncoder`, L2-normalised rows);
* media (optional): CLIP ViT-B/32 for VQA and X3D-M for Video-QA, from
  :func:`aim.embeddings.embed_media`.

Numeric columns are floats (NaN = missing). Text columns are strings: plain text, or JSON for
lists and nested records ("" when the field does not exist). The two
:data:`aim.feature_groups.ROUTER_FITTED` columns are NaN here and are filled by the router.

Conventions:

* ``relevance(caption_k) = max(0, cos(question, caption_k))``; buckets very_low < 0.2 <= low
  < 0.4 <= medium < 0.6 <= high; a region has low relevance when relevance < 0.4.
* Aggregates over regions are NaN when there is no region; std / variance use ddof = 0.
* A share whose denominator is empty is 0.0 unless stated otherwise; cosine similarities that
  involve an empty text are NaN.

:func:`extract_cot_features` builds the features of the chain-of-thought ablation from plain
chain-of-thought outputs, and :func:`concat_text` serialises the text columns of a row for the
router's text block.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from aim import feature_groups as fg
from aim import textops
from aim.config import FAMILIES, K_REGIONS, TEXT_MAX_WORDS
from aim.phase1_schema import empty_output, normalise_output

LOG = logging.getLogger(__name__)

#: Relevance bucket edges: very_low < 0.2 <= low < 0.4 <= medium < 0.6 <= high.
RELEVANCE_EDGES: Tuple[float, float, float] = (0.2, 0.4, 0.6)
#: A region has low relevance when its relevance is below this value.
LOW_RELEVANCE_THRESHOLD = 0.4
#: ``router_graph_clutter_risk = min(1, |terms(reasoning ∪ captions)| / CLUTTER_TERMS)``.
CLUTTER_TERMS = 30
#: Number of target nouns / categories / matched nouns kept as leading elements.
_N_TARGETS, _N_CATEGORIES = 4, 2
#: Decimal places of floats inside JSON text columns.
_JSON_DECIMALS = 4

TextEncoderFn = Callable[[List[str]], np.ndarray]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def relevance_bucket(relevance: float) -> str:
    """Bucket of a relevance score: very_low < 0.2 <= low < 0.4 <= medium < 0.6 <= high."""
    lo, mid, hi = RELEVANCE_EDGES
    if relevance < lo:
        return "very_low"
    if relevance < mid:
        return "low"
    if relevance < hi:
        return "medium"
    return "high"


def _clean(obj: Any) -> Any:
    """JSON-safe copy: NaN/inf -> None, numpy scalars -> Python, floats rounded, tuples -> lists."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return round(value, _JSON_DECIMALS) if math.isfinite(value) else None
    return obj


def _json(obj: Any) -> str:
    return json.dumps(_clean(obj), ensure_ascii=False)


def _finite(values: Sequence[float]) -> List[float]:
    return [float(v) for v in values if v is not None and math.isfinite(float(v))]


def _mean(values: Sequence[float]) -> float:
    vals = _finite(values)
    return float(np.mean(vals)) if vals else float("nan")


def _share(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _cap_words(text: str, max_words: int) -> str:
    words = text.split()
    return " ".join(words[:max_words]) if len(words) > max_words else text


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return False


def concat_text(row: Mapping[str, Any], columns: Sequence[str], max_words: int = TEXT_MAX_WORDS) -> str:
    """Serialise ``columns`` of a feature row as ``"col: value"`` pieces joined by " | ", capped at
    ``max_words`` whitespace-separated words. Missing values are empty."""
    pieces = []
    for col in columns:
        value = row[col] if col in row else None
        pieces.append(f"{col}: {'' if _is_missing(value) else value}")
    return _cap_words(" | ".join(pieces), max_words)


# ---------------------------------------------------------------------------
# Record parsing (explicit allow-list: no label, outcome or metadata field is ever read)
# ---------------------------------------------------------------------------

@dataclass
class _Parsed:
    id: str
    question: str
    options: List[str]
    duration: float
    answer: str
    reasoning: str
    confidence: float
    counter: str
    missing: str
    regions: List[Dict[str, Any]] = field(default_factory=list)


def _as_float(value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _parse(record: Mapping[str, Any], family: str) -> _Parsed:
    """Read the allowed fields of a Phase-1 record / instance-table row: id, family, prompt,
    question, options, duration and phase1. Nothing else is accessed."""
    rec_family = record.get("family")
    if rec_family is not None and rec_family != family:
        raise ValueError(f"Record {record.get('id')!r} belongs to family {rec_family!r}, not {family!r}")
    prompt = record.get("prompt")
    if prompt is not None and prompt != "structured":
        raise ValueError(f"Record {record.get('id')!r} was produced with prompt {prompt!r}; "
                         "extract_features needs structured Phase-1 outputs (use extract_cot_features "
                         "for plain CoT outputs)")
    rid = record.get("id")
    if rid is None or str(rid) == "":
        raise ValueError("Every record needs a non-empty 'id'")
    phase1 = record.get("phase1")
    out = normalise_output(phase1, family) if isinstance(phase1, Mapping) else empty_output()
    options = record.get("options")
    if isinstance(options, str):
        options = [options]
    return _Parsed(
        id=str(rid),
        question=str(record.get("question") or ""),
        options=[str(o) for o in (options or [])],
        duration=_as_float(record.get("duration")),
        answer=out["answer"],
        reasoning=out["reasoning"],
        confidence=_as_float(out["confidence"]),
        counter=out["self_critique"]["counter_argument"],
        missing=out["self_critique"]["missing_evidence"],
        regions=list(out["regions"][:K_REGIONS]),
    )


# ---------------------------------------------------------------------------
# Batched text embeddings (one encoder call per field type)
# ---------------------------------------------------------------------------

class _Embeddings:
    """Encode every non-empty text of one field type in a single encoder call."""

    def __init__(self, encoder: TextEncoderFn):
        self._encoder = encoder
        self._vectors: Dict[str, Dict[Any, np.ndarray]] = {}

    def add(self, field_name: str, items: Dict[Any, str]) -> None:
        keys = [k for k, text in items.items() if text and text.strip()]
        self._vectors[field_name] = {}
        if not keys:
            return
        matrix = np.asarray(self._encoder([items[k] for k in keys]), dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != len(keys):
            raise ValueError(f"text_encoder returned shape {matrix.shape} for {len(keys)} texts ({field_name})")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            matrix = np.where(norms > 0, matrix / norms, np.nan)
        self._vectors[field_name] = {k: matrix[i] for i, k in enumerate(keys)}

    def get(self, field_name: str, key: Any) -> Optional[np.ndarray]:
        return self._vectors.get(field_name, {}).get(key)

    def cos(self, field_a: str, key_a: Any, field_b: str, key_b: Any) -> float:
        a, b = self.get(field_a, key_a), self.get(field_b, key_b)
        if a is None or b is None:
            return float("nan")
        value = float(np.dot(a, b))
        return value if math.isfinite(value) else float("nan")


def _vector_cos(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return float("nan")
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"Media embeddings of different sizes: {a.shape} vs {b.shape}")
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0 or not (math.isfinite(na) and math.isfinite(nb)):
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def _media_similarities(entry: Optional[Mapping[str, Any]], n_regions: int) -> Tuple[float, float]:
    """cos(full, mean of region vectors) and cos(full, element-wise max of region vectors)."""
    if not entry or n_regions == 0:
        return float("nan"), float("nan")
    full = entry.get("full")
    regions = [v for v in list(entry.get("regions") or [])[:n_regions] if v is not None]
    if full is None or not regions:
        return float("nan"), float("nan")
    stack = np.stack([np.asarray(v, dtype=np.float64).ravel() for v in regions])
    return _vector_cos(full, stack.mean(axis=0)), _vector_cos(full, stack.max(axis=0))


def _relevance_noise(seed: int, rid: str, sigma: float) -> np.ndarray:
    """K reproducible N(0, sigma^2) draws for one record (independent of record order)."""
    digest = hashlib.sha256(f"{seed}:{rid}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    return rng.normal(0.0, sigma, size=K_REGIONS)


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _region_texts(p: _Parsed) -> List[str]:
    return [str(r.get("caption") or "") for r in p.regions]


def _joined_captions(p: _Parsed) -> str:
    return "; ".join(c for c in _region_texts(p) if c.strip())


def _all_text(p: _Parsed) -> str:
    parts = [p.answer, p.reasoning, p.counter, p.missing] + _region_texts(p)
    return _cap_words(" ".join(s for s in parts if s and s.strip()), TEXT_MAX_WORDS)


def _embed_all(parsed: List[_Parsed], encoder: TextEncoderFn) -> _Embeddings:
    emb = _Embeddings(encoder)
    emb.add("question", {i: p.question for i, p in enumerate(parsed)})
    emb.add("initial", {i: f"{p.answer} {p.reasoning}".strip() for i, p in enumerate(parsed)})
    emb.add("critique", {i: p.counter for i, p in enumerate(parsed)})
    emb.add("evidence", {i: p.missing for i, p in enumerate(parsed)})
    emb.add("caption", {(i, k): cap for i, p in enumerate(parsed) for k, cap in enumerate(_region_texts(p))})
    emb.add("captions", {i: _joined_captions(p) for i, p in enumerate(parsed)})
    emb.add("all", {i: _all_text(p) for i, p in enumerate(parsed)})
    return emb


def _relevance(emb: _Embeddings, i: int, k: int, caption: str, has_question: bool) -> float:
    """max(0, cos(question, caption)); 0.0 for an empty caption, NaN without a question."""
    if not has_question:
        return float("nan")
    if not caption.strip():
        return 0.0
    return max(0.0, emb.cos("question", i, "caption", (i, k)))


def _region_record(family: str, region: Mapping[str, Any], relevance: float, contains: bool,
                   matched: List[str]) -> Dict[str, Any]:
    cap = fg.caption_name(family)
    rec: Dict[str, Any] = {}
    if family in ("vqa", "video"):
        rec["box"] = list(region["box"])
    if family in ("audio", "video"):
        rec["start"], rec["end"] = region["start"], region["end"]
    rec["confidence"] = region.get("confidence")
    rec[cap] = region.get("caption") or ""
    rec[f"{cap}_relevance"] = relevance
    rec["contains_targets"] = contains
    rec["matched_nouns"] = matched
    return rec


def _record_features(i: int, p: _Parsed, family: str, emb: _Embeddings,
                     media: Optional[Mapping[str, Any]], noise: Optional[np.ndarray]) -> Dict[str, Any]:
    x = fg.x_name(family)
    rp = fg.region_prefix(family)
    agg = fg.aggregate_name(family)
    cap = fg.caption_name(family)
    f: Dict[str, Any] = {}

    # ---- Evidence requirement cues (question, options, missing-evidence statement) ----
    q_terms = textops.terms(p.question)
    q_term_set = set(q_terms)
    targets = textops.target_nouns(p.question, p.options)
    target_set = set(targets)
    categories = textops.question_categories(p.question, family)
    flags = textops.demand_flags(p.question, p.missing, family)
    rel_cue_count = textops.relation_cue_count(p.question, family)
    n_q_targets = sum(1 for t in targets if t in q_term_set)

    f["target_nouns"] = _json(targets)
    f["target_nouns_len"] = float(len(targets))
    for j in range(_N_TARGETS):
        f[f"target_nouns_{j}"] = targets[j] if j < len(targets) else ""
    demand: Dict[str, Any] = {"question_category": categories, "target_noun_count": n_q_targets}
    demand.update({f"requires_{flag}": bool(flags[flag]) for flag in fg.DEMAND_FLAGS[family]})
    demand["relation_cue_count"] = rel_cue_count
    f["demand"] = _json(demand)
    f["demand_question_category"] = _json(categories)
    f["demand_question_category_len"] = float(len(categories))
    for j in range(_N_CATEGORIES):
        f[f"demand_question_category_{j}"] = categories[j] if j < len(categories) else ""
    f["demand_target_noun_count"] = float(n_q_targets)
    for flag in fg.DEMAND_FLAGS[family]:
        f[f"demand_requires_{flag}"] = float(flags[flag])
    f["demand_relation_cue_count"] = float(rel_cue_count)
    f["text_evidence_to_confirm"] = p.missing

    # ---- Per-region quantities ----
    captions = _region_texts(p)
    caption_terms = [set(textops.terms(c)) for c in captions]
    all_caption_terms = set().union(*caption_terms) if caption_terms else set()
    has_question = bool(p.question.strip())
    relevances: List[float] = []
    matched_lists: List[List[str]] = []
    for k, region in enumerate(p.regions):
        rel = _relevance(emb, i, k, captions[k], has_question)
        if noise is not None and math.isfinite(rel):
            rel = min(1.0, max(0.0, rel + float(noise[k])))
        relevances.append(rel)
        matched_lists.append([t for t in targets if t in caption_terms[k]])
    contains = [1.0 if m else 0.0 for m in matched_lists]
    confidences = [_as_float(r.get("confidence")) for r in p.regions]

    # ---- Uncertainty cues (initial answer, confidence, self-critique) ----
    answer_reasoning = f"{p.answer} {p.reasoning}".strip()
    hedges = textops.hedge_terms(answer_reasoning)
    priors = textops.prior_terms(answer_reasoning)
    reasoning_terms = set(textops.terms(p.reasoning))
    cites = textops.cites_evidence(p.reasoning, family) or bool(reasoning_terms & all_caption_terms)
    f["text"] = _json({"initial_answer": p.answer, "confidence": p.confidence, "reasoning": p.reasoning})
    f["text_initial_answer"] = p.answer
    f["text_confidence"] = p.confidence
    f["text_reasoning"] = p.reasoning
    f["text_signals"] = _json({"has_hedges": bool(hedges), "hedge_terms_found": hedges,
                               "cites_visual_evidence": cites, "generic_priors": bool(priors),
                               "prior_terms_found": priors})
    f["text_signals_has_hedges"] = float(bool(hedges))
    f["text_signals_hedge_terms_found"] = _json(hedges)
    f["text_signals_cites_visual_evidence"] = float(cites)
    f["text_signals_generic_priors"] = float(bool(priors))
    f["text_signals_prior_terms_found"] = _json(priors)
    f["text_signals_prior_terms_len"] = float(len(priors))
    f["text_signals_prior_terms_0"] = priors[0] if priors else ""
    f["text_self_critique"] = _json({"neg_reasoning": p.counter})
    f["text_self_critique_neg_reasoning"] = p.counter
    for col in fg.ROUTER_FITTED:
        f[col] = float("nan")

    # ---- Task-dependent evidence availability cues (regions) ----
    records = [_region_record(family, r, relevances[k], bool(contains[k]), matched_lists[k])
               for k, r in enumerate(p.regions)]
    f[x] = _json({"crops" if family == "vqa" else "clips": records})
    f[fg.region_list_column(family)] = _json(records)
    for k in range(K_REGIONS):
        present = k < len(p.regions)
        region = p.regions[k] if present else {}
        f[f"{rp}_{k}"] = _json(records[k]) if present else ""
        if family == "vqa":
            f[f"{rp}_{k}_box"] = _json(region["box"]) if present else ""
            for j in range(4):
                f[f"{rp}_{k}_box_{j}"] = float(region["box"][j]) if present else float("nan")
        else:
            f[f"{rp}_{k}_start"] = float(region["start"]) if present else float("nan")
            f[f"{rp}_{k}_end"] = float(region["end"]) if present else float("nan")
        f[f"{rp}_{k}_confidence"] = confidences[k] if present else float("nan")
        f[f"{rp}_{k}_{cap}"] = captions[k] if present else ""
        f[f"{rp}_{k}_{cap}_relevance"] = relevances[k] if present else float("nan")
        f[f"{rp}_{k}_contains_targets"] = contains[k] if present else float("nan")
        f[f"{rp}_{k}_matched_nouns"] = _json(matched_lists[k]) if present else ""
    for k in (0, 1):
        present = k < len(p.regions)
        matched = matched_lists[k] if present else []
        f[f"{rp}_{k}_matched_nouns_len"] = float(len(matched)) if present else float("nan")
        f[f"{rp}_{k}_matched_nouns_0"] = matched[0] if len(matched) > 0 else ""
    f[f"{rp}_0_matched_nouns_1"] = matched_lists[0][1] if p.regions and len(matched_lists[0]) > 1 else ""

    rel = np.asarray(_finite(relevances), dtype=np.float64)
    conf = np.asarray(_finite(confidences), dtype=np.float64)
    nan = float("nan")
    best = "router_best_caption_relevance" if family == "vqa" else "router_best_description_relevance"
    f[best] = float(rel.max()) if rel.size else nan
    f[f"router_{agg}_relevance_mean"] = float(rel.mean()) if rel.size else nan
    f[f"router_{agg}_relevance_std"] = float(rel.std(ddof=0)) if rel.size else nan
    f[f"router_{agg}_relevance_min"] = float(rel.min()) if rel.size else nan
    f[f"router_{agg}_relevance_max"] = float(rel.max()) if rel.size else nan
    f[f"router_low_relevance_{agg}_ratio"] = float(np.mean(rel < LOW_RELEVANCE_THRESHOLD)) if rel.size else nan
    f[f"router_{agg}_confidence_variance"] = float(conf.var(ddof=0)) if conf.size else nan
    buckets = [relevance_bucket(r) for r in rel]
    shares = {b: (buckets.count(b) / len(buckets) if buckets else nan) for b in fg.RELEVANCE_BUCKETS}
    f[f"router_{agg}_relevance_distribution"] = _json(shares) if buckets else ""
    for b in fg.RELEVANCE_BUCKETS:
        f[f"router_{agg}_rel_dist_{b}"] = shares[b]

    # ---- Additional modality gain cues (overlap of X / graph evidence with the baseline) ----
    ar_terms = set(textops.terms(p.answer)) | reasoning_terms
    n_targets = len(targets)
    gain = _share(sum(1 for t in targets if t in all_caption_terms and t not in ar_terms), n_targets)
    overlap = textops.jaccard(ar_terms, all_caption_terms)
    irrelevant = (1.0 - float(np.mean(contains))) if p.regions else nan
    if family == "audio":
        lengths = [max(0.0, min(r["end"], p.duration) - max(r["start"], 0.0)) for r in p.regions]
        known = math.isfinite(p.duration) and p.duration > 0
        distracting = float(np.mean(lengths)) / p.duration if (p.regions and known) else nan
    else:
        areas = [(r["box"][2] - r["box"][0]) * (r["box"][3] - r["box"][1]) for r in p.regions]
        distracting = float(np.mean(areas)) if areas else nan

    joined = " ".join(c for c in captions if c.strip())
    rel_q = textops.relation_cues(p.question, family)
    rel_r = textops.relation_cues(p.reasoning, family)
    rel_cap = textops.relation_cues(joined, family)
    rel_evidence = set(rel_r) | set(rel_cap)
    relation_match = (sum(1 for c in rel_q if c in rel_evidence) / len(rel_q)) if rel_q else nan
    graph_terms = reasoning_terms | all_caption_terms
    baseline_terms = ar_terms | all_caption_terms
    with_target = [c for c, flag in zip(confidences, contains) if flag and math.isfinite(c)]
    graph = {
        "router_graph_target_node_coverage": _share(len(target_set & baseline_terms), len(target_set)),
        "router_graph_subgraph_confidence": float(np.mean(with_target)) if with_target else 0.0,
        "router_graph_relation_match": relation_match,
        "router_graph_irrelevant_node_ratio": _share(len(graph_terms - target_set), len(graph_terms)),
        "router_graph_spurious_relation_risk": _share(len(rel_evidence - set(rel_q)), len(rel_evidence)),
        "router_graph_clutter_risk": min(1.0, len(graph_terms) / CLUTTER_TERMS),
        "router_graph_attribute_loss_risk": float(flags[fg.ATTRIBUTE_FLAG[family]]),
        "router_graph_marginal_relation_gain": (1.0 - relation_match) if rel_cue_count > 0 else 0.0,
    }
    # Graph side: the target nouns and relation cues that the reasoning mentions; X side: the
    # terms and relation cues of the captions (cue phrases may span several words).
    graph_side = (target_set & reasoning_terms) | set(rel_r)
    x_side = all_caption_terms | set(rel_cap)
    content = "content" if family == "audio" else "entity"
    context = "content" if family == "audio" else "context"
    bundle = {
        f"router_{x}_marginal_coverage_gain": gain,
        f"router_text_{x}_overlap": overlap,
        f"router_{x}_irrelevant_{content}_risk": irrelevant,
        f"router_{x}_distracting_{context}_risk": distracting,
        **graph,
        f"router_{x}_graph_overlap": textops.jaccard(x_side, graph_side),
    }
    f["router"] = _json({k[len("router_"):]: v for k, v in bundle.items()})
    f.update(bundle)

    f["similarity_q_initial"] = emb.cos("question", i, "initial", i)
    f["similarity_q_critique"] = emb.cos("question", i, "critique", i)
    f["similarity_q_evidence"] = emb.cos("question", i, "evidence", i)
    f["similarity_q_caption" if family == "vqa" else "similarity_q_description"] = \
        emb.cos("question", i, "captions", i)
    f["similarity_q_all"] = emb.cos("question", i, "all", i)
    if family in ("vqa", "video"):
        mean_sim, max_sim = _media_similarities(media, len(p.regions))
        if family == "vqa":
            f["similarity_image_cropmean"], f["similarity_image_cropmax"] = mean_sim, max_sim
        else:
            f["similarity_video_clipmean"], f["similarity_video_clipmax"] = mean_sim, max_sim
    return f


def _frame(rows: List[Dict[str, Any]], ids: List[str], cols: List[str], numeric: Sequence[str]) -> pd.DataFrame:
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})[:5]
        raise ValueError(f"Duplicate record ids, e.g. {dup}")
    df = pd.DataFrame.from_records(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    df.index = pd.Index(ids, name="id", dtype=object)
    numeric_set = set(numeric)
    for col in cols:
        if col in numeric_set:
            df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")
        else:
            df[col] = df[col].fillna("").astype(str).astype(object)
    return df


def extract_features(records: Sequence[Mapping[str, Any]], family: str, *,
                     text_encoder: Optional[TextEncoderFn] = None,
                     media_embeddings: Optional[Mapping[str, Mapping[str, Any]]] = None,
                     relevance_noise_sigma: Optional[float] = None,
                     relevance_noise_seed: int = 0) -> pd.DataFrame:
    """Routing features for structured Phase-1 records of one task family.

    Args:
        records: Phase-1 records (structured prompt) or instance-table rows. Only ``id``, ``family``,
            ``prompt``, ``question``, ``options``, ``duration`` and ``phase1`` are read.
        family: "vqa", "audio" or "video".
        text_encoder: ``callable(list[str]) -> ndarray`` with one (L2-normalised) row per text;
            defaults to all-MiniLM-L6-v2 (:class:`aim.embeddings.TextEncoder`). It is called once
            per field type (question, answer + reasoning, critique, evidence, region captions,
            joined captions, all artifacts), never per instance.
        media_embeddings: ``{id: {"full": vec, "regions": [vec | None, ...]}}`` from
            :func:`aim.embeddings.embed_media`; ``None`` leaves the media similarities NaN.
        relevance_noise_sigma: robustness hook for the shifted-scores test: when set, an
            independent N(0, sigma^2) draw is added to the relevance of every caption (then clipped
            to [0, 1]); the draws are reproducible from ``relevance_noise_seed`` and the record id.
        relevance_noise_seed: seed of the relevance perturbation.

    Returns:
        DataFrame indexed by record id with exactly ``feature_groups.columns(family)``.
    """
    if family not in FAMILIES:
        raise KeyError(f"Unknown family {family!r}; expected one of {FAMILIES}")
    parsed = [_parse(r, family) for r in records]
    cols = fg.columns(family)
    if not parsed:
        return _frame([], [], cols, fg.numeric_columns(family))
    if text_encoder is None:
        from aim.embeddings import TextEncoder
        text_encoder = TextEncoder()
    emb = _embed_all(parsed, text_encoder)
    sigma = float(relevance_noise_sigma) if relevance_noise_sigma else 0.0
    rows = []
    expected = set(cols)
    for i, p in enumerate(parsed):
        noise = _relevance_noise(relevance_noise_seed, p.id, sigma) if sigma > 0 else None
        media = media_embeddings.get(p.id) if media_embeddings is not None else None
        row = _record_features(i, p, family, emb, media, noise)
        if set(row) != expected:
            raise RuntimeError(f"Feature row of {p.id!r} does not match Table columns: "
                               f"missing {sorted(expected - set(row))}, extra {sorted(set(row) - expected)}")
        rows.append(row)
    df = _frame(rows, [p.id for p in parsed], cols, fg.numeric_columns(family))
    LOG.debug("Extracted %d x %d %s features", df.shape[0], df.shape[1], family)
    return df


# ---------------------------------------------------------------------------
# Chain-of-thought ablation: features extractable from a plain chain-of-thought response
# ---------------------------------------------------------------------------

def extract_cot_features(records: Sequence[Mapping[str, Any]], *,
                         text_encoder: Optional[TextEncoderFn] = None) -> pd.DataFrame:
    """Routing features of the chain-of-thought ablation (structured prompt replaced by plain CoT).

    Columns (group ``"cot"``): ``cot_answer_words`` and ``cot_reasoning_words`` (whitespace words),
    ``cot_completion_tokens`` (output tokens of the Phase-1 call) and the text ``cot_reasoning``,
    which the router embeds with its text block. Only ``id``, ``prompt``, ``cot`` and ``tokens``
    are read. ``text_encoder`` is accepted for interface symmetry with :func:`extract_features`;
    these features need no embedding of their own.
    """
    del text_encoder  # the reasoning text is embedded by the router's text block
    rows, ids = [], []
    for record in records:
        rid = record.get("id")
        if rid is None or str(rid) == "":
            raise ValueError("Every record needs a non-empty 'id'")
        prompt = record.get("prompt")
        if prompt is not None and prompt != "cot":
            raise ValueError(f"Record {rid!r} was produced with prompt {prompt!r}; "
                             "extract_cot_features needs the plain CoT outputs (prompt 'cot')")
        cot = record.get("cot") or {}
        tokens = record.get("tokens") or {}
        reasoning = str(cot.get("reasoning") or "")
        answer = str(cot.get("answer") or "")
        rows.append({"cot_answer_words": float(len(answer.split())),
                     "cot_reasoning_words": float(len(reasoning.split())),
                     "cot_completion_tokens": _as_float(tokens.get("completion_tokens")),
                     "cot_reasoning": reasoning})
        ids.append(str(rid))
    return _frame(rows, ids, list(fg.COT_COLUMNS), fg.COT_NUMERIC_COLUMNS)
