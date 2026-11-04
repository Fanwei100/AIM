"""Offline evaluation of trained routers on benchmark instance tables.

Every benchmark instance table (``aim.aggregate``) holds the Phase-1 record and the outcomes of
all seven fixed combinations, so AIM is evaluated by replaying the outcome of the routed
combination. Per dataset (and over all rows, ``ALL``) the report gives:

* AIM: accuracy (mean score x 100) and Tkn = Phase-1 ``tokens.total_tokens`` + MAD tokens of the
  routed combination, averaged per instance;
* every fixed combination: accuracy and Tkn = Phase-1 tokens + MAD tokens of that combination;
* Oracle: the best combination of each instance (correct with the lowest tokens, else the lowest
  tokens; :func:`aim.labels.best_combination`);
* routing distribution, fallback rate (empty candidate set), under-fusion rate (the routed
  combination is wrong while a combination that strictly contains it is right) and over-fusion
  rate (a combination strictly contained in the routed one is right and needs fewer MAD tokens);
* the number of instances whose routed (or fixed) combination has no outcome: such instances
  are counted in ``n_missing`` and excluded from that cell's averages, never dropped silently.

With several model folders (router seeds) and/or several tables (inference runs), every
(router, table) pair is evaluated and the report gives the mean and the sample standard
deviation (ddof = 1) over the pairs.

``--perturb NAME --perturb_seed S`` evaluates under an input perturbation without retraining:
``aim.perturb.apply(records, NAME, S)`` modifies the Phase-1 records before feature extraction;
if ``aim.perturb`` also defines ``apply_features(frame, NAME, S, family)``, it modifies the
routing-feature matrix (after the router-fitted confidence features are filled). For
``shift_scores`` the caption relevances receive N(0, sigma^2) noise inside feature extraction.
Outcomes and token counts always come from the unmodified table.

Usage::

    python -m aim.evaluate --model_dir models/vqa/aim --table outputs/tables/vqa/eval.jsonl
    python -m aim.evaluate --model_dir models/vqa/aim/seed_0 ... models/vqa/aim/seed_4 --table ...
    python -m aim.evaluate --model_dir models/vqa/aim --table run1.jsonl run2.jsonl run3.jsonl

Outputs (``--out``, default ``outputs/eval/<family>/<run>``): ``metrics.json``, ``metrics.csv``,
``routing.csv`` and ``decisions.csv``.
"""
from __future__ import annotations

import argparse
import copy
import csv
import importlib
import json
import logging
import math
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import pandas as pd

from aim import router as R
from aim.aggregate import read_table
from aim.config import PERTURB_SIGMA
from aim.labels import best_combination, outcome_correct, outcome_score, outcome_tokens
from aim.modalities import COMBINATIONS, is_strict_subset

LOG = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
ALL = "ALL"
AIM_METHOD = "AIM"
ORACLE = "Oracle"
METHODS = (AIM_METHOD,) + COMBINATIONS + (ORACLE,)
RATE_KEYS = ("fallback_rate", "under_fusion_rate", "over_fusion_rate")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def phase1_tokens(row: Mapping[str, Any]) -> float:
    """Total tokens of the Phase-1 structured baseline call of one instance."""
    tokens = row.get("tokens")
    value = tokens.get("total_tokens") if isinstance(tokens, Mapping) else None
    try:
        out = float(value)
    except (TypeError, ValueError):
        out = float("nan")
    if not math.isfinite(out):
        raise ValueError(f"Instance {row.get('dataset')}/{row.get('id')} has no Phase-1 tokens.total_tokens")
    return out


def fusion_flags(outcomes: Mapping[str, Mapping[str, Any]], combination: str) -> tuple:
    """(under-fused, over-fused) for an instance routed to ``combination`` (outcome must exist).

    Under-fusion: the routed combination is wrong while a combination that strictly contains it
    is right. Over-fusion: a combination strictly contained in the routed one is right and needs
    fewer MAD tokens. Missing outcomes are ignored.
    """
    routed = outcomes[combination]
    routed_tokens = outcome_tokens(routed)
    under = not outcome_correct(routed) and any(
        outcome_tokens(outcomes.get(s)) is not None and outcome_correct(outcomes[s])
        for s in COMBINATIONS if is_strict_subset(combination, s))
    over = any(
        outcome_tokens(outcomes.get(s)) is not None and outcome_correct(outcomes[s])
        and outcome_tokens(outcomes[s]) < routed_tokens
        for s in COMBINATIONS if is_strict_subset(s, combination))
    return bool(under), bool(over)


def _cell(scores: List[float], tokens: List[float], n_missing: int) -> Dict[str, Any]:
    return {"acc": 100.0 * statistics.fmean(scores) if scores else float("nan"),
            "tkn": statistics.fmean(tokens) if tokens else float("nan"),
            "n": len(scores), "n_missing": n_missing}


def _summarize_group(rows: Sequence[Mapping[str, Any]], decisions: Mapping[str, R.Decision]) -> Dict[str, Any]:
    scores: Dict[str, List[float]] = {m: [] for m in METHODS}
    tokens: Dict[str, List[float]] = {m: [] for m in METHODS}
    missing: Counter = Counter()
    routed: Counter = Counter()
    fallback = under = over = 0
    for row in rows:
        outcomes = row.get("outcomes") or {}
        base = phase1_tokens(row)
        decision = decisions[R.instance_key(row)]
        picks = {AIM_METHOD: decision.combination, ORACLE: best_combination(outcomes)}
        picks.update({c: c for c in COMBINATIONS})
        for method, comb in picks.items():
            out = outcomes.get(comb) if comb is not None else None
            score, tok = outcome_score(out), outcome_tokens(out)
            if score is None or tok is None:
                missing[method] += 1
                continue
            scores[method].append(score)
            tokens[method].append(base + tok)
        routed[decision.combination] += 1
        fallback += int(decision.fallback)
        if outcome_tokens(outcomes.get(decision.combination)) is not None:
            u, o = fusion_flags(outcomes, decision.combination)
            under += int(u)
            over += int(o)
    n = len(rows)
    n_scored = len(scores[AIM_METHOD])
    return {
        "n": n,
        "methods": {m: _cell(scores[m], tokens[m], missing[m]) for m in METHODS},
        "routing": {c: routed[c] / n if n else float("nan") for c in COMBINATIONS},
        "fallback_rate": fallback / n if n else float("nan"),
        "under_fusion_rate": under / n_scored if n_scored else float("nan"),
        "over_fusion_rate": over / n_scored if n_scored else float("nan"),
    }


def summarize(rows: Sequence[Mapping[str, Any]], decisions: Mapping[str, R.Decision]) -> Dict[str, Any]:
    """Per-dataset metrics (plus ``ALL``) of routing ``decisions`` (keyed by instance key) on ``rows``."""
    missing = [R.instance_key(r) for r in rows if R.instance_key(r) not in decisions]
    if missing:
        raise KeyError(f"{len(missing)} instance(s) have no routing decision, e.g. {missing[:5]}")
    by_dataset: Dict[str, List[Mapping[str, Any]]] = {}
    for row in rows:
        by_dataset.setdefault(str(row["dataset"]), []).append(row)
    out = {ds: _summarize_group(group, decisions) for ds, group in by_dataset.items()}
    if rows:
        out[ALL] = _summarize_group(rows, decisions)
    for ds, summary in out.items():
        missing_aim = summary["methods"][AIM_METHOD]["n_missing"]
        if missing_aim:
            LOG.warning("%s: %d instance(s) lack the outcome of their routed combination; they are excluded from "
                        "the AIM averages and reported as n_missing", ds, missing_aim)
    return out


def aggregate_runs(values: Sequence[Any]) -> Any:
    """Mean and sample standard deviation (ddof = 1; 0 for a single run) of nested metric dicts."""
    present = [v for v in values if v is not None]
    if not present:
        return None
    if isinstance(present[0], Mapping):
        keys: List[str] = []
        for value in present:
            keys += [k for k in value if k not in keys]
        return {k: aggregate_runs([v.get(k) for v in present if isinstance(v, Mapping)]) for k in keys}
    numbers = [float(v) for v in present if isinstance(v, (int, float)) and math.isfinite(float(v))]
    if not numbers:
        return {"mean": float("nan"), "std": float("nan"), "n_runs": 0}
    std = statistics.stdev(numbers) if len(numbers) > 1 else 0.0
    return {"mean": statistics.fmean(numbers), "std": std, "n_runs": len(numbers)}


# ---------------------------------------------------------------------------
# Perturbations
# ---------------------------------------------------------------------------

@dataclass
class Perturbation:
    """Input perturbation applied at evaluation time (the router is not retrained)."""

    name: str
    seed: int
    records: Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]]
    feature_hook: Optional[Callable[[pd.DataFrame], pd.DataFrame]]
    relevance_noise_sigma: Optional[float]


def load_perturbation(name: str, seed: int, family: str) -> Perturbation:
    """Bind ``aim.perturb`` (imported lazily) to ``name`` and ``seed``."""
    try:
        module = importlib.import_module("aim.perturb")
    except ModuleNotFoundError as exc:
        if exc.name not in ("aim.perturb", None):
            raise
        raise RuntimeError("--perturb needs the perturbation module aim/perturb.py, which is not available in "
                           "this checkout") from exc

    def records(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out = list(module.apply(copy.deepcopy(list(rows)), name, seed))
        if [R.instance_key(r) for r in out] != [R.instance_key(r) for r in rows]:
            raise ValueError(f"aim.perturb.apply({name!r}) must return one record per input record, in order")
        return out

    hook = None
    if hasattr(module, "apply_features"):
        def hook(frame: pd.DataFrame) -> pd.DataFrame:
            return module.apply_features(frame, name, seed, family)
    sigma = PERTURB_SIGMA if name == "shift_scores" else None
    return Perturbation(name, seed, records, hook, sigma)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(model_dirs: Sequence[str], tables: Sequence[str], *, perturb: Optional[str] = None,
             perturb_seed: int = 0, media_cache: Optional[str] = None, no_media: bool = False,
             text_encoder=None) -> Dict[str, Any]:
    """Evaluate every router in ``model_dirs`` on every table in ``tables``."""
    if not model_dirs or not tables:
        raise ValueError("At least one model folder and one table are required")
    routers = [R.AIMRouter.load(d) for d in model_dirs]
    family = routers[0].family
    if any(r.family != family for r in routers):
        raise ValueError(f"All routers must belong to one family, got {sorted({r.family for r in routers})}")
    table_rows = [read_table(t) for t in tables]
    for path, rows in zip(tables, table_rows):
        foreign = sorted({str(r.get("dataset")) for r in rows if r.get("family") not in (None, family)})
        if foreign:
            raise ValueError(f"{path} contains instances of another family ({foreign}); the routers are {family!r}")
        keys = [R.instance_key(r) for r in rows]
        if len(set(keys)) != len(keys):
            raise ValueError(f"{path} contains duplicate instances")
        for model_dir in model_dirs:
            R.assert_disjoint_from_training(keys, model_dir)
    pert = load_perturbation(perturb, perturb_seed, family) if perturb else None
    if text_encoder is None:
        text_encoder = R.make_text_encoder()
    cache_dir = media_cache or str(REPO_ROOT / "outputs" / "cache" / "embeddings")
    if no_media and any(r.needs_media for r in routers):
        LOG.warning("--no_media: media-based features are NaN and the media blocks are zero with presence flags 0, "
                    "unlike training")
    runs: List[Dict[str, Any]] = []
    for table, rows in zip(tables, table_rows):
        inputs = pert.records(rows) if pert else rows
        media = None
        if not no_media and any(r.needs_media for r in routers):
            media = R.embed_records_media(inputs, family, cache_dir)
        features: Dict[tuple, pd.DataFrame] = {}
        for model_dir, router in zip(model_dirs, routers):
            use_media = router.needs_media and not no_media
            key = (router.feature_set, use_media)
            if key not in features:
                features[key] = router.featurize(
                    inputs, text_encoder, media if use_media else None,
                    relevance_noise_sigma=pert.relevance_noise_sigma if pert else None,
                    relevance_noise_seed=perturb_seed)
            decisions = router.route(features[key], text_encoder, media if use_media else None,
                                     feature_hook=pert.feature_hook if pert else None)
            runs.append({"model_dir": R.portable_path(model_dir), "table": R.portable_path(table), "tau": router.tau,
                         "delta_uf": router.delta_uf, "summary": summarize(rows, decisions),
                         "decisions": decisions})
            LOG.info("%s on %s: AIM acc %.2f, Tkn %.1f", model_dir, table,
                     runs[-1]["summary"].get(ALL, {}).get("methods", {}).get(AIM_METHOD, {}).get("acc", float("nan")),
                     runs[-1]["summary"].get(ALL, {}).get("methods", {}).get(AIM_METHOD, {}).get("tkn", float("nan")))
    return {"family": family, "model_dirs": [R.portable_path(d) for d in model_dirs],
            "tables": [R.portable_path(t) for t in tables],
            "perturb": perturb, "perturb_seed": perturb_seed if perturb else None, "runs": runs,
            "summary": aggregate_runs([run["summary"] for run in runs])}


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _stat(cell: Optional[Mapping[str, Any]], field: str) -> Any:
    if not cell or field not in cell or cell[field] is None:
        return ""
    return cell[field]


def write_outputs(result: Mapping[str, Any], out_dir) -> Path:
    """Write metrics.json, metrics.csv, routing.csv and decisions.csv to ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in result.items() if k != "runs"}
    payload["runs"] = [{k: v for k, v in run.items() if k != "decisions"} for run in result["runs"]]
    (out / "metrics.json").write_text(json.dumps(_json_safe(payload), indent=2), encoding="utf-8")
    summary = result["summary"] or {}
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "method", "acc_mean", "acc_std", "tkn_mean", "tkn_std", "n_mean",
                         "n_missing_mean", "n_runs"])
        for dataset, block in summary.items():
            for method in METHODS:
                cell = (block.get("methods") or {}).get(method) or {}
                writer.writerow([dataset, method, _stat(cell.get("acc"), "mean"), _stat(cell.get("acc"), "std"),
                                 _stat(cell.get("tkn"), "mean"), _stat(cell.get("tkn"), "std"),
                                 _stat(cell.get("n"), "mean"), _stat(cell.get("n_missing"), "mean"),
                                 _stat(cell.get("acc"), "n_runs")])
    with open(out / "routing.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        header = ["dataset"]
        for name in RATE_KEYS + tuple(f"share_{c}" for c in COMBINATIONS):
            header += [f"{name}_mean", f"{name}_std"]
        writer.writerow(header)
        for dataset, block in summary.items():
            line = [dataset]
            for name in RATE_KEYS:
                line += [_stat(block.get(name), "mean"), _stat(block.get(name), "std")]
            for comb in COMBINATIONS:
                cell = (block.get("routing") or {}).get(comb)
                line += [_stat(cell, "mean"), _stat(cell, "std")]
            writer.writerow(line)
    with open(out / "decisions.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model_dir", "table", "instance", "combination", "fallback"]
                        + [f"p_{c}" for c in COMBINATIONS] + [f"c_{c}" for c in COMBINATIONS])
        for run in result["runs"]:
            for key, decision in run["decisions"].items():
                writer.writerow([run["model_dir"], run["table"], key, decision.combination, int(decision.fallback)]
                                + [f"{decision.p[c]:.6f}" for c in COMBINATIONS]
                                + [f"{decision.c[c]:.2f}" for c in COMBINATIONS])
    return out


def default_run_name(model_dirs: Sequence[str], perturb: Optional[str], perturb_seed: int) -> str:
    """Folder name of an evaluation: the parent of seed folders, else the (first) model folder name."""
    paths = [Path(d).resolve() for d in model_dirs]
    if len(paths) > 1 and len({p.parent for p in paths}) == 1:
        name = paths[0].parent.name
    else:
        name = paths[0].name
    return f"{name}_{perturb}_s{perturb_seed}" if perturb else name


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained routers on benchmark instance tables.")
    parser.add_argument("--model_dir", nargs="+", required=True, help="one router folder, or one per seed")
    parser.add_argument("--table", nargs="+", required=True, help="benchmark instance table(s), one per run")
    parser.add_argument("--perturb", default=None, help="name of an aim.perturb perturbation")
    parser.add_argument("--perturb_seed", type=int, default=0)
    parser.add_argument("--media_cache", default=None, help="media embedding cache (default outputs/cache/embeddings)")
    parser.add_argument("--no_media", action="store_true", help="do not compute media embeddings")
    parser.add_argument("--run", default=None, help="name of the output folder under outputs/eval/<family>/")
    parser.add_argument("--out", default=None, help="output folder (overrides --run)")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    result = evaluate(args.model_dir, args.table, perturb=args.perturb, perturb_seed=args.perturb_seed,
                      media_cache=args.media_cache, no_media=args.no_media)
    family = result["family"]
    out = Path(args.out) if args.out else (
        REPO_ROOT / "outputs" / "eval" / family / (args.run or default_run_name(args.model_dir, args.perturb,
                                                                               args.perturb_seed)))
    write_outputs(result, out)
    for dataset, block in (result["summary"] or {}).items():
        aim_cell = block["methods"][AIM_METHOD]
        LOG.info("%-12s AIM acc %.2f +- %.2f | Tkn %.0f +- %.0f | fallback %.3f", dataset, aim_cell["acc"]["mean"],
                 aim_cell["acc"]["std"], aim_cell["tkn"]["mean"], aim_cell["tkn"]["std"],
                 block["fallback_rate"]["mean"])
    LOG.info("Wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
