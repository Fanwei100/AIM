"""Train the adaptive modality router on an auxiliary instance table.

Steps:

1. read the auxiliary instance table (``aim.aggregate``) and refuse any instance that does not
   belong to the auxiliary datasets of the family (benchmarks are never used for training,
   calibration or threshold search);
2. extract the routing features once (text encoder all-MiniLM-L6-v2; media embeddings with the
   on-disk cache unless ``--no_media``);
3. per seed: split the instances 60/20/20 into train/val/test, stratified by dataset (the seed
   controls the split and the ``random_state`` of every model and PCA); fit the input
   transforms and the per-combination classifiers and regressors on train, the Platt calibrators
   on val, optionally search (tau, delta_uf) on val (``--grid_search``), and report metrics on
   the held-out test split;
4. save the artifacts: ``router.json``, ``*.joblib`` (models, calibrators, PCAs), ``splits.json``
   (instance keys per split), ``metrics_test.json`` and, with ``--grid_search``,
   ``grid_search.json``.

Usage::

    python -m aim.train --family vqa --table outputs/tables/vqa/aux.jsonl
    python -m aim.train --family audio --table outputs/tables/audio/aux.jsonl --seeds 0 1 2 3 4
    python -m aim.train --family vqa --table ... --feature_set confidence
    python -m aim.train --family vqa --table ... --drop_group uncertainty
    python -m aim.train --family vqa --table outputs/tables/vqa/aux_cot.jsonl --feature_set cot
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from aim import feature_groups as fg
from aim import router as R
from aim.aggregate import read_table
from aim.config import AUX_SPLIT_FRACTIONS, DEFAULT_SEED, FAMILIES
from aim.evaluate import summarize
from aim.modalities import COMBINATIONS

LOG = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLIT_NAMES = ("train", "val", "test")


def split_keys(rows: Sequence[Mapping[str, Any]], seed: int,
               fractions: Mapping[str, float] = AUX_SPLIT_FRACTIONS) -> Dict[str, List[str]]:
    """Seeded train/val/test split of instance keys, stratified by dataset.

    Within each dataset (in sorted order) the sorted keys are shuffled with one
    ``numpy.random.RandomState(seed)``; the first round(0.6 n) keys go to train, the next
    round(0.2 n) to val and the rest to test.
    """
    by_dataset: Dict[str, List[str]] = defaultdict(list)
    for row in rows:
        by_dataset[str(row["dataset"])].append(R.instance_key(row))
    rng = np.random.RandomState(seed)
    out: Dict[str, List[str]] = {name: [] for name in SPLIT_NAMES}
    for dataset in sorted(by_dataset):
        keys = sorted(by_dataset[dataset])
        if len(set(keys)) != len(keys):
            raise ValueError(f"Duplicate instances in dataset {dataset}")
        shuffled = [keys[i] for i in rng.permutation(len(keys))]
        n = len(keys)
        n_train = int(math.floor(fractions["train"] * n + 0.5))
        n_val = min(int(math.floor(fractions["val"] * n + 0.5)), n - n_train)
        out["train"] += shuffled[:n_train]
        out["val"] += shuffled[n_train:n_train + n_val]
        out["test"] += shuffled[n_train + n_val:]
    return out


def model_quality(P: pd.DataFrame, C: pd.DataFrame, rows: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Per combination: Brier score, log loss and ROC AUC of p(q, a); MAE and RMSE of c(q, a)."""
    from sklearn.metrics import log_loss, roc_auc_score
    keys = [R.instance_key(r) for r in rows]
    out: Dict[str, Dict[str, Any]] = {}
    for comb in COMBINATIONS:
        labels, costs, mask = R.outcome_targets(rows, comb)
        entry: Dict[str, Any] = {"n": int(mask.sum())}
        if mask.any():
            p = P.loc[keys, comb].to_numpy(dtype=float)[mask]
            c = C.loc[keys, comb].to_numpy(dtype=float)[mask]
            entry["brier"] = float(np.mean((p - labels) ** 2))
            entry["log_loss"] = float(log_loss(labels, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1]))
            entry["auc"] = float(roc_auc_score(labels, p)) if 0 < labels.sum() < labels.size else None
            entry["cost_mae"] = float(np.mean(np.abs(c - costs)))
            entry["cost_rmse"] = float(np.sqrt(np.mean((c - costs) ** 2)))
        out[comb] = entry
    return out


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def _finite(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def train_one(rows: Sequence[Mapping[str, Any]], family: str, seed: int, out_dir: Path, *,
              features: pd.DataFrame, text_encoder, media=None, feature_set: str = "all",
              drop_group: Optional[str] = None, use_media: bool = True, grid_search: bool = False,
              table: Optional[str] = None) -> R.AIMRouter:
    """Train, test and save one router (one seed)."""
    split = split_keys(rows, seed)
    by_key = {R.instance_key(r): r for r in rows}
    part = {name: [by_key[k] for k in split[name]] for name in SPLIT_NAMES}
    LOG.info("Seed %d: %d train / %d val / %d test instances", seed, *(len(part[n]) for n in SPLIT_NAMES))
    router = R.AIMRouter(family, feature_set, drop_group, seed=seed, use_media=use_media)
    router.fit(part["train"], part["val"], features, text_encoder, media)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid = None
    if grid_search:
        P_val, C_val = router.predict(features.loc[split["val"]], text_encoder, media)
        tau, delta_uf, grid = R.grid_search_thresholds(P_val, C_val, part["val"])
        router.tau, router.delta_uf, router.threshold_source = tau, delta_uf, "grid_search"
        LOG.info("Seed %d: grid search on val selected tau=%.2f, delta_uf=%.2f", seed, tau, delta_uf)
        _write_json(out_dir / "grid_search.json", _finite({"selected": {"tau": tau, "delta_uf": delta_uf},
                                                           "criterion": "max val accuracy, ties -> fewer MAD tokens",
                                                           "grid": grid}))
    P_test, C_test = router.predict(features.loc[split["test"]], text_encoder, media)
    decisions = R.decide(P_test, C_test, router.tau, router.delta_uf)
    metrics = {"split": "test", "n": len(part["test"]), "tau": router.tau, "delta_uf": router.delta_uf,
               "routing": summarize(part["test"], decisions) if part["test"] else {},
               "models": model_quality(P_test, C_test, part["test"])}
    router.save(out_dir, extra={"table": table, "split_fractions": dict(AUX_SPLIT_FRACTIONS),
                                "split_sizes": {n: len(split[n]) for n in SPLIT_NAMES}})
    _write_json(out_dir / R.SPLITS_FILE, split)
    _write_json(out_dir / "metrics_test.json", _finite(metrics))
    aim_all = metrics["routing"].get("ALL", {}).get("methods", {}).get("AIM", {})
    LOG.info("Seed %d: test AIM acc %.2f, Tkn %.1f -> %s", seed, aim_all.get("acc", float("nan")),
             aim_all.get("tkn", float("nan")), out_dir)
    return router


def default_run_name(feature_set: str, drop_group: Optional[str]) -> str:
    if drop_group:
        return f"drop_{drop_group}"
    return "aim" if feature_set == "all" else feature_set


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the adaptive modality router on auxiliary data.")
    parser.add_argument("--family", required=True, choices=FAMILIES)
    parser.add_argument("--table", required=True, help="auxiliary instance table, e.g. outputs/tables/vqa/aux.jsonl")
    parser.add_argument("--out", default=None, help="output folder (default models/<family>/<run>)")
    parser.add_argument("--run", default=None, help="run name of the default output folder")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=DEFAULT_SEED)
    seeds.add_argument("--seeds", type=int, nargs="+", help="train one router per seed (sub-folders seed_<s>)")
    parser.add_argument("--feature_set", default="all", choices=fg.FEATURE_SETS + (fg.COT_GROUP,))
    parser.add_argument("--drop_group", default=None, choices=fg.GROUPS,
                        help="remove one feature group from the full feature set")
    parser.add_argument("--grid_search", action="store_true",
                        help="search tau in [0.30, 0.80] and delta_uf in [0.01, 0.20] (step 0.01) on val")
    parser.add_argument("--media_cache", default=None, help="media embedding cache (default outputs/cache/embeddings)")
    parser.add_argument("--no_media", action="store_true", help="train without media embeddings")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    rows = read_table(args.table)
    if not rows:
        raise ValueError(f"{args.table} is empty")
    R.check_training_rows(rows, args.family)
    seeds = list(args.seeds) if args.seeds else [args.seed]
    template = R.AIMRouter(args.family, args.feature_set, args.drop_group, seed=seeds[0], use_media=not args.no_media)
    text_encoder = R.make_text_encoder()
    media = None
    if template.needs_media:
        cache_dir = args.media_cache or str(REPO_ROOT / "outputs" / "cache" / "embeddings")
        media = R.embed_records_media(rows, args.family, cache_dir)
    features = template.featurize(rows, text_encoder, media)
    out_root = Path(args.out) if args.out else (
        REPO_ROOT / "models" / args.family / (args.run or default_run_name(args.feature_set, args.drop_group)))
    for seed in seeds:
        out_dir = out_root / f"seed_{seed}" if args.seeds else out_root
        train_one(rows, args.family, seed, out_dir, features=features, text_encoder=text_encoder, media=media,
                  feature_set=args.feature_set, drop_group=args.drop_group, use_media=not args.no_media,
                  grid_search=args.grid_search, table=R.portable_path(args.table))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
