"""SHAP feature importance of a trained router.

On a split of the router's auxiliary table (default: the held-out test split of ``splits.json``)
the model input is rebuilt exactly as at routing time (:meth:`aim.router.AIMRouter.featurize`
and :meth:`aim.router.ModelInputs.transform`; column names from ``router.json``), and for every
combination the SHAP values of the correctness classifier and of the token-cost regressor are
computed with ``shap.TreeExplainer`` (exact tree-path-dependent algorithm, no background sample).
For each model type:

* importance of a model-input column = mean |SHAP| over the instances, averaged over the
  combinations (a combination whose classifier is a constant model is skipped with a warning);
* per-feature importance of the numeric routing features, drawn as horizontal bars coloured by
  feature group; the text and media embedding blocks (PCA components and presence flags) are
  reported per block (sum over the block's columns) and are not drawn;
* group shares: the importance of each feature group as a percentage of the total importance of
  the numeric routing features.

Classifier SHAP values explain the margin (log-odds) of the uncalibrated tree ensemble; Platt
scaling is monotone and is not part of the explained model. Only CatBoost, LightGBM and XGBoost
models are explained; any other model type raises ``TypeError``.

Usage::

    python -m aim.analysis.shap_analysis --model_dir models/vqa/aim --table outputs/tables/vqa/aux.jsonl

Outputs (``--out``, default ``outputs/analysis/shap/<family>/<model folder name>``):
``shap_<model>.csv`` (numeric features: group, mean |SHAP|, share of the numeric total and the
importance per combination), ``shap_<model>.png`` with ``<model>`` = classifier / regressor, and
``shap_summary.json`` (group shares, blocks, skipped combinations).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from aim import feature_groups as fg
from aim import router as R
from aim.aggregate import read_table
from aim.analysis import GROUP_COLORS, INK, MUTED_INK, OUTPUT_ROOT, REPO_ROOT, pyplot, write_json
from aim.modalities import COMBINATIONS

LOG = logging.getLogger(__name__)

MODEL_TYPES = ("classifier", "regressor")
MODEL_TITLES = {"classifier": "correctness classifier", "regressor": "token-cost regressor"}
FAMILY_TITLES = {"vqa": "VQA", "audio": "Audio-QA", "video": "Video-QA"}
TREE_BACKENDS = ("catboost", "lightgbm", "xgboost")
SPLIT_NAMES = ("train", "val", "test")


def split_rows(model_dir, table, split: str = "test") -> List[Dict[str, Any]]:
    """Rows of ``table`` that form ``split`` of the router in ``model_dir`` (in ``splits.json`` order)."""
    keys = list(R.load_splits(model_dir).get(split) or [])
    if not keys:
        raise ValueError(f"The {split!r} split of the router in {model_dir} is empty or absent")
    table_rows = read_table(table)
    by_key = {R.instance_key(row): row for row in table_rows}
    if len(by_key) != len(table_rows):
        raise ValueError(f"{table} contains duplicate instances")
    missing = [k for k in keys if k not in by_key]
    if missing:
        raise ValueError(f"{len(missing)} instance(s) of the {split!r} split are not in {table}, e.g. {missing[:5]}; "
                         "pass the auxiliary table the router was trained on")
    return [by_key[k] for k in keys]


def model_matrix(router: R.AIMRouter, rows: Sequence[Mapping[str, Any]], text_encoder, media=None) -> pd.DataFrame:
    """Model input of ``rows`` exactly as the router builds it for routing."""
    features = router.featurize(rows, text_encoder, media)
    return router.inputs.transform(features, text_encoder, media if router.use_media else None)


def tree_shap(model, X: np.ndarray) -> np.ndarray:
    """Exact SHAP values (rows x columns) of a CatBoost, LightGBM or XGBoost model; for a binary
    classifier, the values of the positive class (margin space)."""
    backend = type(model).__module__.split(".")[0]
    if backend not in TREE_BACKENDS:
        raise TypeError(f"{type(model).__name__} is not a CatBoost, LightGBM or XGBoost model; exact TreeSHAP values "
                        "are only computed for these tree ensembles")
    try:
        import shap
    except ImportError as exc:
        raise ImportError("The SHAP analysis needs the 'shap' package (pip install shap)") from exc
    values = shap.TreeExplainer(model).shap_values(X)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values, dtype=float)
    if values.ndim == 3:
        values = values[..., -1]
    if values.shape != X.shape:
        raise ValueError(f"SHAP values of shape {values.shape} do not match the model input {X.shape}")
    return values


def explain(router: R.AIMRouter, X: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Mean |SHAP| per combination (rows) and model-input column (columns), per model type."""
    matrix = X.to_numpy(dtype=float)
    out: Dict[str, Dict[str, Any]] = {}
    for kind in MODEL_TYPES:
        models = router.classifiers if kind == "classifier" else router.regressors
        values: Dict[str, np.ndarray] = {}
        skipped: List[str] = []
        for comb in COMBINATIONS:
            model = models[comb]
            if isinstance(model, R.ConstantClassifier):
                LOG.warning("Combination %s: the %s is a constant model (single-class training labels) and is skipped",
                            comb, MODEL_TITLES[kind])
                skipped.append(comb)
                continue
            values[comb] = np.abs(tree_shap(model, matrix)).mean(axis=0)
        frame = pd.DataFrame([values[c] for c in values], index=list(values), columns=list(X.columns))
        out[kind] = {"per_combination": frame, "skipped": skipped}
    return out


def block_of(family: str, column: str) -> Optional[str]:
    """Embedding block of a model-input column (``"text"`` or ``"media_<slot>"``), else None."""
    if column.startswith("text_pca_"):
        return "text"
    for slot in R.MEDIA_SLOTS[family]:
        if column.startswith(f"media_{slot}_pca_") or column == f"media_{slot}_present":
            return f"media_{slot}"
    return None


def summarize(router: R.AIMRouter, per_combination: pd.DataFrame) -> Dict[str, Any]:
    """Feature table, group shares (%) and block importances from per-combination mean |SHAP|."""
    family = router.family
    mean = per_combination.mean(axis=0)
    numeric = list(router.inputs.numeric)
    features = pd.DataFrame({"feature": numeric, "group": [fg.group_of(family, c) for c in numeric],
                             "mean_abs_shap": mean.reindex(numeric).to_numpy(dtype=float)})
    total = float(features["mean_abs_shap"].sum())
    if total <= 0:
        LOG.warning("The numeric features have zero total importance; shares are undefined")
    features["share_pct"] = features["mean_abs_shap"] / total * 100.0 if total > 0 else np.nan
    for comb in per_combination.index:
        features[f"mean_abs_shap_{comb}"] = per_combination.loc[comb].reindex(numeric).to_numpy(dtype=float)
    features = features.sort_values("mean_abs_shap", ascending=False, kind="mergesort").reset_index(drop=True)
    order = [g for g in fg.GROUPS + (fg.COT_GROUP,) if g in set(features["group"])]
    shares = {g: (float(features.loc[features["group"] == g, "mean_abs_shap"].sum()) / total * 100.0
                  if total > 0 else float("nan")) for g in order}
    blocks: Dict[str, Dict[str, Any]] = {}
    for column in per_combination.columns:
        block = block_of(family, column)
        if block is not None:
            entry = blocks.setdefault(block, {"n_columns": 0, "mean_abs_shap": 0.0})
            entry["n_columns"] += 1
            entry["mean_abs_shap"] += float(mean[column])
    return {"features": features, "group_shares_pct": shares, "blocks": blocks, "numeric_total": total,
            "all_columns_total": float(mean.sum())}


def plot(features: pd.DataFrame, shares: Mapping[str, float], family: str, kind: str, path: Path) -> Path:
    """Horizontal bars of the numeric features (largest on top), coloured by group, with a legend."""
    from matplotlib.patches import Patch
    plt = pyplot()
    n = len(features)
    fig, ax = plt.subplots(figsize=(8.0, max(2.5, 0.2 * n + 1.4)))
    y = np.arange(n)[::-1]
    ax.barh(y, features["mean_abs_shap"], height=0.72, color=[GROUP_COLORS[g] for g in features["group"]],
            edgecolor="white", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(features["feature"], fontsize=7, color=INK)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("mean |SHAP| (averaged over combinations)", color=INK)
    ax.set_title(f"{FAMILY_TITLES.get(family, family)} {MODEL_TITLES[kind]}: numeric routing features",
                 color=INK, fontsize=10)
    ax.tick_params(axis="x", colors=MUTED_INK, labelsize=8)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [Patch(facecolor=GROUP_COLORS[g], label=f"{fg.group_display(family, g)} ({share:.1f}%)")
               for g, share in shares.items()]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def run(model_dir, table, *, split: str = "test", out=None, text_encoder=None, media_cache=None,
        no_media: bool = False) -> Dict[str, Any]:
    """Explain every combination's classifier and regressor of the router in ``model_dir``."""
    router = R.AIMRouter.load(model_dir)
    names = json.loads((Path(model_dir) / R.ROUTER_FILE).read_text(encoding="utf-8"))["model_input_columns"]
    rows = split_rows(model_dir, table, split)
    if text_encoder is None:
        text_encoder = R.make_text_encoder()
    media = None
    if router.needs_media:
        if no_media:
            LOG.warning("--no_media: media-based features are NaN and the media blocks are zero, unlike training")
        else:
            media = R.embed_records_media(rows, router.family,
                                          media_cache or str(REPO_ROOT / "outputs" / "cache" / "embeddings"))
    X = model_matrix(router, rows, text_encoder, media)
    if list(X.columns) != list(names):
        raise ValueError(f"The rebuilt model input does not match model_input_columns of {model_dir}")
    out_dir = Path(out) if out else OUTPUT_ROOT / "shap" / router.family / Path(model_dir).resolve().name
    summary: Dict[str, Any] = {
        "family": router.family, "feature_set": router.feature_set, "drop_group": router.drop_group,
        "model_dir": R.portable_path(model_dir), "table": R.portable_path(table), "split": split,
        "n_instances": len(rows), "n_numeric_features": len(router.inputs.numeric),
        "n_model_input_columns": len(names), "explainer": "shap.TreeExplainer (tree_path_dependent)", "models": {},
    }
    for kind, result in explain(router, X).items():
        per_combination = result["per_combination"]
        entry: Dict[str, Any] = {"combinations": list(per_combination.index), "skipped": result["skipped"]}
        if per_combination.empty:
            LOG.warning("No %s could be explained (every combination was skipped)", MODEL_TITLES[kind])
            summary["models"][kind] = entry
            continue
        stats = summarize(router, per_combination)
        out_dir.mkdir(parents=True, exist_ok=True)
        stats["features"].to_csv(out_dir / f"shap_{kind}.csv", index=False)
        plot(stats["features"], stats["group_shares_pct"], router.family, kind, out_dir / f"shap_{kind}.png")
        entry.update(group_shares_pct=stats["group_shares_pct"], blocks=stats["blocks"],
                     numeric_total=stats["numeric_total"], all_columns_total=stats["all_columns_total"],
                     top_features=stats["features"].head(10)[["feature", "group", "mean_abs_shap"]].to_dict("records"))
        summary["models"][kind] = entry
        LOG.info("%s: %s", MODEL_TITLES[kind], ", ".join(f"{g} {s:.1f}%" for g, s in stats["group_shares_pct"].items()))
    write_json(summary, out_dir / "shap_summary.json")
    LOG.info("Wrote %s", out_dir)
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SHAP feature importance of a trained router.")
    parser.add_argument("--model_dir", required=True, help="router folder (router.json, splits.json, models)")
    parser.add_argument("--table", required=True, help="the auxiliary instance table the router was trained on")
    parser.add_argument("--split", default="test", choices=SPLIT_NAMES, help="split to explain (default: test)")
    parser.add_argument("--out", default=None, help="output folder")
    parser.add_argument("--media_cache", default=None, help="media embedding cache (default outputs/cache/embeddings)")
    parser.add_argument("--no_media", action="store_true", help="do not compute media embeddings")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    run(args.model_dir, args.table, split=args.split, out=args.out, media_cache=args.media_cache,
        no_media=args.no_media)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
