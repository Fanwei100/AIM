"""Distribution of the best combination per question type.

The best combination of an instance (:func:`aim.labels.best_combination`) is the correct
combination with the lowest token cost, or the lowest-cost combination if none is correct. Every
instance of an instance table is assigned its primary question type
(:func:`aim.textops.primary_question_category`; VQA: object, attribute, spatial, counting, action,
knowledge, causal; Audio-QA: counting, attribute, temporal, environment, source; Video-QA: action,
scene, temporal, spatial, causal). Instances without any outcome are left out; per type a seeded
random sample of at most ``--per_type`` instances is drawn (default 500 for VQA, 100 for Audio-QA
and Video-QA), and the share of each of the seven combinations among the sampled instances' best
combinations is reported (row percentages).

Usage::

    python -m aim.analysis.best_combination --table outputs/tables/vqa/aux.jsonl
    python -m aim.analysis.best_combination --table outputs/tables/audio/eval.jsonl --per_type 100 --seed 0

Outputs (``--out``, default ``outputs/analysis/best_combination/<family>/<table name>``):
``best_combination.csv`` (one row per question type: available and sampled instances, then the
percentage of each combination), ``best_combination.png`` (heatmap) and ``best_combination.json``.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from aim import textops
from aim.aggregate import read_table
from aim.analysis import INK, MUTED_INK, OUTPUT_ROOT, SEQUENTIAL_RAMP, pyplot, write_json
from aim.config import BEST_COMBINATION_PER_TYPE
from aim.labels import best_combination
from aim.modalities import COMBINATIONS
from aim.router import instance_key, portable_path

LOG = logging.getLogger(__name__)

#: Default number of sampled instances per question type.
DEFAULT_PER_TYPE: Dict[str, int] = dict(BEST_COMBINATION_PER_TYPE)
FAMILY_TITLES = {"vqa": "VQA", "audio": "Audio-QA", "video": "Video-QA"}


def table_family(rows: Sequence[Mapping[str, Any]]) -> str:
    """The single family of the rows of an instance table."""
    families = {row.get("family") for row in rows}
    if len(families) != 1 or None in families:
        raise ValueError(f"The table must hold instances of exactly one family, found {sorted(map(str, families))}")
    return str(families.pop())


def distribution(rows: Sequence[Mapping[str, Any]], family: str, per_type: Optional[int] = None,
                 seed: int = 0) -> pd.DataFrame:
    """Best-combination distribution per primary question type (row percentages).

    Rows are sorted by instance key, then the types are visited in the canonical order of
    :data:`aim.textops.QUESTION_CATEGORIES` and ``min(per_type, n)`` instances are drawn without
    replacement with one ``numpy.random.default_rng(seed)``.
    """
    per_type = DEFAULT_PER_TYPE[family] if per_type is None else int(per_type)
    if per_type < 1:
        raise ValueError("--per_type must be positive")
    types = list(textops.QUESTION_CATEGORIES[family])
    labelled: Dict[str, List[str]] = {t: [] for t in types}
    unlabelled = 0
    for row in sorted(rows, key=instance_key):
        label = best_combination(row.get("outcomes") or {})
        if label is None:
            unlabelled += 1
            continue
        labelled[textops.primary_question_category(row.get("question", ""), family)].append(label)
    if unlabelled:
        LOG.warning("%d instance(s) without any outcome have no best combination and are left out", unlabelled)
    rng = np.random.default_rng(seed)
    records = []
    for qtype in types:
        labels = labelled[qtype]
        k = min(per_type, len(labels))
        if k < per_type:
            LOG.warning("Question type %r: %d instance(s) available, fewer than %d", qtype, len(labels), per_type)
        sample = [labels[i] for i in rng.choice(len(labels), size=k, replace=False)] if k else []
        record: Dict[str, Any] = {"question_type": qtype, "n_available": len(labels), "n_sampled": k}
        for comb in COMBINATIONS:
            record[comb] = 100.0 * sample.count(comb) / k if k else np.nan
        records.append(record)
    return pd.DataFrame.from_records(records, columns=["question_type", "n_available", "n_sampled", *COMBINATIONS])


def plot(table: pd.DataFrame, family: str, path: Path) -> Path:
    """Heatmap of the row percentages (question types x combinations); empty types are omitted."""
    from matplotlib.colors import LinearSegmentedColormap
    plt = pyplot()
    shown = table[table["n_sampled"] > 0]
    values = shown[list(COMBINATIONS)].to_numpy(dtype=float)
    cmap = LinearSegmentedColormap.from_list("aim_sequential", ["#ffffff", *SEQUENTIAL_RAMP])
    fig, ax = plt.subplots(figsize=(7.2, 0.5 * max(len(shown), 1) + 1.6))
    image = ax.imshow(values, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")
    ax.set_xticks(range(len(COMBINATIONS)))
    ax.set_xticklabels(COMBINATIONS, color=INK)
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels([f"{t} (n={n})" for t, n in zip(shown["question_type"], shown["n_sampled"])], color=INK)
    ax.set_xlabel("best combination", color=INK)
    ax.set_title(f"{FAMILY_TITLES.get(family, family)}: best combination per question type (% of instances)",
                 color=INK, fontsize=10)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.1f}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if values[i, j] >= 50.0 else INK)
    bar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.02)
    bar.set_label("% of instances", color=MUTED_INK)
    bar.ax.tick_params(colors=MUTED_INK, labelsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def run(table_path, *, per_type: Optional[int] = None, seed: int = 0, out=None) -> pd.DataFrame:
    rows = read_table(table_path)
    if not rows:
        raise ValueError(f"{table_path} is empty")
    family = table_family(rows)
    result = distribution(rows, family, per_type, seed)
    out_dir = Path(out) if out else OUTPUT_ROOT / "best_combination" / family / Path(table_path).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "best_combination.csv", index=False, float_format="%.2f")
    plot(result, family, out_dir / "best_combination.png")
    write_json({"family": family, "table": portable_path(table_path), "seed": seed,
                "per_type": DEFAULT_PER_TYPE[family] if per_type is None else per_type,
                "combinations": list(COMBINATIONS), "rows": result.to_dict("records")},
               out_dir / "best_combination.json")
    LOG.info("Wrote %s", out_dir)
    return result


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Best-combination distribution per question type.")
    parser.add_argument("--table", required=True, help="instance table (python -m aim.aggregate)")
    parser.add_argument("--per_type", type=int, default=None,
                        help="instances sampled per question type (default 500 for VQA, 100 for Audio-QA / Video-QA)")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed")
    parser.add_argument("--out", default=None, help="output folder")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    run(args.table, per_type=args.per_type, seed=args.seed, out=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
