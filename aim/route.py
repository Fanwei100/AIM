"""Routing plan for online AIM execution.

The router reads the Phase-1 records of new instances (no outcome is needed), extracts the
routing features, selects one combination per instance and writes a plan
``{"<dataset>/<id>": "<combination>"}`` (combinations in ``T+G`` notation). The debate engine runs
the plan with ``python Debate.py --routing_plan plan.json`` (from ``MAD/``); every debate is
opened with the Phase-1 answer, so the Phase-1 call is not repeated.

Instances that belong to the router's training table are refused.

Usage::

    python -m aim.route --model_dir models/vqa/aim --phase1_dir outputs/phase1/<model>/structured \\
        --datasets GQA OKVQA VCR VQAv2 --out outputs/plans/vqa.json
    python -m aim.route --model_dir models/vqa/aim --table outputs/tables/vqa/eval.jsonl --out plan.json
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from aim import router as R
from aim.aggregate import read_phase1_records, read_table
from aim.config import EVAL_DATASETS, family_of
from aim.modalities import COMBINATIONS

LOG = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]


def build_plan(router: R.AIMRouter, records: Sequence[Mapping[str, Any]], text_encoder, media=None
               ) -> Dict[str, R.Decision]:
    """Routing decision per record, keyed by ``"<dataset>/<id>"``."""
    features = router.featurize(records, text_encoder, media)
    return router.route(features, text_encoder, media)


def load_records(family: str, phase1_dir: Optional[str], datasets: Optional[Sequence[str]],
                 table: Optional[str]) -> List[Dict[str, Any]]:
    """Phase-1 records from an instance table or from ``<phase1_dir>/<dataset>/<id>.json``."""
    if table:
        return read_table(table)
    records: List[Dict[str, Any]] = []
    for dataset in datasets or EVAL_DATASETS[family]:
        if family_of(dataset) != family:
            raise ValueError(f"Dataset {dataset!r} does not belong to family {family!r}")
        records += read_phase1_records(phase1_dir, dataset)
    return records


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write a routing plan for online AIM execution.")
    parser.add_argument("--model_dir", required=True, help="trained router folder")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--phase1_dir", help="Phase-1 records, e.g. outputs/phase1/<model>/structured")
    source.add_argument("--table", help="instance table (JSONL) instead of Phase-1 folders")
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="datasets under --phase1_dir (default: the benchmarks of the router's family)")
    parser.add_argument("--out", required=True, help="output plan (JSON)")
    parser.add_argument("--media_cache", default=None, help="media embedding cache (default outputs/cache/embeddings)")
    parser.add_argument("--no_media", action="store_true", help="do not compute media embeddings")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    router = R.AIMRouter.load(args.model_dir)
    records = load_records(router.family, args.phase1_dir, args.datasets, args.table)
    if not records:
        raise ValueError("No Phase-1 records to route")
    R.assert_disjoint_from_training([R.instance_key(r) for r in records], args.model_dir)
    text_encoder = R.make_text_encoder()
    media = None
    if router.needs_media and not args.no_media:
        cache_dir = args.media_cache or str(REPO_ROOT / "outputs" / "cache" / "embeddings")
        media = R.embed_records_media(records, router.family, cache_dir)
    elif router.needs_media:
        LOG.warning("--no_media: media-based features are NaN and the media blocks are zero with presence flags 0, "
                    "unlike training")
    decisions = build_plan(router, records, text_encoder, media)
    plan = {key: decisions[key].combination for key in sorted(decisions)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    counts = Counter(plan.values())
    fallback = sum(d.fallback for d in decisions.values())
    LOG.info("Routed %d instances (fallback %d): %s -> %s", len(plan), fallback,
             {c: counts[c] for c in COMBINATIONS if counts[c]}, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
