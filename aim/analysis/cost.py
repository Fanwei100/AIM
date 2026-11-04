"""Token split, latency and data-collection cost.

* Token split (``token_split.csv``): per family and dataset (and ``ALL``), the mean Phase-1 tokens
  per instance (structured baseline response) and the mean MAD tokens of the debate, for every
  fixed combination, for the Oracle (best combination of each instance) and, with ``--plan``, for
  AIM (the routed combination). Feature extraction and routing are local computations that use no
  LLM tokens, so the token cost of a method is Phase-1 tokens + MAD tokens; each cell averages
  over the instances that have the outcome (rows of several ``--tables`` are pooled).
* Latency (``latency.csv``): count, mean, median and 90th percentile of the ``latency_s`` fields of
  the Phase-1 records in ``--tables`` and, with ``--debate_dir``, of their debate records per
  combination.
* Data collection (``collection.csv``): for every instance of ``--aux_table``, the Phase-1 call
  plus MAD under each of the seven combinations (2^M - 1 for M = 3 interaction modalities):
  instances, Phase-1 / MAD / total tokens, the cost in USD when prices are given, and the totals
  amortised per evaluation query (the distinct instances of ``--tables`` of the same family, or
  ``--n_queries``).

Prices are never built in: ``--price_input`` and ``--price_output`` are USD per million input
(prompt) and output (completion + thinking) tokens. Instance tables keep only the total tokens of
each debate, so pricing the debates reads their records from ``--debate_dir`` (the folder given
to ``python -m aim.aggregate``); without it the debate cost is left empty (logged).

Usage::

    python -m aim.analysis.cost --tables outputs/tables/vqa/eval.jsonl --aux_table outputs/tables/vqa/aux.jsonl \\
        --debate_dir outputs/debate/gemini-2.5-flash --price_input 0.30 --price_output 2.50 \\
        --plan outputs/plans/vqa.json

Outputs (``--out``, default ``outputs/analysis/cost``): ``token_split.csv``, ``latency.csv``,
``collection.csv`` and ``cost.json``.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from aim.aggregate import combination_folder, read_json, read_table
from aim.analysis import OUTPUT_ROOT, write_json
from aim.evaluate import phase1_tokens
from aim.labels import best_combination, outcome_tokens
from aim.modalities import COMBINATIONS
from aim.router import instance_key, portable_path

LOG = logging.getLogger(__name__)

ALL = "ALL"
ORACLE = "Oracle"
AIM = "AIM"
TOKENS_PER_PRICE_UNIT = 1_000_000


def _float(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def io_tokens(tokens: Optional[Mapping[str, Any]]) -> Optional[Tuple[float, float]]:
    """(input, output) tokens of a token record: prompt, and completion + thinking."""
    if not isinstance(tokens, Mapping) or _float(tokens.get("prompt_tokens")) is None:
        return None
    output = (_float(tokens.get("completion_tokens")) or 0.0) + (_float(tokens.get("thoughts_tokens")) or 0.0)
    return _float(tokens["prompt_tokens"]), output


def usd(tokens: Tuple[float, float], prices: Tuple[float, float]) -> float:
    return (tokens[0] * prices[0] + tokens[1] * prices[1]) / TOKENS_PER_PRICE_UNIT


def debate_record(debate_dir, row: Mapping[str, Any], combination: str) -> Optional[Dict[str, Any]]:
    """Debate record of one instance and combination, or None when it does not exist."""
    path = Path(debate_dir) / combination_folder(combination) / str(row["dataset"]) / f"{row['id']}.json"
    return read_json(path) if path.is_file() else None


def _family(row: Mapping[str, Any]) -> str:
    family = row.get("family")
    if not family:
        raise ValueError(f"Instance {instance_key(row)} has no 'family' field")
    return str(family)


# ---------------------------------------------------------------------------
# Token split
# ---------------------------------------------------------------------------

def _method_tokens(row: Mapping[str, Any], method: str, plan: Optional[Mapping[str, str]]) -> Optional[float]:
    outcomes = row.get("outcomes") or {}
    if method == ORACLE:
        comb = best_combination(outcomes)
    elif method == AIM:
        comb = plan.get(instance_key(row)) if plan else None
    else:
        comb = method
    return outcome_tokens(outcomes.get(comb)) if comb else None


def token_split(rows: Sequence[Mapping[str, Any]], plan: Optional[Mapping[str, str]] = None) -> pd.DataFrame:
    """Mean Phase-1 and MAD tokens per instance, per family, dataset (and ALL) and method."""
    methods = list(COMBINATIONS) + [ORACLE] + ([AIM] if plan is not None else [])
    groups: Dict[Tuple[str, str], List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(_family(row), str(row.get("dataset")))].append(row)
        groups[(_family(row), ALL)].append(row)
    records = []
    for (family, dataset), members in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1] == ALL, item[0][1])):
        for method in methods:
            pairs = [(phase1_tokens(r), t) for r in members if (t := _method_tokens(r, method, plan)) is not None]
            p1 = float(np.mean([p for p, _ in pairs])) if pairs else np.nan
            mad = float(np.mean([t for _, t in pairs])) if pairs else np.nan
            total = p1 + mad
            records.append({"family": family, "dataset": dataset, "method": method, "n": len(pairs),
                            "n_missing": len(members) - len(pairs), "phase1_tokens": p1, "mad_tokens": mad,
                            "total_tokens": total, "phase1_share_pct": 100.0 * p1 / total if total > 0 else np.nan})
    return pd.DataFrame.from_records(records)


# ---------------------------------------------------------------------------
# Latency
# ---------------------------------------------------------------------------

def _stats(values: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {"n": int(arr.size), "mean_s": float(arr.mean()), "median_s": float(np.median(arr)),
            "p90_s": float(np.percentile(arr, 90))}


def latency_summary(rows: Sequence[Mapping[str, Any]], debate_dir=None) -> pd.DataFrame:
    """Latency statistics per family and source (Phase 1, debates per combination)."""
    values: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for row in rows:
        family = _family(row)
        value = _float(row.get("latency_s"))
        if value is not None:
            values[(family, "phase1")].append(value)
        if debate_dir is not None:
            for comb in COMBINATIONS:
                record = debate_record(debate_dir, row, comb)
                value = _float(record.get("latency_s")) if record else None
                if value is not None:
                    values[(family, f"debate {comb}")].append(value)
    if not values:
        LOG.info("No latency_s field found; the latency summary is empty")
    records = [{"family": family, "source": source, **_stats(v)} for (family, source), v in values.items()]
    return pd.DataFrame.from_records(records, columns=["family", "source", "n", "mean_s", "median_s", "p90_s"])


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------

def collection_cost(aux_rows: Sequence[Mapping[str, Any]], n_queries: Mapping[str, int],
                    prices: Optional[Tuple[float, float]] = None, debate_dir=None) -> pd.DataFrame:
    """Phase 1 + all seven combinations on every auxiliary instance, per family, with amortisation."""
    by_family: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in aux_rows:
        by_family[_family(row)].append(row)
    records = []
    for family, rows in sorted(by_family.items()):
        phase1 = sum(phase1_tokens(r) for r in rows)
        mad = [outcome_tokens((r.get("outcomes") or {}).get(c)) for r in rows for c in COMBINATIONS]
        record: Dict[str, Any] = {
            "family": family, "n_instances": len(rows), "n_debates": len(rows) * len(COMBINATIONS),
            "n_missing_outcomes": sum(t is None for t in mad), "phase1_tokens": phase1,
            "mad_tokens": float(sum(t for t in mad if t is not None)),
        }
        record["total_tokens"] = record["phase1_tokens"] + record["mad_tokens"]
        record["phase1_usd"] = record["mad_usd"] = record["total_usd"] = np.nan
        record["n_missing_debate_records"] = np.nan
        if prices is not None:
            splits = [io_tokens(r.get("tokens")) for r in rows]
            if any(s is None for s in splits):
                LOG.warning("%s: %d Phase-1 record(s) lack prompt/completion token counts; the Phase-1 cost is left "
                            "empty", family, sum(s is None for s in splits))
            else:
                record["phase1_usd"] = sum(usd(s, prices) for s in splits)
            if debate_dir is None:
                LOG.warning("%s: instance tables keep only total debate tokens; pass --debate_dir to price the debates",
                            family)
            else:
                found = [io_tokens(d.get("tokens")) for r in rows for c in COMBINATIONS
                         if (d := debate_record(debate_dir, r, c)) is not None]
                record["n_missing_debate_records"] = record["n_debates"] - sum(s is not None for s in found)
                if record["n_missing_debate_records"]:
                    LOG.warning("%s: %d debate record(s) are missing or lack token counts; they are not priced", family,
                                record["n_missing_debate_records"])
                record["mad_usd"] = sum(usd(s, prices) for s in found if s is not None)
            record["total_usd"] = record["phase1_usd"] + record["mad_usd"]
        queries = int(n_queries.get(family) or 0)
        record["n_queries"] = queries
        record["tokens_per_query"] = record["total_tokens"] / queries if queries else np.nan
        record["usd_per_query"] = record["total_usd"] / queries if queries else np.nan
        records.append(record)
    return pd.DataFrame.from_records(records)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def read_plan(path) -> Dict[str, str]:
    """Routing plan ``{"<dataset>/<id>": "<combination>"}`` written by ``python -m aim.route``."""
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(plan, dict):
        raise ValueError(f"{path} is not a routing plan (expected a JSON object)")
    unknown = sorted({str(c) for c in plan.values()} - set(COMBINATIONS))
    if unknown:
        raise ValueError(f"{path} contains unknown combination(s) {unknown}")
    return {str(k): str(v) for k, v in plan.items()}


def run(tables: Sequence[str], *, aux_tables: Sequence[str] = (), plan_path=None, debate_dir=None,
        prices: Optional[Tuple[float, float]] = None, n_queries: Optional[int] = None, out=None) -> Dict[str, Any]:
    rows = [row for path in tables for row in read_table(path)]
    plan = read_plan(plan_path) if plan_path else None
    queries: Dict[str, set] = defaultdict(set)
    for row in rows:
        queries[_family(row)].add(instance_key(row))
    aux_rows = [row for path in aux_tables for row in read_table(path)]
    query_counts = {f: (n_queries if n_queries is not None else len(queries.get(f, ())))
                    for f in {_family(r) for r in aux_rows}}
    split = token_split(rows, plan)
    latency = latency_summary(rows, debate_dir)
    collection = collection_cost(aux_rows, query_counts, prices, debate_dir) if aux_rows else pd.DataFrame()
    out_dir = Path(out) if out else OUTPUT_ROOT / "cost"
    out_dir.mkdir(parents=True, exist_ok=True)
    split.to_csv(out_dir / "token_split.csv", index=False)
    latency.to_csv(out_dir / "latency.csv", index=False)
    collection.to_csv(out_dir / "collection.csv", index=False)
    report = {"tables": [portable_path(t) for t in tables], "aux_tables": [portable_path(t) for t in aux_tables],
              "plan": portable_path(plan_path) if plan_path else None,
              "prices_usd_per_million": {"input": prices[0], "output": prices[1]} if prices else None,
              "token_split": split.to_dict("records"), "latency": latency.to_dict("records"),
              "collection": collection.to_dict("records")}
    write_json(report, out_dir / "cost.json")
    LOG.info("Wrote %s", out_dir)
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Token split, latency and data-collection cost.")
    parser.add_argument("--tables", nargs="+", required=True, help="evaluation instance table(s)")
    parser.add_argument("--aux_table", nargs="+", default=[], help="auxiliary instance table(s) (data collection)")
    parser.add_argument("--plan", default=None, help="routing plan of python -m aim.route (adds the AIM token split)")
    parser.add_argument("--debate_dir", default=None,
                        help="debate records (outputs/debate/<model>): debate latency and input/output token counts")
    parser.add_argument("--price_input", type=float, default=None, help="USD per million input tokens")
    parser.add_argument("--price_output", type=float, default=None, help="USD per million output tokens")
    parser.add_argument("--n_queries", type=int, default=None,
                        help="evaluation queries for the amortisation (default: distinct instances of --tables)")
    parser.add_argument("--out", default=None, help="output folder (default outputs/analysis/cost)")
    args = parser.parse_args(argv)
    if (args.price_input is None) != (args.price_output is None):
        parser.error("--price_input and --price_output must be given together")
    if args.price_input is not None and (args.price_input < 0 or args.price_output < 0):
        parser.error("prices must be non-negative")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    prices = (args.price_input, args.price_output) if args.price_input is not None else None
    run(args.tables, aux_tables=args.aux_table, plan_path=args.plan, debate_dir=args.debate_dir, prices=prices,
        n_queries=args.n_queries, out=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
