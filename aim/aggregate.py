"""Instance tables: Phase-1 records and debate records merged into one JSON line per instance.

Input layout (one JSON file per instance):

* ``<phase1_dir>/<dataset>/<id>.json`` — Phase-1 records of one prompt (structured or plain
  chain-of-thought), e.g. ``outputs/phase1/<model>/structured``;
* ``<debate_dir>/<comb-id>/<dataset>/<id>.json`` — debate records of the seven fixed
  combinations, ``<comb-id>`` in {T, G, X, T_G, T_X, G_X, T_G_X}, e.g. ``outputs/debate/<model>``.
  Other folders (such as ``AIM`` for routing-plan runs) are ignored and listed in the report.

Output row (JSON Lines)::

    {**Phase-1 record without "raw_response",
     "phase1_score": float,                  # score of the Phase-1 answer (aim.metrics.score_answer)
     "outcomes": {comb: {"score": float, "correct": bool, "tokens": int}}}

``outcomes[c]["score"]`` is recomputed from the judge's final answer with
:func:`aim.metrics.score_answer`, ``correct`` is ``score >= aim.metrics.CORRECT_THRESHOLD`` and
``tokens`` is the total token count of the whole debate. The token cost of any method on an
instance is the Phase-1 ``tokens.total_tokens`` plus the MAD tokens of the combination it uses.

Nothing is dropped silently: every Phase-1 record becomes a row (also without any outcome), and
the report (``<out>.report.json``) counts missing debates, invalid debate records (no final
answer, no token count, mismatching instance or combination), debate records without a Phase-1
record, Phase-1 parse failures and stored scores that differ from the recomputed ones.

Usage::

    python -m aim.aggregate --family vqa --phase1_dir outputs/phase1/<model>/structured \\
        --debate_dir outputs/debate/<model> --split aux --out outputs/tables/vqa/aux.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from aim.config import AUX_DATASETS, EVAL_DATASETS, FAMILIES, family_of
from aim.metrics import is_correct, score_answer
from aim.modalities import COMBINATIONS, canonical

LOG = logging.getLogger(__name__)

SPLITS = {"aux": AUX_DATASETS, "eval": EVAL_DATASETS}


def combination_folder(combination: str) -> str:
    """Folder name of a combination: ``"T+G+X"`` -> ``"T_G_X"``."""
    return combination.replace("+", "_")


# ---------------------------------------------------------------------------
# Reading and writing
# ---------------------------------------------------------------------------

def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not contain a JSON object")
    return data


def read_phase1_records(phase1_dir, dataset: str) -> List[Dict[str, Any]]:
    """All Phase-1 records of ``dataset`` under ``phase1_dir``, sorted by id."""
    folder = Path(phase1_dir) / dataset
    if not folder.is_dir():
        raise FileNotFoundError(f"No Phase-1 records for {dataset} under {phase1_dir} (expected {folder}); run "
                                "MAD/SingleRun.py first")
    records = []
    for path in sorted(folder.glob("*.json")):
        record = read_json(path)
        record.setdefault("id", path.stem)
        if record.get("dataset", dataset) != dataset:
            raise ValueError(f"{path} holds an instance of {record.get('dataset')!r}, not {dataset!r}")
        record["dataset"] = dataset
        records.append(record)
    records.sort(key=lambda r: str(r["id"]))
    return records


def read_table(path) -> List[Dict[str, Any]]:
    """Rows of an instance table (JSON Lines)."""
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from None
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(row)
    return rows


def write_table(rows: Iterable[Mapping[str, Any]], path) -> Path:
    """Write rows as JSON Lines (parent folders are created)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def phase1_answer(record: Mapping[str, Any]) -> str:
    """Answer of a Phase-1 record (structured output or plain chain-of-thought output)."""
    key = "cot" if record.get("prompt") == "cot" else "phase1"
    payload = record.get(key)
    if not isinstance(payload, Mapping):
        return ""
    answer = payload.get("answer")
    return "" if answer is None else str(answer)


def _total_tokens(record: Mapping[str, Any]) -> Optional[int]:
    tokens = record.get("tokens")
    if not isinstance(tokens, Mapping) or tokens.get("total_tokens") is None:
        return None
    try:
        value = float(tokens["total_tokens"])
    except (TypeError, ValueError):
        return None
    return int(value) if math.isfinite(value) and value >= 0 else None


def debate_outcome(debate: Mapping[str, Any], instance: Mapping[str, Any],
                   combination: str) -> Tuple[Optional[Dict[str, Any]], Optional[str], bool]:
    """Outcome of one debate record.

    Returns:
        (outcome or ``None``, reason why the record is invalid or ``None``, whether a stored score
        differs from the recomputed one).
    """
    if debate.get("combination") is not None:
        try:
            if canonical(str(debate["combination"])) != combination:
                return None, f"combination {debate['combination']!r} in a {combination} folder", False
        except KeyError:
            return None, f"unknown combination {debate['combination']!r}", False
    for field in ("dataset", "id"):
        if debate.get(field) is not None and str(debate[field]) != str(instance[field]):
            return None, f"{field} {debate[field]!r} does not match {instance[field]!r}", False
    if "final_answer" not in debate:
        return None, "no final_answer", False
    tokens = _total_tokens(debate)
    if tokens is None:
        return None, "no tokens.total_tokens", False
    score = float(score_answer(debate.get("final_answer"), instance))
    stored = debate.get("score")
    mismatch = False
    if stored is not None:
        try:
            mismatch = abs(float(stored) - score) > 1e-9
        except (TypeError, ValueError):
            mismatch = True
    return {"score": score, "correct": is_correct(score), "tokens": tokens}, None, mismatch


# ---------------------------------------------------------------------------
# Table construction
# ---------------------------------------------------------------------------

def _empty_report() -> Dict[str, Any]:
    return {"phase1_records": 0, "parse_failures": 0, "rows_with_all_outcomes": 0, "rows_without_outcomes": 0,
            "missing_outcomes": {c: 0 for c in COMBINATIONS}, "invalid_debates": {c: 0 for c in COMBINATIONS},
            "orphan_debates": {c: 0 for c in COMBINATIONS}, "score_mismatches": 0}


def build_table(family: str, phase1_dir, debate_dir, datasets: Sequence[str]
                ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Merge Phase-1 and debate records of ``datasets`` into instance-table rows.

    Returns:
        (rows, report) — rows ordered by dataset (as given) and id; the report counts every
        missing or invalid piece per dataset.
    """
    if family not in FAMILIES:
        raise KeyError(f"Unknown family {family!r}; expected one of {FAMILIES}")
    for dataset in datasets:
        if family_of(dataset) != family:
            raise ValueError(f"Dataset {dataset!r} belongs to family {family_of(dataset)!r}, not {family!r}")
    debate_root = Path(debate_dir)
    folders = {combination_folder(c) for c in COMBINATIONS}
    ignored = sorted(p.name for p in debate_root.iterdir() if p.is_dir() and p.name not in folders) \
        if debate_root.is_dir() else []
    if not debate_root.is_dir():
        LOG.warning("Debate folder %s does not exist; every outcome will be missing", debate_root)
    rows: List[Dict[str, Any]] = []
    report: Dict[str, Any] = {"family": family, "datasets": {}, "ignored_debate_folders": ignored}
    for dataset in datasets:
        stats = _empty_report()
        records = read_phase1_records(phase1_dir, dataset)
        ids = set()
        for record in records:
            if record.get("family") not in (None, family):
                raise ValueError(f"Phase-1 record {dataset}/{record['id']} belongs to family {record.get('family')!r}")
            if str(record["id"]) in ids:
                raise ValueError(f"Duplicate Phase-1 record {dataset}/{record['id']}")
            ids.add(str(record["id"]))
            stats["phase1_records"] += 1
            if record.get("parse_ok") is False:
                stats["parse_failures"] += 1
            row = {k: v for k, v in record.items() if k != "raw_response"}
            row["phase1_score"] = float(score_answer(phase1_answer(record), record))
            outcomes: Dict[str, Dict[str, Any]] = {}
            for comb in COMBINATIONS:
                path = debate_root / combination_folder(comb) / dataset / f"{record['id']}.json"
                if not path.is_file():
                    stats["missing_outcomes"][comb] += 1
                    continue
                outcome, problem, mismatch = debate_outcome(read_json(path), record, comb)
                if outcome is None:
                    stats["invalid_debates"][comb] += 1
                    stats["missing_outcomes"][comb] += 1
                    LOG.warning("Invalid debate record %s: %s", path, problem)
                    continue
                stats["score_mismatches"] += int(mismatch)
                outcomes[comb] = outcome
            row["outcomes"] = outcomes
            stats["rows_with_all_outcomes"] += int(len(outcomes) == len(COMBINATIONS))
            stats["rows_without_outcomes"] += int(not outcomes)
            rows.append(row)
        for comb in COMBINATIONS:
            folder = debate_root / combination_folder(comb) / dataset
            if folder.is_dir():
                stats["orphan_debates"][comb] = sum(1 for p in folder.glob("*.json") if p.stem not in ids)
        report["datasets"][dataset] = stats
        _log_stats(dataset, stats)
    return rows, report


def _log_stats(dataset: str, stats: Mapping[str, Any]) -> None:
    LOG.info("%s: %d Phase-1 records, %d with all seven outcomes, %d without any outcome, %d parse failures",
             dataset, stats["phase1_records"], stats["rows_with_all_outcomes"], stats["rows_without_outcomes"],
             stats["parse_failures"])
    for key in ("missing_outcomes", "invalid_debates", "orphan_debates"):
        counts = {c: n for c, n in stats[key].items() if n}
        if counts:
            LOG.warning("%s: %s %s", dataset, key.replace("_", " "), counts)
    if stats["score_mismatches"]:
        LOG.warning("%s: %d stored debate scores differ from the recomputed scores (recomputed scores are used)",
                    dataset, stats["score_mismatches"])


def report_path(out) -> Path:
    """``outputs/tables/vqa/aux.jsonl`` -> ``outputs/tables/vqa/aux.report.json``."""
    out = Path(out)
    return out.with_name(out.stem + ".report.json")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge Phase-1 and debate records into an instance table (JSONL).")
    parser.add_argument("--family", required=True, choices=FAMILIES)
    parser.add_argument("--phase1_dir", required=True, help="e.g. outputs/phase1/<model>/structured")
    parser.add_argument("--debate_dir", required=True, help="e.g. outputs/debate/<model>")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--datasets", nargs="+", help="dataset keys, e.g. Visual7W CLEVR")
    which.add_argument("--split", choices=sorted(SPLITS),
                       help="aux = auxiliary training datasets, eval = benchmarks")
    parser.add_argument("--out", required=True, help="output JSONL, e.g. outputs/tables/vqa/aux.jsonl")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    datasets = list(args.datasets) if args.datasets else list(SPLITS[args.split][args.family])
    if not datasets:
        raise ValueError(f"No datasets for split {args.split!r} of family {args.family!r}")
    rows, report = build_table(args.family, args.phase1_dir, args.debate_dir, datasets)
    out = write_table(rows, args.out)
    report_file = report_path(out)
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOG.info("Wrote %d rows to %s (report: %s)", len(rows), out, report_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
