# Adapted from MAD (Liang et al., EMNLP 2024), https://github.com/Skytliang/Multi-Agents-Debate, licensed under GPL-3.0. Modified for AIM.
"""Run the multi-agent debate on a dataset, with one fixed interaction combination or a routing plan.

Run from inside ``MAD/`` after the structured baseline (``SingleRun.py --prompt structured``)::

    python Debate.py --dataset NextQA --split eval --combination T+X
    python Debate.py --dataset GQA --split eval --routing_plan plan.json     # AIM: one combination per instance

``--combination`` takes T, G, X, T+G, T+X, G+X or T+G+X (legacy names such as ``TextImage`` are accepted).
``--routing_plan`` takes the JSON object ``{instance id: combination}`` written by ``python -m aim.route``;
its records are written under the combination id ``AIM``.

Every debate is seeded with the instance's structured baseline answer, read from
``<phase1_dir>/<dataset>/<id>.json`` (default ``<output_dir>/phase1/<model>/structured``). All of these
records must exist before the run starts.

Output: one JSON record per instance at ``<output_dir>/debate/<model>/<combination id>/<dataset>/<id>.json``
(combination id = combination with "+" replaced by "_", e.g. ``T_X``, or ``AIM``); clips cut for the
debaters are stored under ``<output_dir>/clips/<dataset>/``. Runs are resumable: existing records are
kept unless ``--overwrite`` is given, and records of failed debates (with an ``"error"`` field) are
retried. A failed instance never stops the run. Exit status: 0 = all debates done, 1 = some debates
failed (rerun to retry them), 2 = configuration error (nothing was run).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from aim.config import DEFAULT_MODEL, DEFAULT_SEED, MODEL_PROVIDERS, X_MODALITY, family_of  # noqa: E402
from aim.modalities import canonical, uses  # noqa: E402
from Creds.LLMCreds import MissingCredentialsError  # noqa: E402
from DataLoaders.registry import load_instances, role  # noqa: E402
from DebateManager import DEFAULT_OUTPUT_ROOT, Debate, PlayerFactory, error_record, scrub_paths  # noqa: E402
from utils import media  # noqa: E402
from utils.llm import UnsupportedModalityError, ensure_modalities_supported, get_backend  # noqa: E402

logger = logging.getLogger("Debate")

AIM_COMBINATION_ID = "AIM"

#: Errors that would make every debate fail; they stop the run instead of producing error records.
FATAL_ERRORS = (MissingCredentialsError, media.FFmpegNotFoundError, UnsupportedModalityError)


class ConfigurationError(RuntimeError):
    """The run cannot start (missing Phase-1 records, a bad routing plan, ...)."""


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def combination_id(combination: str) -> str:
    """Folder name of a fixed combination, e.g. "T+X" -> "T_X"."""
    return canonical(combination).replace("+", "_")


def read_ids(path: str) -> List[str]:
    """Instance ids from a file: a JSON list, or one id per line (blank lines and # comments ignored)."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, list):
        ids = [str(item).strip() for item in data if str(item).strip()]
    else:
        ids = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not ids:
        raise ConfigurationError(f"--ids file {path} contains no instance ids")
    return ids


def load_routing_plan(path: str, dataset: Optional[str] = None) -> Dict[str, str]:
    """Read a routing plan ``{id: combination}`` (combinations in any accepted spelling).

    Keys may be bare instance ids or ``"<dataset>/<id>"`` (as written by ``python -m aim.route``,
    since ids are only unique within a dataset). With ``dataset`` given, only that dataset's
    entries are kept and returned under their bare ids."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict) and isinstance(data.get("plan"), dict):
        data = data["plan"]
    if not isinstance(data, dict) or not data:
        raise ConfigurationError(f"Routing plan {path} must be a non-empty JSON object {{instance id: combination}}")
    plan = {}
    for instance_id, combination in data.items():
        if isinstance(combination, dict):
            combination = combination.get("combination")
        instance_id = str(instance_id)
        if "/" in instance_id:
            key_dataset, _, instance_id = instance_id.partition("/")
            if dataset is not None and key_dataset != dataset:
                continue
        try:
            plan[str(instance_id)] = canonical(str(combination))
        except KeyError as exc:
            raise ConfigurationError(f"Routing plan {path}: invalid combination {combination!r} for "
                                     f"instance {instance_id!r}") from exc
    return plan


def phase1_path(phase1_dir: Path, instance: Mapping[str, Any]) -> Path:
    return phase1_dir / instance["dataset"] / f"{instance['id']}.json"


def read_opening_answer(path: Path) -> str:
    """The structured baseline answer of a Phase-1 record ("" if the baseline produced none)."""
    with open(path, encoding="utf-8") as handle:
        record = json.load(handle)
    structured = record.get("phase1")
    if record.get("error") or not isinstance(structured, dict):
        raise ValueError(f"Phase-1 record {path.name} has no structured output (an error record or a "
                         "chain-of-thought record); rerun SingleRun.py --prompt structured for this instance")
    answer = str(structured.get("answer") or "").strip()
    if not answer:
        logger.warning("%s: the structured baseline gave no answer; the affirmative proposes its own", path.name)
    return answer


def write_json(path: Path, record: Mapping[str, Any]) -> None:
    """Write a record atomically (parallel workers and interrupted runs never leave partial files)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def finished_record(path: Path, combination: str) -> Optional[dict]:
    """The existing successful record of ``path`` for ``combination``, or None (missing, failed or stale)."""
    try:
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, ValueError):
        return None
    if record.get("error") or record.get("combination") != combination:
        return None
    return record


# ---------------------------------------------------------------------------
# One instance
# ---------------------------------------------------------------------------
def run_instance(instance: Mapping[str, Any], combination: str, phase1_file: Path, *, model: str,
                 api_key_index: int, output_root: Path, player_factory: Optional[PlayerFactory]) -> dict:
    """Debate one instance; any per-instance failure becomes an error record (fatal errors propagate)."""
    started = time.perf_counter()
    debate = None
    try:
        opening_answer = read_opening_answer(phase1_file)
        debate = Debate(instance, combination, opening_answer, model=model, api_key_index=api_key_index,
                        output_root=output_root, player_factory=player_factory)
        return debate.run()
    except FATAL_ERRORS:
        raise
    except Exception as exc:  # noqa: BLE001 - one failed instance must not stop the run
        logger.error("%s/%s (%s) failed: %s: %s", instance["dataset"], instance["id"], combination,
                     type(exc).__name__, scrub_paths(str(exc), output_root))
        logger.debug("Traceback", exc_info=True)
        return error_record(instance, model, combination, exc, debate=debate,
                            latency_s=time.perf_counter() - started, output_root=output_root)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", required=True, help="dataset key, e.g. GQA, Clotho, NextQA")
    parser.add_argument("--split", choices=("eval", "aux"), default=None,
                        help="eval for benchmarks, aux for the router-training datasets (default: the dataset's role)")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--combination", help="fixed interaction combination: T, G, X, T+G, T+X, G+X or T+G+X")
    target.add_argument("--routing_plan", help="JSON {instance id: combination} from python -m aim.route (AIM)")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODEL_PROVIDERS),
                        help=f"LLM backbone (default: {DEFAULT_MODEL})")
    parser.add_argument("--phase1_dir", default=None,
                        help="folder of the structured baseline records (default: <output_dir>/phase1/<model>/structured)")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_ROOT),
                        help="root folder of all outputs (default: outputs/ in the repository)")
    parser.add_argument("--limit", type=int, default=None, help="debate only the first N selected instances")
    parser.add_argument("--ids", default=None, metavar="FILE",
                        help="file with the instance ids to debate (JSON list or one id per line)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="instance-selection seed; use the same value as for SingleRun.py (default: 0)")
    parser.add_argument("--workers", type=int, default=1, help="debates run in parallel (threads; default: 1)")
    parser.add_argument("--overwrite", action="store_true", help="recompute existing records")
    parser.add_argument("--api_key_index", type=int, default=0,
                        help="which key of the comma-separated GOOGLE_API_KEYS to use (default: 0)")
    parser.add_argument("--log_level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"),
                        help="logging level (default: INFO)")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be >= 0")
    return args


def _select(args: argparse.Namespace, split: str) -> Tuple[List[dict], Dict[str, str]]:
    """Instances to debate and the combination of each (fixed, or from the routing plan)."""
    ids = read_ids(args.ids) if args.ids else None
    if args.routing_plan:
        plan = load_routing_plan(args.routing_plan, args.dataset)
        if not plan:
            raise ConfigurationError(f"Routing plan {args.routing_plan} has no entry for dataset {args.dataset}")
        ids = ids or list(plan)
        unplanned = [i for i in ids if i not in plan]
        if unplanned:
            raise ConfigurationError(f"{len(unplanned)} selected instances are not in the routing plan, "
                                     f"e.g. {unplanned[:5]}")
        instances = load_instances(args.dataset, split, limit=args.limit, seed=args.seed, ids=ids)
        return instances, {inst["id"]: plan[inst["id"]] for inst in instances}
    combination = canonical(args.combination)
    instances = load_instances(args.dataset, split, limit=args.limit, seed=args.seed, ids=ids)
    return instances, {inst["id"]: combination for inst in instances}


def _check_phase1(instances: Sequence[Mapping[str, Any]], phase1_dir: Path, args: argparse.Namespace,
                  split: str) -> None:
    missing = [inst["id"] for inst in instances if not phase1_path(phase1_dir, inst).is_file()]
    if missing:
        raise ConfigurationError(
            f"{len(missing)} of {len(instances)} instances have no structured baseline record in "
            f"{scrub_paths(str(phase1_dir / args.dataset), Path(args.output_dir))} (e.g. {missing[:5]}). "
            f"Run Phase 1 first: python SingleRun.py --dataset {args.dataset} --split {split} "
            f"--prompt structured --model {args.model}")


def main(argv: Optional[Sequence[str]] = None, *, player_factory: Optional[PlayerFactory] = None) -> int:
    """Command-line entry point; ``player_factory`` replaces the LLM players (tests)."""
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    output_root = Path(args.output_dir).expanduser().resolve()
    try:
        family = family_of(args.dataset)
        split = args.split or role(args.dataset)
        comb_id = AIM_COMBINATION_ID if args.routing_plan else combination_id(args.combination)
        # Every debater receives the full media, so the model must accept the family's modality.
        ensure_modalities_supported(args.model, [X_MODALITY[family]])
        instances, combinations = _select(args, split)
        if family == "video" and any(uses(c, "X") for c in combinations.values()):
            media.ffmpeg_executable()
        phase1_dir = (Path(args.phase1_dir).expanduser() if args.phase1_dir
                      else output_root / "phase1" / args.model / "structured")
        _check_phase1(instances, phase1_dir, args, split)
        if player_factory is None:
            get_backend(args.model, api_key_index=args.api_key_index)   # fail fast on missing credentials
    except (ConfigurationError, KeyError, ValueError, OSError, *FATAL_ERRORS) as exc:
        logger.error("%s", scrub_paths(str(exc), output_root))
        return 2

    out_dir = output_root / "debate" / args.model / comb_id / args.dataset
    todo, scores, tokens = [], [], []
    for inst in instances:
        done = None if args.overwrite else finished_record(out_dir / f"{inst['id']}.json", combinations[inst["id"]])
        if done is None:
            todo.append(inst)
        else:
            scores.append(done["score"])
            tokens.append(done["tokens"]["total_tokens"])
    logger.info("%s (%s, %s): %d instances, %d already done, %d to debate -> %s", args.dataset, split, comb_id,
                len(instances), len(instances) - len(todo), len(todo),
                scrub_paths(str(out_dir), output_root))

    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_instance, inst, combinations[inst["id"]], phase1_path(phase1_dir, inst),
                               model=args.model, api_key_index=args.api_key_index, output_root=output_root,
                               player_factory=player_factory): inst for inst in todo}
        try:
            for future in concurrent.futures.as_completed(futures):
                record = future.result()
                write_json(out_dir / f"{futures[future]['id']}.json", record)
                if record.get("error"):
                    failed += 1
                else:
                    scores.append(record["score"])
                    tokens.append(record["tokens"]["total_tokens"])
        except FATAL_ERRORS as exc:
            for pending in futures:
                pending.cancel()
            logger.error("Stopping the run: %s", scrub_paths(str(exc), output_root))
            return 2

    if scores:
        logger.info("%s %s: accuracy %.2f%% over %d debates, %.0f MAD tokens per debate", args.dataset, comb_id,
                    100.0 * sum(scores) / len(scores), len(scores), sum(tokens) / len(tokens))
    if failed:
        logger.warning("%d debates failed; their error records are retried when the command is rerun", failed)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
