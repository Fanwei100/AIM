"""Dataset registry: the single entry point to every dataset.

    from DataLoaders.registry import load_instances          # scripts run from inside MAD/ (with the
                                                             # repository root on sys.path for ``aim``)
    from MAD.DataLoaders.registry import load_instances      # code run from the repository root

    load_instances(dataset, split="eval" | "aux", limit=None, seed=0, ids=None) -> list[Instance]

Roles (``aim.config``):

* auxiliary datasets — used ONLY to train the routers: Visual7W and CLEVR (VQA, 250 + 250),
  AudioMCQ (Audio-QA, 250), Video-MME (Video-QA, 250) = ``AUX_INSTANCES``;
* evaluation benchmarks — GQA, OKVQA, VCR, VQA-v2 (VQA); Clotho, DCASE (Audio-QA);
  IntentQA, NextQA (Video-QA). None of them is used for router training or threshold tuning.

Leakage guard: ``split="aux"`` is accepted only for auxiliary datasets and ``split="eval"`` only
for benchmarks; anything else raises ``ValueError``.

Selection and order (deterministic, independent of file order and of which media are on disk):
instances are ranked by ``sha256("<seed>:<dataset>:<id>")``. ``split="aux"`` keeps the first
``AUX_INSTANCES[family] / len(AUX_DATASETS[family])`` instances of that ranking; ``split="eval"``
keeps all of them. ``limit`` takes a prefix of the result (so smaller limits are nested in larger
ones). ``ids`` selects exactly those instances, in the given order, and raises on unknown ids.
Multiple-choice questions with empty or duplicate options are skipped (and counted in the log)
because they cannot be scored unambiguously. Durations of audio and video files are probed only
for the selected instances.

Each dataset module (``VQA/``, ``AQA/``, ``VideoQA/``) is imported lazily, only when its dataset is
requested, and exposes ``iter_instances(root)`` plus constants ``DATASET``, ``SPLIT`` and
``ANSWER_TYPE`` (and an explicit ``download(root)`` where an automatic download is possible).

Command line (from the repository root)::

    python -m MAD.DataLoaders.registry check GQA [--split eval] [--limit N] [--missing_out FILE]
    python -m MAD.DataLoaders.registry download IntentQA
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import importlib
import json
import logging
import os
import sys
from types import ModuleType
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

from aim.config import AUX_DATASETS, AUX_INSTANCES, DEFAULT_SEED, X_MODALITY, family_of

from . import DataUtil

logger = logging.getLogger(__name__)

#: Dataset key (aim.config) -> loader module, relative to this package.
LOADER_MODULES: Dict[str, str] = {
    "Visual7W": ".VQA.Visual7WDataLoader",
    "CLEVR": ".VQA.CLEVRDataLoader",
    "GQA": ".VQA.GQADataLoader",
    "OKVQA": ".VQA.OKVQADataLoader",
    "VCR": ".VQA.VCRDataLoader",
    "VQAv2": ".VQA.VQAv2DataLoader",
    "AudioMCQ": ".AQA.AudioMCQDataLoader",
    "Clotho": ".AQA.ClothoAQADataLoader",
    "DCASE": ".AQA.DCASEAQADataLoader",
    "VideoMME": ".VideoQA.VideoMMEDataLoader",
    "IntentQA": ".VideoQA.IntentQADataLoader",
    "NextQA": ".VideoQA.NExTQADataLoader",
}

SPLITS = ("eval", "aux")


def dataset_names(split: Optional[str] = None) -> List[str]:
    """All dataset keys, or only those of one role (``"aux"`` or ``"eval"``)."""
    names = list(LOADER_MODULES)
    return names if split is None else [d for d in names if role(d) == split]


def role(dataset: str) -> str:
    """``"aux"`` for router-training datasets, ``"eval"`` for evaluation benchmarks."""
    family = family_of(dataset)  # KeyError for unknown datasets
    return "aux" if dataset in AUX_DATASETS[family] else "eval"


def aux_count(dataset: str) -> int:
    """Number of auxiliary instances drawn from ``dataset`` (its share of ``AUX_INSTANCES``)."""
    family = family_of(dataset)
    members = AUX_DATASETS[family]
    if dataset not in members:
        raise ValueError(f"{dataset} is not an auxiliary dataset")
    base, extra = divmod(AUX_INSTANCES[family], len(members))
    return base + (1 if members.index(dataset) < extra else 0)


def check_split(dataset: str, split: str) -> None:
    """Leakage guard: benchmarks only with ``split="eval"``, auxiliary datasets only with ``split="aux"``."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    expected = role(dataset)
    if split != expected:
        kind = "an auxiliary (router-training) dataset" if expected == "aux" else "an evaluation benchmark"
        raise ValueError(f"{dataset} is {kind}; load it with split={expected!r}. Evaluation benchmarks are "
                         "never used for router training or threshold tuning.")


def loader(dataset: str) -> ModuleType:
    """Import (lazily) and return the loader module of ``dataset``."""
    if dataset not in LOADER_MODULES:
        raise KeyError(f"Unknown dataset {dataset!r}; expected one of {sorted(LOADER_MODULES)}")
    return importlib.import_module(LOADER_MODULES[dataset], __package__)


def order_key(seed: int, dataset: str, instance_id: str) -> str:
    """Rank of an instance in the seeded order (stable across machines and Python versions)."""
    return hashlib.sha256(f"{int(seed)}:{dataset}:{instance_id}".encode("utf-8")).hexdigest()


def _unique(stream: Iterable[dict], dataset: str) -> Iterator[dict]:
    """Pass instances through, raising on duplicate ids (compared case-insensitively, since ids name
    output files and some file systems ignore case)."""
    seen = set()
    for instance in stream:
        iid = instance["id"]
        if iid.lower() in seen:
            raise ValueError(f"{dataset}: duplicate instance id {iid!r}")
        seen.add(iid.lower())
        yield instance


def _scorable(stream: Iterable[dict], dataset: str) -> Iterator[dict]:
    """Skip multiple-choice questions whose options are empty or not distinct (they cannot be scored
    unambiguously) and log how many were skipped."""
    skipped = 0
    for instance in stream:
        if instance["answer_type"] == "mc" and not DataUtil.distinct_options(instance["options"]):
            skipped += 1
            continue
        yield instance
    if skipped:
        logger.warning("%s: skipped %d multiple-choice question(s) with empty or duplicate options", dataset, skipped)


def _select(stream: Iterable[dict], dataset: str, split: str, seed: int,
            limit: Optional[int], ids: Optional[Sequence[str]]) -> List[dict]:
    if ids is not None:
        wanted = list(dict.fromkeys(str(i) for i in ids))
        wanted_set = set(wanted)
        found = {inst["id"]: inst for inst in stream if inst["id"] in wanted_set}
        missing = [i for i in wanted if i not in found]
        if missing:
            raise KeyError(f"{dataset}: {len(missing)} requested id(s) not found, e.g. {missing[:5]}")
        selected = [found[i] for i in wanted]
    else:
        def key(inst: dict) -> str:
            return order_key(seed, dataset, inst["id"])

        if split == "aux":
            n = aux_count(dataset)
            selected = heapq.nsmallest(n, stream, key=key)
            if len(selected) < n:
                raise ValueError(f"{dataset} provides only {len(selected)} instances, but {n} are required as "
                                 f"auxiliary instances from it (aim.config.AUX_INSTANCES). {DataUtil.LAYOUT_HINT}")
        elif limit is not None:
            selected = heapq.nsmallest(limit, stream, key=key)
        else:
            selected = sorted(stream, key=key)
    return selected if limit is None else selected[:limit]


def _fill_durations(instances: List[dict]) -> None:
    for inst in instances:
        if inst["family"] != "vqa" and inst["duration"] is None:
            kind = X_MODALITY[inst["family"]]
            inst["duration"] = DataUtil.media_duration(inst["media"][kind], kind)


def missing_media(instances: Iterable[dict]) -> List[str]:
    """Sorted media paths of ``instances`` that do not exist on disk."""
    return sorted({p for inst in instances for p in inst["media"].values() if not os.path.isfile(p)})


def load_instances(dataset: str, split: str = "eval", limit: Optional[int] = None, seed: int = DEFAULT_SEED,
                   ids: Optional[Sequence[str]] = None, *, check_media: bool = True) -> List[dict]:
    """Load Instance records of ``dataset``; see the module docstring for the selection rules.

    With ``check_media`` (default) a ``FileNotFoundError`` lists the media files of the selected
    instances that are missing, instead of silently dropping those instances.
    """
    check_split(dataset, split)
    if limit is not None and int(limit) < 0:
        raise ValueError("limit must be >= 0")
    limit = None if limit is None else int(limit)
    module = loader(dataset)
    root = DataUtil.dataset_root(dataset)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"{dataset}: dataset folder {root} does not exist (set ${DataUtil.DATA_ROOT_ENV}). "
                                f"{DataUtil.LAYOUT_HINT}")
    stream = _scorable(_unique(module.iter_instances(root), dataset), dataset)
    selected = _select(stream, dataset, split, seed, limit, ids)
    _fill_durations(selected)
    if check_media:
        missing = missing_media(selected)
        if missing:
            shown = [DataUtil.relative_to_data_root(p) for p in missing[:5]]
            raise FileNotFoundError(
                f"{dataset}: {len(missing)} media file(s) of the selected instances are missing, e.g. {shown}. "
                f"List all of them with `python -m MAD.DataLoaders.registry check {dataset} --split {split}"
                f" --missing_out missing.txt`. {DataUtil.LAYOUT_HINT}")
    for inst in selected:
        DataUtil.validate_instance(inst)
        if inst["answer_type"] != module.ANSWER_TYPE:
            raise ValueError(f"{dataset}/{inst['id']}: answer_type {inst['answer_type']!r} != {module.ANSWER_TYPE!r}")
    return selected


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def _cmd_check(args: argparse.Namespace) -> int:
    split = args.split or role(args.dataset)
    instances = load_instances(args.dataset, split=split, limit=args.limit, seed=args.seed, check_media=False)
    missing = missing_media(instances)
    summary = {
        "dataset": args.dataset, "split": split, "official_split": loader(args.dataset).SPLIT,
        "family": family_of(args.dataset), "folder": DataUtil.relative_to_data_root(DataUtil.dataset_root(args.dataset)),
        "instances": len(instances), "missing_media": len(missing),
        "with_duration": sum(1 for i in instances if i["duration"] is not None),
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    for inst in instances[:args.show]:
        sys.stdout.write(json.dumps(inst, ensure_ascii=False) + "\n")
    if args.missing_out:
        with open(args.missing_out, "w", encoding="utf-8") as handle:
            handle.writelines(DataUtil.relative_to_data_root(p) + "\n" for p in missing)
    return 1 if missing else 0


def _cmd_download(args: argparse.Namespace) -> int:
    module = loader(args.dataset)
    download = getattr(module, "download", None)
    if download is None:
        raise SystemExit(f"{args.dataset} has no automatic download (license terms or manual steps). "
                         f"{DataUtil.LAYOUT_HINT}")
    download(DataUtil.dataset_root(args.dataset))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m MAD.DataLoaders.registry",
                                     description="Inspect or download the AIM datasets.")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="load a dataset and report its instances and missing media files")
    check.add_argument("dataset", choices=list(LOADER_MODULES))
    check.add_argument("--split", choices=SPLITS, default=None, help="default: the dataset's role")
    check.add_argument("--limit", type=int, default=None)
    check.add_argument("--seed", type=int, default=DEFAULT_SEED)
    check.add_argument("--show", type=int, default=1, help="print the first N instances as JSON")
    check.add_argument("--missing_out", default=None,
                       help="write the missing media files (relative to $AIM_DATA_ROOT) to this file")
    down = sub.add_parser("download", help="run the explicit download helper of a dataset (network access)")
    down.add_argument("dataset", choices=list(LOADER_MODULES))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        return _cmd_check(args) if args.command == "check" else _cmd_download(args)
    except (FileNotFoundError, ImportError, KeyError, ValueError) as err:
        parser.exit(2, f"error: {err}\n")


if __name__ == "__main__":
    sys.exit(main())
