"""AudioMCQ loader — auxiliary router-training data for Audio-QA.

The Audio-QA router is trained on 250 auxiliary instances from AudioMCQ [He et al., ICLR 2026]
(``aim.config.AUX_INSTANCES``), four-way multiple-choice questions over sound, music and speech.

Official release (Hugging Face ``inclusionAI/AudioMCQ``, one JSON Lines file per source corpus)::

    $AIM_DATA_ROOT/AQA/AudioMCQ/datasets/AudioMCQ_<Source>.jsonl
        {"source_dataset", "id", "question_type", "audio_path", "question", "choices", "answer",
         "structured_cot", "unstructured_cot", "audio-contribution"}
    $AIM_DATA_ROOT/AQA/AudioMCQ/<audio_path>          audio fetched from the source corpora

JSON Lines (or JSON list) files placed directly in the dataset folder are read as well; ``audio`` /
``options`` are accepted as aliases of ``audio_path`` / ``choices``, and ``answer`` may be the option
text, its letter or its index.

Leakage rules: the chain-of-thought fields (``structured_cot``, ``unstructured_cot``) explain the correct
answer and are never copied into an instance. Questions built on Clotho audio
(``source_dataset == "Clotho"``) are excluded from the auxiliary pool because the Clotho-AQA benchmark
uses the same recordings, so the auxiliary data stay disjoint from the evaluation benchmarks.
Instance ids are ``<source_dataset>_<id>`` because the raw ids are only unique within one source file.
"""
from __future__ import annotations

import glob
import logging
import os
from collections import Counter
from typing import Iterator, List, Sequence

from ..DataUtil import LAYOUT_HINT, gold_from_answer, hf_snapshot, iter_jsonl, make_instance, read_json, safe_id

logger = logging.getLogger(__name__)

DATASET = "AudioMCQ"
SPLIT = "train"
ANSWER_TYPE = "mc"
HF_REPO = "inclusionAI/AudioMCQ"
#: Source corpora excluded from the auxiliary pool (shared recordings with an evaluation benchmark).
EXCLUDED_SOURCES = ("Clotho",)


def record_files(root: str) -> List[str]:
    """JSON Lines / JSON files of the release (``datasets/`` sub-folder of the HF repo, or the folder itself)."""
    files = []
    for folder in (os.path.join(root, "datasets"), root):
        files += sorted(glob.glob(os.path.join(folder, "*.jsonl"))) + sorted(glob.glob(os.path.join(folder, "*.json")))
    return files


def _records(path: str) -> Iterator[dict]:
    if path.endswith(".jsonl"):
        yield from iter_jsonl(path)
    else:
        data = read_json(path)
        yield from (data if isinstance(data, list) else [data])


def iter_instances(root: str, excluded_sources: Sequence[str] = EXCLUDED_SOURCES) -> Iterator[dict]:
    """Yield the AudioMCQ questions (minus ``excluded_sources``) as Instance records."""
    files = record_files(root)
    if not files:
        raise FileNotFoundError(f"{DATASET}: no AudioMCQ_*.jsonl file in {root}/datasets or {root}. {LAYOUT_HINT}")
    skipped: Counter = Counter()
    for path in files:
        for rec in _records(path):
            source = str(rec.get("source_dataset") or "").strip()
            if source in excluded_sources:
                skipped[f"source {source}"] += 1
                continue
            choices = [str(c).strip() for c in (rec.get("choices") or rec.get("options") or [])]
            gold = gold_from_answer(rec.get("answer"), choices)
            audio = str(rec.get("audio_path") or rec.get("audio") or "").strip()
            if gold is None or not audio or not str(rec.get("question") or "").strip():
                skipped["answer not among the choices or missing field"] += 1
                continue
            raw_id = f"{source}_{rec['id']}" if source else str(rec["id"])
            yield make_instance(
                instance_id=safe_id(raw_id), dataset=DATASET, question=rec["question"], answer_type=ANSWER_TYPE,
                options=choices, gold_index=gold,
                media_path=audio if os.path.isabs(audio) else os.path.normpath(os.path.join(root, audio)),
                meta={"split": SPLIT, "source_dataset": source, "question_type": rec.get("question_type"),
                      "audio_contribution": rec.get("audio-contribution", rec.get("audio_contribution"))})
    if skipped:
        logger.info("%s: skipped %s", DATASET, dict(skipped))


def download(root: str) -> None:
    """Fetch the question files from the Hugging Face Hub (``HF_REPO``); the audio comes from the source corpora."""
    hf_snapshot(HF_REPO, root, ["datasets/*.jsonl", "README.md"])
    logger.info("AudioMCQ questions saved under %s. The audio files are NOT included: obtain the files of the "
                "sampled instances from their source corpora (see the AudioMCQ README) and place them at "
                "<dataset folder>/<audio_path>; list them with `python -m MAD.DataLoaders.registry check AudioMCQ "
                "--missing_out missing.txt`.", root)
