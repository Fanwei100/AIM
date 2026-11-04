"""DCASE 2025 Task 5 (Audio Question Answering) loader — Audio-QA evaluation benchmark.

DCASE [He et al., DCASE 2025 Challenge] contains multiple-choice questions over acoustic-event
recordings in three parts (Bioacoustics QA, Temporal Soundscapes QA, Complex QA). The development
evaluation split ("dev") of the official development set is used (the challenge evaluation-set labels
are not public). Scoring: option accuracy (``answer_type="mc"``).

Official release (gated Hugging Face dataset ``PeacefulData/2025_DCASE_AudioQA_Official``, one JSON
file per question; audio from the organisers' download scripts)::

    $AIM_DATA_ROOT/AQA/DCASE/dcase_2025_question_path/dev/<name>.json
        {"audio_url", "question", "choice": ["A. ...", "B. ...", ...], "answer": "B. ...", "question_type", ...}
    $AIM_DATA_ROOT/AQA/DCASE/local_audio_path/dev/<file>.wav

``audio_url`` is resolved relative to the question file (the official layout), then by its base name
under ``local_audio_path/dev`` and anywhere below ``local_audio_path``. The instance id is the question
file name. Questions whose audio is missing are reported by the registry, never dropped silently.
"""
from __future__ import annotations

import glob
import logging
import os
from typing import Dict, Iterator, Optional

from ..DataUtil import (LAYOUT_HINT, gold_from_answer, hf_snapshot, make_instance, read_json, safe_id,
                        strip_option_letters)

logger = logging.getLogger(__name__)

DATASET = "DCASE"
SPLIT = "dev"
ANSWER_TYPE = "mc"
HF_REPO = "PeacefulData/2025_DCASE_AudioQA_Official"
QUESTION_DIR = os.path.join("dcase_2025_question_path", "dev")
AUDIO_DIR = "local_audio_path"


class _AudioResolver:
    """Find the recording of a question from its ``audio_url`` (index of local files built on demand)."""

    def __init__(self, root: str) -> None:
        self.audio_root = os.path.join(root, AUDIO_DIR)
        self._index: Optional[Dict[str, str]] = None

    def _lookup(self, name: str) -> Optional[str]:
        if self._index is None:
            self._index = {}
            for folder, _, files in os.walk(self.audio_root):
                for fname in sorted(files):
                    self._index.setdefault(fname, os.path.join(folder, fname))
        return self._index.get(name)

    def __call__(self, audio_url: str, question_dir: str) -> str:
        url = audio_url.strip().replace("\\", "/")
        name = os.path.basename(url.split("?")[0])
        if url and "://" not in url:
            candidate = os.path.normpath(os.path.join(question_dir, url))
            if os.path.isfile(candidate):
                return candidate
        expected = os.path.join(self.audio_root, SPLIT, name)
        if os.path.isfile(expected):
            return expected
        return self._lookup(name) or expected


def iter_instances(root: str) -> Iterator[dict]:
    """Yield the DCASE 2025 Task 5 development-evaluation questions as Instance records."""
    question_dir = os.path.join(root, QUESTION_DIR)
    files = sorted(glob.glob(os.path.join(question_dir, "*.json")))
    if not files:
        raise FileNotFoundError(f"{DATASET}: no question files in {question_dir}. {LAYOUT_HINT}")
    resolve = _AudioResolver(root)
    unmatched = 0
    for path in files:
        data = read_json(path)
        records = data if isinstance(data, list) else [data]
        stem = os.path.splitext(os.path.basename(path))[0]
        for k, rec in enumerate(records):
            options = strip_option_letters(rec.get("choice") or rec.get("choices") or [])
            gold = gold_from_answer(rec.get("answer"), options)
            if gold is None:
                unmatched += 1
                continue
            yield make_instance(
                instance_id=safe_id(stem if len(records) == 1 else f"{stem}_{k}"), dataset=DATASET,
                question=rec["question"], answer_type=ANSWER_TYPE, options=options, gold_index=gold,
                media_path=resolve(str(rec.get("audio_url", "")), os.path.dirname(path)),
                meta={"split": SPLIT, "question_type": rec.get("question_type"), "source_id": rec.get("id")})
    if unmatched:
        logger.warning("%s: %d question(s) whose answer matches no option are skipped", DATASET, unmatched)


def download(root: str) -> None:
    """Fetch the official question files (gated: needs HF_TOKEN). Audio requires the organisers' scripts."""
    hf_snapshot(HF_REPO, root, [f"dcase_2025_question_path/{SPLIT}/*.json", "*.sh", "*.py", "README.md"])
    logger.info("DCASE questions saved under %s. The audio is not downloaded automatically: review and run the "
                "organisers' scripts from that folder (download_dcase_25_task5_challenge_audio.sh for the Zenodo "
                "archives and download_and_process_audio.py for the Part 1 recordings).", root)
