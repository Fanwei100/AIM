"""Clotho-AQA loader — Audio-QA evaluation benchmark.

Clotho-AQA [Lipping et al., EUSIPCO 2022] contains open-ended questions over 15-30 s environmental sound
recordings ("yes"/"no" or single-word answers). The official test split is used (473 recordings,
six questions each). Every question was answered by three annotators (one CSV row per annotator answer);
the reference answer is the majority answer, i.e. the answer given by at least two of the three
annotators — the "Majority votes" setting of the Clotho-AQA paper. Questions without a majority answer
are excluded (their number is logged). Scoring: normalised exact match (``answer_type="open"``).

Official files (Zenodo record 6473207; ``$AIM_DATA_ROOT/AQA/Clotho``)::

    clotho_aqa_test.csv          columns: file_name, QuestionText, answer, confidence
    audio_files/<file_name>      (from audio_files.zip)

Instance ids are ``<file stem>_<hash of file name and question>`` (the CSV has no question id).
"""
from __future__ import annotations

import logging
import os
from collections import Counter
from typing import Dict, Iterator, List, Optional, Tuple

from aim.metrics import normalize_answer

from ..DataUtil import download_url, extract_members, make_instance, read_csv, require_file, safe_id, short_hash

logger = logging.getLogger(__name__)

DATASET = "Clotho"
SPLIT = "test"
ANSWER_TYPE = "open"
CSV_FILE = "clotho_aqa_test.csv"
AUDIO_DIR = "audio_files"
ZENODO_FILES = "https://zenodo.org/records/6473207/files"


def majority_answer(answers: List[str]) -> Optional[str]:
    """The answer given by at least two annotators (and more often than any other answer), else None."""
    counts = Counter(normalize_answer(a) for a in answers if normalize_answer(a))
    if not counts:
        return None
    ranked = counts.most_common()
    best, best_count = ranked[0]
    if best_count < 2 or (len(ranked) > 1 and ranked[1][1] == best_count):
        return None
    return next(a for a in answers if normalize_answer(a) == best)


def _audio_name(file_name: str) -> str:
    return file_name if os.path.splitext(file_name)[1] else file_name + ".wav"


def iter_instances(root: str) -> Iterator[dict]:
    """Yield the Clotho-AQA test questions that have a majority answer as Instance records."""
    path = require_file([os.path.join(root, CSV_FILE)], DATASET, "question file")
    grouped: Dict[Tuple[str, str], List[str]] = {}
    for row in read_csv(path):
        grouped.setdefault((row["file_name"], row["QuestionText"]), []).append(row["answer"])
    no_majority = 0
    for (file_name, question), answers in grouped.items():
        reference = majority_answer(answers)
        if reference is None:
            no_majority += 1
            continue
        stem = os.path.splitext(file_name)[0]
        yield make_instance(
            instance_id=f"{safe_id(stem)[:48]}_{short_hash(file_name, question)}", dataset=DATASET,
            question=question, answer_type=ANSWER_TYPE, answers=[reference],
            media_path=os.path.join(root, AUDIO_DIR, _audio_name(file_name)),
            meta={"split": SPLIT, "file_name": file_name})
    if no_majority:
        logger.info("%s: %d of %d test questions have no majority answer and are excluded",
                    DATASET, no_majority, len(grouped))


def download(root: str) -> None:
    """Download the official test CSV and the test recordings from Zenodo (record 6473207)."""
    os.makedirs(root, exist_ok=True)
    download_url(f"{ZENODO_FILES}/LICENSE.txt?download=1", os.path.join(root, "LICENSE.txt"))
    csv_path = download_url(f"{ZENODO_FILES}/{CSV_FILE}?download=1", os.path.join(root, CSV_FILE))
    needed = {_audio_name(row["file_name"]) for row in read_csv(csv_path)}
    archive = download_url(f"{ZENODO_FILES}/audio_files.zip?download=1", os.path.join(root, "audio_files.zip"))
    extract_members(archive, os.path.join(root, AUDIO_DIR), lambda name: name in needed)
    os.remove(archive)
