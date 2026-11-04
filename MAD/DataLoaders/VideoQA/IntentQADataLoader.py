"""IntentQA loader — Video-QA evaluation benchmark.

IntentQA [Li et al., ICCV 2023] evaluates intent and causal reasoning over daily-life videos with
five-way multiple-choice questions (``answer_type="mc"``). The official test split is used
(2,134 questions).

Official files (annotation CSVs in the NExT-QA format; the Hugging Face mirror
``hamedrahimi/IntentQA`` keeps them under ``IntentQA/``)::

    $AIM_DATA_ROOT/VideoQA/IntentQA/test.csv              (or IntentQA/test.csv)
        columns: video_id, frame_count, width, height, question, answer (0-4), qid, type, a0..a4, ...
    $AIM_DATA_ROOT/VideoQA/IntentQA/videos/<video_id>.mp4   (or IntentQA/videos/<video_id>.mp4)

Instance ids are ``<video_id>_<qid>`` (``qid`` numbers the questions of one video).
"""
from __future__ import annotations

import logging
import os
from typing import Iterable, Iterator, Optional

from ..DataUtil import first_existing, hf_file, hf_snapshot, make_instance, read_csv, require_file, safe_id

logger = logging.getLogger(__name__)

DATASET = "IntentQA"
SPLIT = "test"
ANSWER_TYPE = "mc"
HF_REPO = "hamedrahimi/IntentQA"
CSV_FILE = "test.csv"
N_OPTIONS = 5


def _video(root: str, video_id: str) -> str:
    candidates = [os.path.join(root, "videos", f"{video_id}.mp4"),
                  os.path.join(root, "IntentQA", "videos", f"{video_id}.mp4")]
    return first_existing(candidates) or candidates[0]


def iter_instances(root: str) -> Iterator[dict]:
    """Yield the IntentQA test questions as Instance records."""
    path = require_file([os.path.join(root, CSV_FILE), os.path.join(root, "IntentQA", CSV_FILE)],
                        DATASET, "question file")
    for row in read_csv(path):
        video_id, qid = row["video_id"], row["qid"]
        yield make_instance(
            instance_id=safe_id(f"{video_id}_{qid}"), dataset=DATASET, question=row["question"],
            answer_type=ANSWER_TYPE, options=[row[f"a{i}"] for i in range(N_OPTIONS)],
            gold_index=int(row["answer"]), media_path=_video(root, video_id),
            meta={"split": SPLIT, "video_id": video_id, "question_type": row.get("type")})


def download(root: str, video_ids: Optional[Iterable[str]] = None) -> None:
    """Download the test CSV and its videos from the Hugging Face mirror (``HF_REPO``)."""
    csv_path = hf_file(HF_REPO, f"IntentQA/{CSV_FILE}", root)
    if video_ids is None:
        video_ids = {row["video_id"] for row in read_csv(csv_path)}
    patterns = [f"IntentQA/videos/{vid}.mp4" for vid in sorted(set(map(str, video_ids)))]
    hf_snapshot(HF_REPO, root, patterns)
    logger.info("%s: test CSV and %d video(s) saved under %s", DATASET, len(patterns), root)
