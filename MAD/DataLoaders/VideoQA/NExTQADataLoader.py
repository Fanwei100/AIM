"""NExT-QA loader — Video-QA evaluation benchmark.

NExT-QA [Xiao et al., CVPR 2021] evaluates temporal and causal action reasoning in short videos with
five-way multiple-choice questions (``answer_type="mc"``). The official validation split is used
(4,996 questions); the dataset key is ``NextQA``.

Official files (github.com/doc-doc/NExT-QA, ``dataset/nextqa``; videos from the NExTVideo archive)::

    $AIM_DATA_ROOT/VideoQA/NextQA/val.csv
        columns: video, frame_count, width, height, question, answer (0-4), qid, type, a0..a4
    $AIM_DATA_ROOT/VideoQA/NextQA/map_vid_vidorID.json       {"<video>": "<folder>/<video>"}
    $AIM_DATA_ROOT/VideoQA/NextQA/NExTVideo/<folder>/<video>.mp4   (official layout), or
    $AIM_DATA_ROOT/VideoQA/NextQA/videos/<video>.mp4               (flat layout)

Instance ids are ``<video>_<qid>`` (``qid`` numbers the questions of one video).
"""
from __future__ import annotations

import logging
import os
from typing import Dict, Iterator

from ..DataUtil import (download_url, extract_members, first_existing, hf_file, make_instance, read_csv, read_json,
                        require_file, safe_id)

logger = logging.getLogger(__name__)

DATASET = "NextQA"
SPLIT = "val"
ANSWER_TYPE = "mc"
CSV_FILE = "val.csv"
MAP_FILE = "map_vid_vidorID.json"
N_OPTIONS = 5
GITHUB_RAW = "https://raw.githubusercontent.com/doc-doc/NExT-QA/main/dataset/nextqa"
HF_MIRROR = "lmms-lab/NExTQA"


def _video(root: str, video: str, folders: Dict[str, str]) -> str:
    candidates = [os.path.join(root, "videos", f"{video}.mp4")]
    if video in folders:
        candidates.append(os.path.join(root, "NExTVideo", f"{folders[video]}.mp4"))
    return first_existing(candidates) or candidates[-1]


def iter_instances(root: str) -> Iterator[dict]:
    """Yield the NExT-QA validation questions as Instance records."""
    path = require_file([os.path.join(root, CSV_FILE), os.path.join(root, "nextqa", CSV_FILE)],
                        DATASET, "question file")
    map_path = first_existing([os.path.join(root, MAP_FILE), os.path.join(root, "nextqa", MAP_FILE)])
    folders = {str(k): str(v) for k, v in read_json(map_path).items()} if map_path else {}
    for row in read_csv(path):
        video, qid = row["video"], row["qid"]
        yield make_instance(
            instance_id=safe_id(f"{video}_{qid}"), dataset=DATASET, question=row["question"],
            answer_type=ANSWER_TYPE, options=[row[f"a{i}"] for i in range(N_OPTIONS)],
            gold_index=int(row["answer"]), media_path=_video(root, video, folders),
            meta={"split": SPLIT, "video_id": video, "question_type": row.get("type")})


def download(root: str) -> None:
    """Download val.csv and the video map from GitHub and the validation videos from the HF mirror (``HF_MIRROR``)."""
    csv_path = download_url(f"{GITHUB_RAW}/{CSV_FILE}", os.path.join(root, CSV_FILE))
    download_url(f"{GITHUB_RAW}/{MAP_FILE}", os.path.join(root, MAP_FILE))
    needed = {f"{row['video']}.mp4" for row in read_csv(csv_path)}
    archive = hf_file(HF_MIRROR, "videos.zip", root)
    written = extract_members(archive, os.path.join(root, "videos"), lambda name: name in needed)
    os.remove(archive)
    if len(written) < len(needed):
        logger.warning("%s: %d of %d validation videos are not in the mirror archive; get them from the "
                       "official NExTVideo release", DATASET, len(needed) - len(written), len(needed))
