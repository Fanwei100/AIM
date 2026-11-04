"""Video-MME loader — auxiliary router-training data for Video-QA.

The Video-QA router is trained on 250 auxiliary instances from Video-MME [Fu et al., CVPR 2025]
(``aim.config.AUX_INSTANCES``): four-way multiple-choice questions over YouTube videos in three duration
classes (short < 2 min, medium 4-15 min, long 30-60 min).

The auxiliary pool is the ``short`` class (``AUX_DURATION_CLASSES``; 900 questions over 300 videos).
Short videos keep the data-collection cost of debating every auxiliary instance under all seven
combinations manageable. ``Instance.duration`` stays in seconds (ffprobe); the class is
``meta["duration_class"]``.

Official release (Hugging Face ``lmms-lab/Video-MME``)::

    $AIM_DATA_ROOT/VideoQA/VideoMME/videomme/test-00000-of-00001.parquet
        columns: video_id, duration, domain, sub_category, url, videoID, question_id, task_type,
                 question, options ["A. ...", "B. ...", "C. ...", "D. ..."], answer ("A"-"D")
    $AIM_DATA_ROOT/VideoQA/VideoMME/videos/<videoID>.mp4     (or data/<videoID>.mp4 as extracted
                                                              from videos_chunked_XX.zip)
"""
from __future__ import annotations

import glob
import logging
import os
from typing import Iterable, Iterator, List, Optional, Sequence

from ..DataUtil import (LAYOUT_HINT, extract_members, gold_from_answer, hf_file, make_instance, safe_id,
                        strip_option_letters, to_builtin)

logger = logging.getLogger(__name__)

DATASET = "VideoMME"
SPLIT = "test"
ANSWER_TYPE = "mc"
HF_REPO = "lmms-lab/Video-MME"
PARQUET_FILE = "videomme/test-00000-of-00001.parquet"
VIDEO_CHUNKS = tuple(f"videos_chunked_{i:02d}.zip" for i in range(1, 21))
#: Duration classes of the auxiliary pool (documented assumption, see the module docstring).
AUX_DURATION_CLASSES = ("short",)
_VIDEO_FOLDERS = ("videos", "data")
_VIDEO_EXTENSIONS = (".mp4", ".MP4", ".mkv")


def _read_parquet(path: str) -> List[dict]:
    """Rows of the official parquet file as plain Python dicts (needs pandas + pyarrow)."""
    try:
        import pandas as pd
        frame = pd.read_parquet(path)
    except ImportError as err:
        raise ImportError("Reading the Video-MME parquet file needs `pip install pandas pyarrow`.") from err
    return [to_builtin(row) for row in frame.to_dict("records")]


def read_rows(root: str) -> List[dict]:
    """All Video-MME question rows (2,700) of the official release."""
    candidates = [os.path.join(root, PARQUET_FILE)] + sorted(glob.glob(os.path.join(root, "videomme", "*.parquet")))
    path = next((p for p in candidates if os.path.isfile(p)), None)
    if path is None:
        raise FileNotFoundError(f"{DATASET}: {PARQUET_FILE} not found under {root}. {LAYOUT_HINT}")
    return _read_parquet(path)


def video_path(root: str, youtube_id: str) -> str:
    """Local file of a video (``videos/`` or ``data/``, .mp4/.MP4/.mkv); the expected path if absent."""
    for folder in _VIDEO_FOLDERS:
        for ext in _VIDEO_EXTENSIONS:
            path = os.path.join(root, folder, youtube_id + ext)
            if os.path.isfile(path):
                return path
    return os.path.join(root, _VIDEO_FOLDERS[0], youtube_id + ".mp4")


def iter_instances(root: str, duration_classes: Optional[Sequence[str]] = AUX_DURATION_CLASSES) -> Iterator[dict]:
    """Yield the Video-MME questions of ``duration_classes`` (None = all classes) as Instance records."""
    rows = read_rows(root)
    if duration_classes:
        present = {row.get("duration") for row in rows}
        absent = sorted(set(duration_classes) - present)
        if absent:
            raise ValueError(f"{DATASET}: duration class(es) {absent} not found; the file has {sorted(map(str, present))}")
    for row in rows:
        if duration_classes and row.get("duration") not in duration_classes:
            continue
        options = strip_option_letters(row["options"])
        gold = gold_from_answer(row["answer"], options)
        if gold is None:
            raise ValueError(f"{DATASET}/{row['question_id']}: answer {row['answer']!r} matches no option")
        youtube_id = str(row["videoID"])
        yield make_instance(
            instance_id=safe_id(row["question_id"]), dataset=DATASET, question=row["question"],
            answer_type=ANSWER_TYPE, options=options, gold_index=gold, media_path=video_path(root, youtube_id),
            meta={"split": SPLIT, "video_id": str(row.get("video_id")), "youtube_id": youtube_id,
                  "duration_class": row.get("duration"), "domain": row.get("domain"),
                  "sub_category": row.get("sub_category"), "task_type": row.get("task_type")})


def download(root: str, youtube_ids: Optional[Iterable[str]] = None) -> None:
    """Download the question file and extract the needed videos from the official zip chunks (about 100 GB).

    ``youtube_ids`` defaults to every video of the auxiliary pool (``AUX_DURATION_CLASSES``). Chunks are
    fetched one at a time, only the needed videos are kept, and each chunk is deleted after extraction.
    """
    hf_file(HF_REPO, PARQUET_FILE, root)
    if youtube_ids is None:
        youtube_ids = {inst["meta"]["youtube_id"] for inst in iter_instances(root)}
    needed = {str(v) for v in youtube_ids}
    out_dir = os.path.join(root, _VIDEO_FOLDERS[0])

    def missing() -> set:
        return {v for v in needed if not os.path.isfile(video_path(root, v))}

    for chunk in VIDEO_CHUNKS:
        todo = missing()
        if not todo:
            break
        archive = hf_file(HF_REPO, chunk, root)
        extract_members(archive, out_dir, lambda name: os.path.splitext(name)[0] in todo)
        os.remove(archive)
    if missing():
        logger.warning("%s: %d video(s) were not found in the official chunks", DATASET, len(missing()))
