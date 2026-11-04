"""OKVQA loader — VQA evaluation benchmark (multiple choice).

Outside-knowledge questions over MS COCO images with four answer choices each, from the A-OKVQA
v1.0 validation release [Schwenk et al., ECCV 2022], which builds on OK-VQA [Marino et al.,
CVPR 2019]. Questions flagged ``difficult_direct_answer`` are excluded. The ``rationales`` and
``direct_answers`` fields are gold annotations and are never read.

Official files::

    $AIM_DATA_ROOT/VQA/OKVQA/aokvqa_v1p0_val.json
    $AIM_DATA_ROOT/VQA/COCO/val2017/<image_id:012d>.jpg
"""
from __future__ import annotations

import os
from typing import Iterator

from ..DataUtil import dataset_dir, make_instance, read_json, require_file, safe_id

DATASET = "OKVQA"
SPLIT = "val"
ANSWER_TYPE = "mc"
QUESTIONS_FILE = "aokvqa_v1p0_val.json"


def coco_val2017_dir() -> str:
    """Folder of the MS COCO val2017 images."""
    return os.path.join(dataset_dir("COCO", "VQA"), "val2017")


def iter_instances(root: str) -> Iterator[dict]:
    """Yield the val questions (four options, gold = ``correct_choice_idx``) as Instance records."""
    path = require_file([os.path.join(root, QUESTIONS_FILE)], DATASET, "question file")
    image_dir = coco_val2017_dir()
    for q in read_json(path):
        if q.get("difficult_direct_answer"):
            continue
        yield make_instance(
            instance_id=safe_id(q["question_id"]), dataset=DATASET, question=q["question"], answer_type=ANSWER_TYPE,
            options=list(q["choices"]), gold_index=int(q["correct_choice_idx"]),
            media_path=os.path.join(image_dir, f"{int(q['image_id']):012d}.jpg"),
            meta={"split": SPLIT, "image_id": int(q["image_id"])})
