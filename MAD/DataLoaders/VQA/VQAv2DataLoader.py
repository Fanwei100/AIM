"""VQAv2 loader — VQA evaluation benchmark (multiple choice).

Questions over the VQA abstract scenes (v002 release, val2015) with 18 answer candidates each
[Antol et al., ICCV 2015], distributed with VQA v2 [Goyal et al., CVPR 2017]. The gold option is
the annotation's ``multiple_choice_answer``; questions whose gold answer is not among the
candidates are skipped (they cannot be scored as multiple choice). The ten human ``answers`` are
never read.

Official files (directly in the folder or in the folders created by unzip)::

    $AIM_DATA_ROOT/VQA/VQAv2/[Questions_Val_abstract_v002/]MultipleChoice_abstract_v002_val2015_questions.json
    $AIM_DATA_ROOT/VQA/VQAv2/[Annotations_Val_abstract_v002/]abstract_v002_val2015_annotations.json
    $AIM_DATA_ROOT/VQA/VQAv2/scene_img_abstract_v002_val2015/abstract_v002_val2015_<image_id:012d>.png
"""
from __future__ import annotations

import logging
import os
from typing import Iterator

from ..DataUtil import make_instance, match_option, read_json, require_file, safe_id

logger = logging.getLogger(__name__)

DATASET = "VQAv2"
SPLIT = "val2015"
ANSWER_TYPE = "mc"
QUESTIONS_FILE = "MultipleChoice_abstract_v002_val2015_questions.json"
ANNOTATIONS_FILE = "abstract_v002_val2015_annotations.json"
QUESTIONS_DIR = "Questions_Val_abstract_v002"
ANNOTATIONS_DIR = "Annotations_Val_abstract_v002"
IMAGE_DIR = "scene_img_abstract_v002_val2015"


def iter_instances(root: str) -> Iterator[dict]:
    """Yield the val2015 multiple-choice questions as Instance records."""
    questions_path = require_file([os.path.join(root, QUESTIONS_FILE), os.path.join(root, QUESTIONS_DIR, QUESTIONS_FILE)],
                                  DATASET, "question file")
    annotations_path = require_file([os.path.join(root, ANNOTATIONS_FILE),
                                     os.path.join(root, ANNOTATIONS_DIR, ANNOTATIONS_FILE)], DATASET, "annotation file")
    annotations = {a["question_id"]: a for a in read_json(annotations_path)["annotations"]}
    skipped = 0
    for q in read_json(questions_path)["questions"]:
        ann = annotations.get(q["question_id"])
        options = [str(o) for o in q.get("multiple_choices", [])]
        gold = match_option(ann["multiple_choice_answer"], options) if ann is not None else None
        if gold is None:
            skipped += 1
            continue
        yield make_instance(
            instance_id=safe_id(q["question_id"]), dataset=DATASET, question=q["question"], answer_type=ANSWER_TYPE,
            options=options, gold_index=gold,
            media_path=os.path.join(root, IMAGE_DIR, f"abstract_v002_{SPLIT}_{int(q['image_id']):012d}.png"),
            meta={"split": SPLIT, "image_id": int(q["image_id"])})
    if skipped:
        logger.info("%s: skipped %d questions without a scorable gold option", DATASET, skipped)
