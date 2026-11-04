"""CLEVR v1.0 loader — auxiliary router-training data for VQA.

The VQA router is trained on 500 auxiliary instances from Visual7W and CLEVR [Johnson et al., CVPR 2017]
(250 each, ``aim.config.AUX_INSTANCES``). CLEVR answers are single words or numbers ("open", scored by
normalised exact match in :mod:`aim.metrics`). The val split is used because the answers of the CLEVR
test split are not public. All val questions are eligible (no question-type filtering).

Official files (``$AIM_DATA_ROOT/VQA/CLEVR``, the content of ``CLEVR_v1.0.zip``)::

    questions/CLEVR_val_questions.json   {"questions": [{"question_index", "image_index", "image_filename",
                                                          "question", "answer", "question_family_index", ...}]}
    images/val/CLEVR_val_<index>.png
"""
from __future__ import annotations

import os
from typing import Iterator

from ..DataUtil import make_instance, read_json, require_file

DATASET = "CLEVR"
SPLIT = "val"
ANSWER_TYPE = "open"
QUESTIONS_FILE = os.path.join("questions", "CLEVR_val_questions.json")


def iter_instances(root: str) -> Iterator[dict]:
    """Yield the CLEVR v1.0 val questions as Instance records."""
    path = require_file([os.path.join(root, QUESTIONS_FILE)], DATASET, "question file")
    for q in read_json(path)["questions"]:
        yield make_instance(
            instance_id=str(q["question_index"]), dataset=DATASET, question=q["question"],
            answer_type=ANSWER_TYPE, answers=[str(q["answer"])],
            media_path=os.path.join(root, "images", SPLIT, q["image_filename"]),
            meta={"split": SPLIT, "image_index": q["image_index"],
                  "question_family_index": q.get("question_family_index")})
