"""GQA loader — VQA evaluation benchmark.

GQA [Hudson and Manning, CVPR 2019] evaluates compositional visual reasoning over real-world images
with scene-graph annotations. The standard evaluation split, test-dev balanced (12,578 questions), is
used; answers are single words or short phrases ("open", normalised exact match in :mod:`aim.metrics`).
Only the short ``answer`` is used as the reference; the ``fullAnswer`` sentence is never loaded.

Official files (``$AIM_DATA_ROOT/VQA/GQA``)::

    questions1.2/testdev_balanced_questions.json   {qid: {"question", "answer", "imageId", "types", ...}}
    images/<imageId>.jpg
"""
from __future__ import annotations

import os
from typing import Iterator

from ..DataUtil import make_instance, read_json, require_file

DATASET = "GQA"
SPLIT = "testdev_balanced"
ANSWER_TYPE = "open"
QUESTIONS_FILE = "testdev_balanced_questions.json"


def iter_instances(root: str) -> Iterator[dict]:
    """Yield the GQA test-dev balanced questions as Instance records."""
    path = require_file([os.path.join(root, "questions1.2", QUESTIONS_FILE), os.path.join(root, QUESTIONS_FILE)],
                        DATASET, "question file")
    for qid, annot in read_json(path).items():
        yield make_instance(
            instance_id=str(qid), dataset=DATASET, question=annot["question"], answer_type=ANSWER_TYPE,
            answers=[str(annot["answer"])], media_path=os.path.join(root, "images", f"{annot['imageId']}.jpg"),
            meta={"split": SPLIT, "image_id": str(annot["imageId"]), "types": annot.get("types", {})})
