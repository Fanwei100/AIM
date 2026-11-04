"""Visual7W "telling" loader — auxiliary router-training data for VQA.

The VQA router is trained on 500 auxiliary instances from Visual7W [Zhu et al., CVPR 2016] and
CLEVR (250 each, ``aim.config.AUX_INSTANCES``). Visual7W "telling" questions (what / where / when /
who / why / how) are four-way multiple choice: the human answer plus the three human-written
distractors in ``multiple_choices``.

Official files (``$AIM_DATA_ROOT/VQA/Visual7W``)::

    dataset_v7w_telling.json      {"images": [{"image_id", "filename", "split", "qa_pairs": [
                                      {"qa_id", "image_id", "question", "answer", "multiple_choices", "type"}]}]}
    images/v7w_<image_id>.jpg

The options are shuffled deterministically per ``qa_id`` (never per sampling seed), so an instance
keeps the same option order and ``gold_index`` in every run.
"""
from __future__ import annotations

import hashlib
import logging
import os
import random
from typing import Iterator, List, Optional, Tuple

from ..DataUtil import make_instance, read_json, require_file

logger = logging.getLogger(__name__)

DATASET = "Visual7W"
#: Official split the auxiliary instances are drawn from.
SPLIT = "train"
ANSWER_TYPE = "mc"
QUESTIONS_FILE = "dataset_v7w_telling.json"


def shuffled_options(qa_id: str, answer: str, distractors: List[str]) -> Optional[Tuple[List[str], int]]:
    """Answer + distractors in a fixed pseudo-random order keyed by ``qa_id``; returns (options, gold_index)."""
    options = list(dict.fromkeys([answer] + [d for d in distractors if d]))
    if len(options) < 2:
        return None
    rng = random.Random(int(hashlib.sha256(f"{DATASET}-options:{qa_id}".encode("utf-8")).hexdigest(), 16))
    order = list(range(len(options)))
    rng.shuffle(order)
    return [options[i] for i in order], order.index(0)


def iter_instances(root: str, split: str = SPLIT) -> Iterator[dict]:
    """Yield the Visual7W telling questions of ``split`` as Instance records."""
    path = require_file([os.path.join(root, QUESTIONS_FILE)], DATASET, "question file")
    skipped = 0
    for image in read_json(path)["images"]:
        if image.get("split") != split:
            continue
        filename = image.get("filename") or f"v7w_{image['image_id']}.jpg"
        for qa in image["qa_pairs"]:
            qa_id = str(qa["qa_id"])
            built = shuffled_options(qa_id, str(qa["answer"]).strip(),
                                     [str(d).strip() for d in qa.get("multiple_choices", [])])
            if built is None:
                skipped += 1
                continue
            options, gold = built
            yield make_instance(
                instance_id=qa_id, dataset=DATASET, question=qa["question"], answer_type=ANSWER_TYPE,
                options=options, gold_index=gold, media_path=os.path.join(root, "images", filename),
                meta={"split": split, "image_id": image["image_id"], "question_type": qa.get("type")})
    if skipped:
        logger.warning("%s: skipped %d question(s) without distinct answer options", DATASET, skipped)
