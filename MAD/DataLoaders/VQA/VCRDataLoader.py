"""VCR loader — VQA evaluation benchmark, Q->A task.

VCR [Zellers et al., CVPR 2019] evaluates visual commonsense reasoning over movie scenes. The
question-answering task (Q->A) of the validation split is used (the test labels are not public): four
answer choices, one correct (``answer_type="mc"``).

Only the question, the four answer choices, the answer label, the detected object classes and the image
file are read. The rationale fields (``rationale_orig``, ``rationale_choices``, ``rationale_label``, ...)
belong to the separate QA->R task, justify the correct answer, and are never read, so they cannot reach
any prompt or record.

Text rendering follows R2C (Zellers et al., 2019): questions and answers reference detected objects by
index lists; the detections referenced by the question or by any of the four answer choices ("everyone"
refers to all people; if nothing is referenced, all people) are renumbered from 1 in detection order;
people become gender-neutral names and other objects their class name. Several references in one list
are joined with "and".

Official files (``$AIM_DATA_ROOT/VQA/VCR``)::

    vcr1annots/val.jsonl     {"annot_id", "img_fn", "objects", "question", "answer_choices", "answer_label", ...}
                             (``val.jsonl`` directly in the dataset folder is accepted as well)
    vcr1images/<img_fn>
"""
from __future__ import annotations

import os
import re
from typing import Dict, Iterator, List, Sequence

from ..DataUtil import iter_jsonl, make_instance, require_file

DATASET = "VCR"
SPLIT = "val"
ANSWER_TYPE = "mc"
ANNOTATIONS_FILE = os.path.join("vcr1annots", "val.jsonl")

#: Gender-neutral names of R2C (its list repeats "Peyton"; the duplicate is dropped so names stay unique).
GENDER_NEUTRAL_NAMES = ("Casey", "Riley", "Jessie", "Jackie", "Avery", "Jaime", "Peyton", "Kerry", "Jody",
                        "Kendall", "Skyler", "Frankie", "Pat", "Quinn")


def referenced_detections(question: Sequence, answer_choices: Sequence[Sequence], objects: Sequence[str]) -> List[int]:
    """Indices of the detections referenced by the question or any answer choice (R2C, Q->A mode)."""
    used = [False] * len(objects)
    people = [obj == "person" for obj in objects]
    for sentence in [question, *answer_choices]:
        for token in sentence:
            if isinstance(token, list):
                for tag in token:
                    if isinstance(tag, int) and 0 <= tag < len(objects):
                        used[tag] = True
            elif isinstance(token, str) and token.lower() in ("everyone", "everyones"):
                used = [u or p for u, p in zip(used, people)]
    if not any(used):
        used = list(people)
    return [i for i, flag in enumerate(used) if flag]


def detection_names(question: Sequence, answer_choices: Sequence[Sequence], objects: Sequence[str]) -> Dict[int, str]:
    """Display name of every referenced detection (index 0 is the whole image in R2C, so numbering starts at 1)."""
    names = {}
    for new_index, tag in enumerate(referenced_detections(question, answer_choices, objects), start=1):
        obj = objects[tag]
        names[tag] = GENDER_NEUTRAL_NAMES[new_index % len(GENDER_NEUTRAL_NAMES)] if obj == "person" else obj
    return names


def _join_references(refs: List[str]) -> str:
    if len(refs) <= 1:
        return "".join(refs)
    return ", ".join(refs[:-1]) + " and " + refs[-1]


def detokenize(text: str) -> str:
    """Undo VCR's whitespace tokenisation ("Riley 's hat ?" -> "Riley's hat?")."""
    text = re.sub(r"\s+([?.!,;:%)\]}])", r"\1", text)
    text = re.sub(r"([(\[{$])\s+", r"\1", text)
    text = re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", text, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", text).strip()


def render(tokens: Sequence, names: Dict[int, str]) -> str:
    """Render a tokenised VCR sentence with detection references replaced by names."""
    words = []
    for token in tokens:
        if isinstance(token, list):
            words.append(_join_references([names.get(t, "someone") for t in token if isinstance(t, int)]))
        else:
            words.append(str(token))
    return detokenize(" ".join(w for w in words if w))


def iter_instances(root: str) -> Iterator[dict]:
    """Yield the VCR val Q->A questions as Instance records."""
    path = require_file([os.path.join(root, ANNOTATIONS_FILE), os.path.join(root, "val.jsonl")],
                        DATASET, "annotation file")
    for item in iter_jsonl(path):
        question, choices, objects = item["question"], item["answer_choices"], item["objects"]
        names = detection_names(question, choices, objects)
        yield make_instance(
            instance_id=str(item["annot_id"]), dataset=DATASET, question=render(question, names),
            answer_type=ANSWER_TYPE, options=[render(choice, names) for choice in choices],
            gold_index=int(item["answer_label"]), media_path=os.path.join(root, "vcr1images", item["img_fn"]),
            meta={"split": SPLIT, "movie": item.get("movie"), "img_id": item.get("img_id"),
                  "question_number": item.get("question_number")})
