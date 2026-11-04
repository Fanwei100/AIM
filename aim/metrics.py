"""Answer scoring shared by the debate engine, aggregation and evaluation.

Accuracy is the correctness of the final answer after the debate. Each benchmark is scored with its
standard metric:

* ``"mc"``   multiple choice (Visual7W, VCR, AudioMCQ, DCASE, Video-MME, IntentQA, NextQA):
             1 if the predicted option equals the gold option, else 0;
* ``"open"`` single-reference open answers (GQA, CLEVR, Clotho): normalised exact match;
* ``"vqa"``  ten human answers (VQA-v2, OKVQA): the official VQA accuracy
             min(1, #matching annotators / 3), averaged over the 10 leave-one-out subsets.

Scores lie in [0, 1]; accuracy is their mean. Wherever a binary outcome is needed
(router labels, best-combination labels) an answer counts as correct when its score
is at least :data:`CORRECT_THRESHOLD`.
"""
from __future__ import annotations

import re
from typing import Iterable, List, Optional, Sequence

CORRECT_THRESHOLD = 0.5

_ARTICLES = {"a", "an", "the"}
_NUMBER_WORDS = {
    "none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
    "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15", "sixteen": "16",
    "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
}
# Subset of the official VQA evaluation contractions.
_CONTRACTIONS = {
    "aint": "ain't", "arent": "aren't", "cant": "can't", "couldnt": "couldn't", "didnt": "didn't",
    "doesnt": "doesn't", "dont": "don't", "hadnt": "hadn't", "hasnt": "hasn't", "havent": "haven't",
    "isnt": "isn't", "itll": "it'll", "its": "it's", "shouldnt": "shouldn't", "thats": "that's",
    "theres": "there's", "theyre": "they're", "wasnt": "wasn't", "werent": "weren't", "whats": "what's",
    "wont": "won't", "wouldnt": "wouldn't", "youre": "you're",
}
_PUNCT = re.compile(r"[;/\[\]\"{}()=+\\_\-><@`,?!*#%^&$|~:]")
_PERIOD = re.compile(r"(?<!\d)\.(?!\d)")
_COMMA_DIGIT = re.compile(r"(\d)(,)(\d)")


def normalize_answer(text) -> str:
    """Lower-case, strip punctuation and articles, map number words to digits (VQA-eval style)."""
    s = "" if text is None else str(text).strip().lower()
    s = s.replace("\n", " ").replace("\t", " ")
    s = _COMMA_DIGIT.sub(r"\1\3", s)
    s = _PUNCT.sub(" ", s)
    s = _PERIOD.sub("", s)
    s = s.replace("'", "")
    words = []
    for w in s.split():
        w = _NUMBER_WORDS.get(w, w)
        if w in _ARTICLES:
            continue
        words.append(_CONTRACTIONS.get(w, w))
    return " ".join(words)


_LETTER = re.compile(r"^\(?\s*(?:option\s*)?([A-Za-z])\s*[\).:]?\s*$", re.IGNORECASE)
_LEADING_LETTER = re.compile(r"^\(?\s*(?:option\s*)?([A-Za-z])\s*[\).:]\s+(.+)$", re.IGNORECASE)


def option_index(pred, options: Sequence[str]) -> Optional[int]:
    """Map a predicted answer to an option index (letter "B", "(B)", "B) text", or the option text)."""
    if pred is None or not options:
        return None
    raw = str(pred).strip()
    m = _LETTER.match(raw)
    if m:
        idx = ord(m.group(1).upper()) - ord("A")
        return idx if 0 <= idx < len(options) else None
    m = _LEADING_LETTER.match(raw)
    if m:
        idx = ord(m.group(1).upper()) - ord("A")
        if 0 <= idx < len(options) and normalize_answer(m.group(2)) == normalize_answer(options[idx]):
            return idx
        raw = m.group(2)
    norm = normalize_answer(raw)
    norm_opts = [normalize_answer(o) for o in options]
    if norm in norm_opts:
        return norm_opts.index(norm)
    hits = [i for i, o in enumerate(norm_opts) if o and re.search(rf"\b{re.escape(o)}\b", norm)]
    return hits[0] if len(hits) == 1 else None


def score_multiple_choice(pred, options: Sequence[str], gold_index: int) -> float:
    idx = option_index(pred, options)
    return 1.0 if idx is not None and idx == int(gold_index) else 0.0


def score_exact(pred, answers: Iterable[str]) -> float:
    norm = normalize_answer(pred)
    return 1.0 if norm and norm in {normalize_answer(a) for a in answers} else 0.0


def vqa_accuracy(pred, human_answers: Sequence[str]) -> float:
    """Official VQA accuracy against (usually ten) human answers."""
    gts = [normalize_answer(a) for a in human_answers]
    if not gts:
        return 0.0
    p = normalize_answer(pred)
    if len(gts) == 1:
        return 1.0 if p == gts[0] else 0.0
    accs = []
    for i in range(len(gts)):
        others = gts[:i] + gts[i + 1:]
        accs.append(min(1.0, sum(1 for g in others if g == p) / 3.0))
    return sum(accs) / len(accs)


def score_answer(pred, instance: dict) -> float:
    """Score ``pred`` for an instance record with keys ``answer_type`` ("mc"|"open"|"vqa"),
    ``options``, ``gold_index`` and ``answers``."""
    kind = instance.get("answer_type")
    if kind == "mc":
        return score_multiple_choice(pred, instance.get("options") or [], instance.get("gold_index", -1))
    if kind == "vqa":
        return vqa_accuracy(pred, instance.get("answers") or [])
    if kind == "open":
        return score_exact(pred, instance.get("answers") or [])
    raise ValueError(f"Unknown answer_type {kind!r}")


def is_correct(score: float, threshold: float = CORRECT_THRESHOLD) -> bool:
    return score is not None and score == score and float(score) >= threshold


def accuracy(scores: List[float]) -> float:
    """Mean score in percent (NaN-free input expected)."""
    return 100.0 * sum(scores) / len(scores) if scores else float("nan")
