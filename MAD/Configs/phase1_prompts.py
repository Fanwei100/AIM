"""Prompts of the Phase-1 structured baseline agent.

Two prompt types are defined:

* ``"structured"`` (the AIM prompt, default). The agent returns one JSON object with three
  components: (i) an initial chain-of-thought answer (``reasoning`` and ``answer``) with a
  self-reported ``confidence`` in [0, 1]; (ii) a ``self_critique`` that states the strongest
  reason why the answer could be wrong (``counter_argument``) and what additional information
  would confirm or refute it (``missing_evidence``); (iii) up to K = 3 task-dependent modality
  summaries under ``regions``: image regions with a box normalised to [0, 1] (VQA), audio
  segments with start and end timestamps (Audio-QA), or spatio-temporal video clips with a box
  and timestamps (Video-QA), each with a brief caption and a confidence score. The schema and
  its parser are :mod:`aim.phase1_schema`.
* ``"cot"`` (ablation that replaces the structured prompt). A standard chain-of-thought prompt
  whose JSON holds only ``reasoning`` and ``answer``. It shares the task line, the question
  block, the reasoning cap and the answer format with the structured prompt.

A prompt is built from four instance fields only: ``family``, ``question``, ``options`` and
``answer_type`` (:data:`PROMPT_FIELDS`). Gold answers, rationales, hints, lectures and the
instance metadata never enter a prompt. The media file is attached as a separate message part
by ``SingleRun.py``. The prompts do not mention routing or interaction modalities, because the
baseline agent only answers the question and reports its evidence.

Length budget (at most 512 output tokens): every free-text field has a word cap and numbers
have at most two decimals, so that even a response that fills every cap stays below the
output maximum.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from aim.config import FAMILIES, K_REGIONS

__all__ = [
    "PROMPT_TYPES", "ANSWER_TYPES", "PROMPT_FIELDS", "REASONING_MAX_WORDS", "CRITIQUE_MAX_WORDS",
    "CAPTION_MAX_WORDS", "SHORT_ANSWER_MAX_WORDS", "MAX_DECIMALS", "option_letter", "render_options",
    "system_prompt", "user_prompt", "build_prompt",
]

#: ``"structured"`` = the AIM prompt (default); ``"cot"`` = plain chain-of-thought ablation.
PROMPT_TYPES: Tuple[str, ...] = ("structured", "cot")
#: Answer types of the Instance contract: multiple choice, open answer, VQA ten-answer protocol.
ANSWER_TYPES: Tuple[str, ...] = ("mc", "open", "vqa")
#: The only instance fields a prompt may read.
PROMPT_FIELDS: Tuple[str, ...] = ("family", "question", "options", "answer_type")

#: Word caps of the free-text fields; they keep the JSON well inside the 512-token maximum.
REASONING_MAX_WORDS = 50
CRITIQUE_MAX_WORDS = 30       # counter_argument and missing_evidence, each
CAPTION_MAX_WORDS = 12
SHORT_ANSWER_MAX_WORDS = 3    # answer of an open or VQA question
MAX_DECIMALS = 2

_MEDIA_NOUN: Dict[str, str] = {"vqa": "an image", "audio": "an audio recording", "video": "a video"}

#: JSON template of one task-dependent modality summary, per family.
_REGION_TEMPLATE: Dict[str, str] = {
    "vqa": ('{{"box": [x1, y1, x2, y2], "caption": "<what the region shows, at most {cap} words>", '
            '"confidence": <0 to 1>}}'),
    "audio": ('{{"start": <seconds>, "end": <seconds>, '
              '"caption": "<what is heard in the segment, at most {cap} words>", "confidence": <0 to 1>}}'),
    "video": ('{{"box": [x1, y1, x2, y2], "start": <seconds>, "end": <seconds>, '
              '"caption": "<what happens in the clip, at most {cap} words>", "confidence": <0 to 1>}}'),
}

#: How the summaries are chosen and how their coordinates are written, per family.
_REGION_RULE: Dict[str, str] = {
    "vqa": ('"regions" lists up to {k} image regions that are the most decisive evidence for answering, '
            'most decisive first. "box" holds the left, top, right and bottom edges of a region as '
            'fractions (0 to 1) of the image width and height.'),
    "audio": ('"regions" lists up to {k} segments of the recording that are the most decisive evidence '
              'for answering, most decisive first. "start" and "end" are times in seconds from the '
              'beginning of the recording.'),
    "video": ('"regions" lists up to {k} clips of the video that are the most decisive evidence for '
              'answering, most decisive first. "box" holds the left, top, right and bottom edges of the '
              'decisive area as fractions (0 to 1) of the frame width and height; "start" and "end" are '
              'times in seconds from the beginning of the video.'),
}


def option_letter(index: int) -> str:
    """Letter of the option at ``index`` (0 -> "A")."""
    if not 0 <= index < 26:
        raise ValueError(f"option index {index} outside A-Z")
    return chr(ord("A") + index)


def render_options(options: Sequence[str]) -> str:
    """Render options as ``A) text`` lines, in their given order."""
    return "\n".join(f"{option_letter(i)}) {str(text).strip()}" for i, text in enumerate(options))


def _check(family: str, answer_type: str, prompt: str) -> None:
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}; expected one of {FAMILIES}")
    if answer_type not in ANSWER_TYPES:
        raise ValueError(f"Unknown answer type {answer_type!r}; expected one of {ANSWER_TYPES}")
    if prompt not in PROMPT_TYPES:
        raise ValueError(f"Unknown prompt type {prompt!r}; expected one of {PROMPT_TYPES}")


def _answer_spec(answer_type: str) -> str:
    if answer_type == "mc":
        return "the letter of the chosen option"
    return f"a single word or a short phrase of at most {SHORT_ANSWER_MAX_WORDS} words"


def _question_block(question: str, options: Optional[Sequence[str]], answer_type: str) -> str:
    question = str(question or "").strip()
    if not question:
        raise ValueError("The question is empty")
    if answer_type == "mc":
        if not options:
            raise ValueError("A multiple-choice question needs its options")
        return f"Question: {question}\nOptions:\n{render_options(options)}"
    if options:
        raise ValueError(f"Options are only shown for multiple-choice questions, not {answer_type!r}")
    return f"Question: {question}"


def _structured_format(family: str, answer_type: str) -> str:
    region = _REGION_TEMPLATE[family].format(cap=CAPTION_MAX_WORDS)
    return (
        "{"
        f'"reasoning": "<your step-by-step chain of thought, at most {REASONING_MAX_WORDS} words>",\n'
        f' "answer": "<the answer your reasoning leads to: {_answer_spec(answer_type)}>",\n'
        ' "confidence": <your confidence that the answer is correct, from 0 to 1>,\n'
        ' "self_critique": {"counter_argument": "<the strongest reason why the answer could be wrong, '
        f'at most {CRITIQUE_MAX_WORDS} words>",\n'
        '                   "missing_evidence": "<what additional information would confirm or refute '
        f'the answer, at most {CRITIQUE_MAX_WORDS} words>"}},\n'
        f' "regions": [{region}]}}'
    )


def _cot_format(answer_type: str) -> str:
    return (
        "{"
        f'"reasoning": "<your step-by-step chain of thought, at most {REASONING_MAX_WORDS} words>",\n'
        f' "answer": "<the answer your reasoning leads to: {_answer_spec(answer_type)}>"}}'
    )


def system_prompt(family: str) -> str:
    """System instruction of the baseline agent (identical for both prompt types)."""
    if family not in FAMILIES:
        raise ValueError(f"Unknown family {family!r}; expected one of {FAMILIES}")
    return f"You answer questions about {_MEDIA_NOUN[family]}. Reply with a single JSON object and nothing else."


def user_prompt(family: str, question: str, options: Optional[Sequence[str]], answer_type: str,
                prompt: str = "structured") -> str:
    """Text part of the user turn; the media part precedes it in the same turn (``SingleRun.py``)."""
    _check(family, answer_type, prompt)
    media = _MEDIA_NOUN[family].split(" ", 1)[1]
    lines = [f"Answer the question about the {media}.", "", _question_block(question, options, answer_type), ""]
    if prompt == "structured":
        lines += [
            "Reply with one JSON object in exactly this format:",
            _structured_format(family, answer_type),
            _REGION_RULE[family].format(k=K_REGIONS) + ' A region\'s "confidence" is how sure you are '
            "that it contains this evidence.",
            f"Write every number with at most {MAX_DECIMALS} decimals. Output only the JSON object, "
            "without markdown.",
        ]
    else:
        lines += [
            "Think step by step, then reply with one JSON object in exactly this format:",
            _cot_format(answer_type),
            "Output only the JSON object, without markdown.",
        ]
    return "\n".join(lines)


def build_prompt(instance: Mapping[str, Any], prompt: str = "structured") -> Tuple[str, str]:
    """Return ``(system instruction, user text)`` for an Instance record (``DataLoaders.registry``).

    Reads only :data:`PROMPT_FIELDS`; every other field (gold answers, gold index, media paths,
    meta) is ignored, so no ground truth can reach the LLM.
    """
    family = instance["family"]
    return system_prompt(family), user_prompt(family, instance["question"], instance.get("options"),
                                              instance["answer_type"], prompt)
