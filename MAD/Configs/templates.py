"""Debate prompts for every (task family, interaction combination, answer type).

Every prompt is generated from ONE base protocol text plus one snippet per interaction modality:

* the base text describes the shared debate protocol (affirmative, negative and judge agents, at most
  ``MAX_ROUNDS`` rounds, early stop when the judge concludes, forced final answer in the last round)
  and is specialised per task family only through a small vocabulary table (``FAMILY_VOCAB``: "image",
  "audio recording" or "video");
* the modality snippets (``T`` = natural-language reasoning, ``G`` = graph, ``X`` = regions cut from the
  original media) add one interaction channel each: a line in the channel list and a field in the JSON
  reply skeleton. The seven combinations are therefore identical except for these snippets.

The graph channel follows the blueprint-graph idea of BDoG (Zheng et al., ACM MM 2024) in our own
wording: a question-focused scene graph of objects, attributes and relationships for VQA, and an event
graph (``events`` with an id, a description and attributes; ``relationships`` linking two event ids with
a relation) for Audio-QA (sound events) and Video-QA (visible events or actions).

Placeholders are written ``##name##``. :func:`build_prompts` fills every static placeholder (family,
combination, answer type, limits) and checks that only the per-instance fields of
``DYNAMIC_FIELDS`` remain; :func:`fill` substitutes those in a single pass and fails on any missing
value, so no ``##...##`` placeholder can reach an agent. Gold answers never enter a prompt: the only
instance fields used are the question and the multiple-choice options (always shown as ``A) ...``).
"""
from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

from aim.config import DEBATE_ROLES, FAMILIES, K_REGIONS, MAX_ROUNDS
from aim.modalities import COMBINATIONS, MODALITIES, canonical, parts

__all__ = [
    "ANSWER_TYPES", "DYNAMIC_FIELDS", "FAMILY_VOCAB", "MAX_GRAPH_EDGES", "MAX_GRAPH_NODES",
    "MAX_JUDGE_REASON_WORDS", "MAX_NODE_ATTRIBUTES", "MAX_REASONING_WORDS", "NO_OPENING_ANSWER",
    "PromptSet", "attachment_note", "build_prompts", "fill", "format_options", "modality_snippets",
    "placeholders",
]

ANSWER_TYPES: Tuple[str, ...] = ("mc", "open", "vqa")

#: Limits stated in the prompts. The graph limits are also enforced when graphs are passed between
#: agents (the same graph pruning for every method), so a reply stays within the 512-token output cap.
MAX_REASONING_WORDS = 60
MAX_JUDGE_REASON_WORDS = 30
MAX_GRAPH_NODES = 6
MAX_NODE_ATTRIBUTES = 3
MAX_GRAPH_EDGES = 8

#: Per-instance fields filled by :func:`fill` when a debate runs.
DYNAMIC_FIELDS = frozenset({"question", "options", "opening_answer", "round", "opponent",
                            "affirmative", "negative", "attachment_note"})

_PLACEHOLDER = re.compile(r"##([A-Za-z0-9_]+)##")

# ---------------------------------------------------------------------------
# Family vocabulary (the only family-specific words of the base text)
# ---------------------------------------------------------------------------
FAMILY_VOCAB: Dict[str, Dict[str, str]] = {
    "vqa": {"a_media": "an image", "media_noun": "image",
            "the_media": "the image", "unit": "region"},
    "audio": {"a_media": "an audio recording", "media_noun": "audio recording",
              "the_media": "the recording", "unit": "segment"},
    "video": {"a_media": "a video", "media_noun": "video",
              "the_media": "the video", "unit": "clip"},
}

ANSWER_FORMAT: Dict[str, str] = {
    "mc": 'the letter of exactly one option, for example "A"',
    "open": "a short answer: one word, a number or a short phrase",
    "vqa": "a short answer: one word, a number or a short phrase",
}

# ---------------------------------------------------------------------------
# Base protocol text
# ---------------------------------------------------------------------------
_PROTOCOL = (
    "Three agents debate the answer to a question about ##a_media##: an affirmative debater, a "
    "negative debater and a judge. The debate lasts at most ##max_rounds## rounds. In every round the "
    "affirmative debater speaks first, the negative debater replies, and the judge evaluates both sides. "
    "The debate ends as soon as the judge reaches a conclusion; otherwise the judge gives the final answer "
    "in round ##max_rounds##. Every agent receives the question and the full ##media_noun##. Besides their "
    "answers, the debaters exchange:##channels##"
)

_ROLE: Dict[str, str] = {
    "Affirmative": (
        "You are the affirmative debater. Present the answer of your side and defend it against the "
        "negative debater's critique with evidence from ##the_media##. Change your answer only when the "
        "evidence clearly supports a different one."),
    "Negative": (
        "You are the negative debater. Critique the affirmative debater's answer: check it against "
        "##the_media##, point out errors and unsupported claims, and argue for the answer that the evidence "
        "supports best. Agree with the affirmative answer only when you find no flaw in it."),
    "Judge": (
        "You are the judge. After each round, weigh the answers and the evidence of both debaters against "
        "##the_media##. Set \"concluded\" to true only when the evidence clearly settles the answer, and give "
        "that answer. Otherwise set \"concluded\" to false and give the answer that is best supported so "
        "far. In the final round you must conclude with a final answer."),
}

_DEBATER_REPLY = ('Reply with one JSON object and nothing else, where "answer" is ##answer_format##:\n'
                  '{"answer": "<answer>"##fields##}')
_JUDGE_REPLY = ('Reply with one JSON object and nothing else, where "answer" is ##answer_format##:\n'
                '{"concluded": true or false, "answer": "<answer>", "reason": "<at most ##judge_words## words>"}')

_HEADER: Dict[str, str] = {
    "mc": "Question: ##question##\nOptions:\n##options##\nAnswer format: ##answer_format##.",
    "open": "Question: ##question##\nAnswer format: ##answer_format##.",
    "vqa": "Question: ##question##\nAnswer format: ##answer_format##.",
}

_REMINDER = "Reply with the JSON object only."
_AFFIRMATIVE_OPEN = (
    "Round 1 of ##max_rounds##. The opening answer of your side is: ##opening_answer##\n"
    "Present this answer and support it with evidence from ##the_media##. " + _REMINDER)
_AFFIRMATIVE_TURN = (
    "Round ##round## of ##max_rounds##. The negative debater replies:\n##opponent####attachment_note##\n"
    "Answer the critique: defend your answer, or revise it if the evidence supports another one. " + _REMINDER)
_NEGATIVE_TURN = (
    "Round ##round## of ##max_rounds##. The affirmative debater says:\n##opponent####attachment_note##\n"
    "Critique this answer and give the answer that the evidence supports best. " + _REMINDER)
_JUDGE_TURN = (
    "Round ##round## of ##max_rounds##.\nAffirmative debater:\n##affirmative##\nNegative debater:\n"
    "##negative####attachment_note##\nDecide whether the debate can be concluded. " + _REMINDER)
_JUDGE_FINAL = (
    "Round ##round## of ##max_rounds## (final round).\nAffirmative debater:\n##affirmative##\nNegative "
    "debater:\n##negative####attachment_note##\nThis is the final round: set \"concluded\" to true and give "
    "the final answer. " + _REMINDER)

#: Shown to the affirmative when the structured baseline produced no usable answer.
NO_OPENING_ANSWER = "(none: no baseline answer is available, so propose your own answer)"

# ---------------------------------------------------------------------------
# Interaction-modality snippets: (channel line, reply-skeleton field) per family
# ---------------------------------------------------------------------------
_EVENT_GRAPH_FIELD = (', "graph": {"events": [{"id": "e1", "description": "<event>", "attributes": '
                      '["<attribute>"]}], "relationships": [{"source": "e1", "target": "e2", '
                      '"relation": "<relation>"}]}')
_GRAPH_LIMITS = ("Use at most ##max_nodes## ##node_word## with at most ##max_attributes## attributes each "
                 "and at most ##max_edges## relationships. Build on the latest graphs of the debate: add "
                 "what the evidence supports and remove what it contradicts or what does not matter for "
                 "the question.")

_SNIPPETS: Dict[str, Dict[str, Tuple[str, str]]] = {
    "T": {
        family: ('- "reasoning": your rationale in plain language (at most ##reasoning_words## words).',
                 ', "reasoning": "<rationale>"')
        for family in FAMILIES
    },
    "G": {
        "vqa": ('- "graph": a scene graph of the image content that matters for the question. It lists the '
                'relevant "objects" (each with an "id", a "name" and a list of "attributes") and the '
                '"relationships" between them (each links a "subject" object id to an "object" object id '
                'through a "predicate"). ' + _GRAPH_LIMITS,
                ', "graph": {"objects": [{"id": "o1", "name": "<object>", "attributes": ["<attribute>"]}], '
                '"relationships": [{"subject": "o1", "predicate": "<relation>", "object": "o2"}]}'),
        "audio": ('- "graph": an event graph of the sound events that matter for the question. It lists the '
                  'relevant "events" (each with an "id", a "description" of the sound event and a list of '
                  '"attributes") and the "relationships" between them (each links a "source" event id to a '
                  '"target" event id through a "relation", such as an order in time or a cause). '
                  + _GRAPH_LIMITS, _EVENT_GRAPH_FIELD),
        "video": ('- "graph": an event graph of the visible events and actions that matter for the question. '
                  'It lists the relevant "events" (each with an "id", a "description" of the event or action '
                  'and a list of "attributes") and the "relationships" between them (each links a "source" '
                  'event id to a "target" event id through a "relation", such as an order in time or a '
                  'cause). ' + _GRAPH_LIMITS, _EVENT_GRAPH_FIELD),
    },
    "X": {
        "vqa": ('- "regions": up to ##k## image regions that contain the decisive evidence, each given as '
                '{"box": [x1, y1, x2, y2]} with coordinates normalised to [0, 1] by the image width and '
                'height (origin at the top-left corner). Each region is cropped from the original image and '
                'shown to the other agents.',
                ', "regions": [{"box": [x1, y1, x2, y2]}]'),
        "audio": ('- "regions": up to ##k## time segments of the recording that contain the decisive '
                  'evidence, each given as {"start": <seconds>, "end": <seconds>}. Each segment is cut from '
                  'the original recording and played to the other agents.',
                  ', "regions": [{"start": <seconds>, "end": <seconds>}]'),
        "video": ('- "regions": up to ##k## spatio-temporal clips that contain the decisive evidence, each '
                  'given as {"box": [x1, y1, x2, y2], "start": <seconds>, "end": <seconds>}, with the box '
                  'normalised to [0, 1] by the frame width and height (origin at the top-left corner). Each '
                  'clip is cut from the original video and shown to the other agents.',
                  ', "regions": [{"box": [x1, y1, x2, y2], "start": <seconds>, "end": <seconds>}]'),
    },
}


# ---------------------------------------------------------------------------
# Placeholder handling
# ---------------------------------------------------------------------------
def placeholders(text: str) -> set:
    """Names of the ``##name##`` placeholders left in ``text``."""
    return set(_PLACEHOLDER.findall(text))


def _substitute(template: str, values: Mapping[str, Any], *, partial: bool) -> str:
    """Single-pass substitution: inserted values are never scanned for placeholders again."""
    def repl(match: "re.Match[str]") -> str:
        name = match.group(1)
        if name in values:
            return str(values[name])
        if partial:
            return match.group(0)
        raise KeyError(f"No value for placeholder ##{name}##")

    return _PLACEHOLDER.sub(repl, template)


def fill(template: str, **values: Any) -> str:
    """Fill every ``##name##`` placeholder of ``template``; a placeholder without a value raises KeyError."""
    return _substitute(template, values, partial=False)


def _static_values(family: str, answer_type: str) -> Dict[str, Any]:
    vocab = FAMILY_VOCAB[family]
    return {**vocab, "max_rounds": MAX_ROUNDS, "answer_format": ANSWER_FORMAT[answer_type], "k": K_REGIONS,
            "reasoning_words": MAX_REASONING_WORDS, "judge_words": MAX_JUDGE_REASON_WORDS,
            "max_nodes": MAX_GRAPH_NODES, "max_attributes": MAX_NODE_ATTRIBUTES, "max_edges": MAX_GRAPH_EDGES,
            "node_word": "objects" if family == "vqa" else "events"}


def modality_snippets(family: str, modality: str) -> Tuple[str, str]:
    """The two texts that ``modality`` adds to every prompt set of ``family``, exactly as inserted:
    the channel line (with its leading newline) and the reply-skeleton field (with its leading comma)."""
    if modality not in MODALITIES:
        raise KeyError(f"Unknown modality {modality!r}; expected one of {MODALITIES}")
    channel, field = _SNIPPETS[modality][family]
    static = _static_values(family, "open")
    return "\n" + _substitute(channel, static, partial=False), _substitute(field, static, partial=False)


# ---------------------------------------------------------------------------
# Prompt sets
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PromptSet:
    """All prompts of one (family, combination, answer type).

    ``meta`` maps each role to its system prompt (no placeholders left). The event templates keep only
    per-instance placeholders: ``header`` (question, options), ``affirmative_open`` (opening_answer),
    ``affirmative_turn`` / ``negative_turn`` (round, opponent, attachment_note) and ``judge_turn`` /
    ``judge_final`` (round, affirmative, negative, attachment_note). The first message of every agent is
    the media part, then ``header`` + a blank line + its first event.
    """

    family: str
    combination: str
    answer_type: str
    meta: Mapping[str, str]
    header: str
    affirmative_open: str
    affirmative_turn: str
    negative_turn: str
    judge_turn: str
    judge_final: str

    def texts(self) -> Dict[str, str]:
        """Every prompt text, keyed by a stable name (meta prompts as ``meta:<role>``)."""
        out = {f"meta:{role}": text for role, text in self.meta.items()}
        for name in ("header", "affirmative_open", "affirmative_turn", "negative_turn", "judge_turn",
                     "judge_final"):
            out[name] = getattr(self, name)
        return out

    def render_header(self, question: str, options: Optional[Sequence[str]]) -> str:
        """The question block of every agent's first message; multiple-choice options as ``A) ...``."""
        if self.answer_type == "mc":
            if not options:
                raise ValueError("A multiple-choice instance needs its options")
            return fill(self.header, question=str(question).strip(), options=format_options(options))
        return fill(self.header, question=str(question).strip())


_EXPECTED_FIELDS: Dict[str, frozenset] = {
    "header": frozenset({"question", "options"}),
    "affirmative_open": frozenset({"opening_answer"}),
    "affirmative_turn": frozenset({"round", "opponent", "attachment_note"}),
    "negative_turn": frozenset({"round", "opponent", "attachment_note"}),
    "judge_turn": frozenset({"round", "affirmative", "negative", "attachment_note"}),
    "judge_final": frozenset({"round", "affirmative", "negative", "attachment_note"}),
}


@functools.lru_cache(maxsize=None)
def build_prompts(family: str, combination: str, answer_type: str) -> PromptSet:
    """Generate the prompt set of ``(family, combination, answer_type)`` from the base text and snippets.

    ``combination`` is written "T", "G+X", ... (legacy names such as "TextImage" are accepted). Raises KeyError for
    an unknown family, combination or answer type and ValueError if a template is inconsistent.
    """
    if family not in FAMILY_VOCAB:
        raise KeyError(f"Unknown family {family!r}; expected one of {FAMILIES}")
    if answer_type not in ANSWER_TYPES:
        raise KeyError(f"Unknown answer type {answer_type!r}; expected one of {ANSWER_TYPES}")
    combination = canonical(combination)
    active = [m for m in MODALITIES if m in parts(combination)]
    snippets = [modality_snippets(family, m) for m in active]
    static = dict(_static_values(family, answer_type),
                  channels="".join(channel for channel, _ in snippets),
                  fields="".join(field for _, field in snippets))
    protocol = _substitute(_PROTOCOL, static, partial=False)
    reply = {"Affirmative": _DEBATER_REPLY, "Negative": _DEBATER_REPLY, "Judge": _JUDGE_REPLY}
    meta = {role: _substitute(_ROLE[role], static, partial=False) + "\n\n" + protocol + "\n\n"
            + _substitute(reply[role], static, partial=False) for role in DEBATE_ROLES}
    events = {
        "header": _HEADER[answer_type], "affirmative_open": _AFFIRMATIVE_OPEN,
        "affirmative_turn": _AFFIRMATIVE_TURN, "negative_turn": _NEGATIVE_TURN,
        "judge_turn": _JUDGE_TURN, "judge_final": _JUDGE_FINAL,
    }
    events = {name: _substitute(text, static, partial=True) for name, text in events.items()}
    for role, text in meta.items():
        if placeholders(text):
            raise ValueError(f"Unfilled placeholders {sorted(placeholders(text))} in the {role} meta prompt")
    for name, text in events.items():
        left = placeholders(text)
        allowed = _EXPECTED_FIELDS[name] if name != "header" or answer_type == "mc" else {"question"}
        if left != set(allowed):
            raise ValueError(f"Template {name!r} has placeholders {sorted(left)}, expected {sorted(allowed)}")
    return PromptSet(family=family, combination=combination, answer_type=answer_type, meta=meta, **events)


# ---------------------------------------------------------------------------
# Per-instance rendering helpers
# ---------------------------------------------------------------------------
def format_options(options: Iterable[Any]) -> str:
    """Multiple-choice options as lines ``A) text``, ``B) text``, ..."""
    lines = []
    for i, option in enumerate(options):
        if i >= 26:
            raise ValueError("At most 26 options can be labelled with letters")
        lines.append(f"{chr(ord('A') + i)}) {str(option).strip()}")
    return "\n".join(lines)


def attachment_note(family: str, labels: Sequence[str], compression_ratio: float = 1.0) -> str:
    """The sentence announcing the media attached after a message, e.g. ``negative region 1``.

    Empty when nothing is attached. For audio/video evidence compressed by ``r > 1`` it says so.
    """
    if not labels:
        return ""
    note = "\nAttached after this message, in this order: " + ", ".join(labels) + "."
    if family in ("audio", "video") and compression_ratio > 1.0:
        unit = FAMILY_VOCAB[family]["unit"]
        note += f" The attached {unit}s are time-compressed (played {compression_ratio:g} times faster)."
    return note


def all_prompt_sets() -> Dict[Tuple[str, str, str], PromptSet]:
    """Every (family, combination, answer type) prompt set; used to validate the templates."""
    return {(f, c, a): build_prompts(f, c, a) for f in FAMILIES for c in COMBINATIONS for a in ANSWER_TYPES}
