# Adapted from MAD (Liang et al., EMNLP 2024), https://github.com/Skytliang/Multi-Agents-Debate, licensed under GPL-3.0. Modified for AIM.
"""The multi-agent debate protocol shared by AIM and every fixed-combination baseline.

Three agents (``utils.agent.DebatePlayer``): an affirmative debater, a negative debater and a judge.

* All three receive the question, the options (multiple choice, shown as ``A) ...``) and the full
  original media (image, audio or video) in their first message.
* The affirmative's opening answer is the instance's structured baseline answer (the Phase-1 record
  written by ``SingleRun.py``). If that answer is empty, the affirmative is asked to propose its own.
* Round 1: the affirmative states and defends the opening answer, the negative critiques it, and the
  judge evaluates both sides. Rounds 2..5: the affirmative replies to the negative, the negative
  replies, and the judge evaluates. At most ``aim.config.MAX_ROUNDS`` (5) rounds, 3 calls per round.
* After every judge turn the debate stops if the judge concluded (``"concluded": true``) with a valid
  answer (an existing option for multiple choice, a non-empty answer otherwise). In round 5 the judge
  receives the final-round prompt and must answer. The judge's answer is scored with
  ``aim.metrics.score_answer``.

Interaction payloads. Debaters reply with JSON; only the answer and the payloads of the combination's
active modalities are passed on to the other agents (anything else in a reply is dropped):

* ``T`` -> ``"reasoning"``: a natural-language rationale;
* ``G`` -> ``"graph"``: VQA ``{"objects": [{"id", "name", "attributes"}], "relationships": [{"subject",
  "predicate", "object"}]}``; Audio-QA / Video-QA ``{"events": [{"id", "description", "attributes"}],
  "relationships": [{"source", "target", "relation"}]}``. Graphs are pruned to the limits stated in the
  prompts (``Configs.templates``), and relationships must link listed ids;
* ``X`` -> ``"regions"`` (at most 3): VQA ``{"box": [x1, y1, x2, y2]}`` normalised to [0, 1], attached
  as image crops ``{"image_crop": (image, box)}``; Audio-QA ``{"start", "end"}``, attached as audio
  segments cut from the recording; Video-QA ``{"box", "start", "end"}``, attached as spatio-temporal
  clips. Segments and clips are compressed in time by ``r = aim.config.compression_ratio(dataset)``
  (``utils.media``). Regions are normalised with ``aim.phase1_schema.normalise_output``; a region that
  cannot be cut is dropped with a warning.

Attachments go to the next messages: the affirmative's evidence of round k is attached to the
negative's and the judge's messages of round k; the negative's evidence of round k to the judge's
message of round k and the affirmative's message of round k + 1.

Tokens are summed over every call of the debate, with a per-agent breakdown. The record returned by
:meth:`Debate.run` is the debate record of ``Debate.py`` (instance fields, combination, final answer,
score, rounds, tokens, transcript); paths in it are relative to ``$AIM_DATA_ROOT`` or start with
``outputs/``.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from aim.config import DEBATE_ROLES, DEFAULT_MODEL, MAX_ROUNDS, X_MODALITY, compression_ratio
from aim.metrics import option_index, score_answer
from aim.modalities import canonical, uses
from aim.phase1_schema import normalise_output
from Configs import templates
from Configs.templates import (FAMILY_VOCAB, MAX_GRAPH_EDGES, MAX_GRAPH_NODES, MAX_NODE_ATTRIBUTES,
                               NO_OPENING_ANSWER, attachment_note, fill)
from utils import media
from utils.agent import DebatePlayer
from utils.llm import data_root, empty_tokens, sum_tokens, validate_box

logger = logging.getLogger(__name__)

__all__ = ["Debate", "Evidence", "DEFAULT_OUTPUT_ROOT", "error_record", "normalise_graph", "normalise_regions",
           "portable_instance", "portable_path", "reply_answer", "scrub_paths"]

AFFIRMATIVE, NEGATIVE, JUDGE = DEBATE_ROLES
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs"

#: ``player_factory(model_name, role) -> DebatePlayer``; tests inject scripted backends through it.
PlayerFactory = Callable[[str, str], DebatePlayer]

#: Payload fields of one region per family.
REGION_FIELDS: Dict[str, tuple] = {"vqa": ("box",), "audio": ("start", "end"), "video": ("box", "start", "end")}
#: Graph schema per family: node list key, node label key, relationship keys (from, relation, to).
GRAPH_SCHEMA: Dict[str, tuple] = {
    "vqa": ("objects", "name", ("subject", "predicate", "object")),
    "audio": ("events", "description", ("source", "relation", "target")),
    "video": ("events", "description", ("source", "relation", "target")),
}

_ANSWER_FIELD = re.compile(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"')


# ---------------------------------------------------------------------------
# Reply parsing and payload normalisation
# ---------------------------------------------------------------------------
def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def reply_answer(reply: Mapping[str, Any]) -> str:
    """The ``"answer"`` of a parsed reply. For a reply without a decodable JSON object (``{"text": raw}``,
    e.g. an object cut off at the output cap) the ``"answer"`` field is recovered from the raw text."""
    if "answer" in reply:
        return _text(reply["answer"])
    raw = reply.get("text")
    if isinstance(raw, str):
        match = _ANSWER_FIELD.search(raw)
        if match:
            try:
                return str(json.loads(f'"{match.group(1)}"')).strip()
            except ValueError:
                return match.group(1).strip()
    return ""


def concluded_flag(value: Any) -> bool:
    """The judge's ``"concluded"`` flag (JSON true, or "true"/"yes"/1)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 1
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    return False


def normalise_graph(raw: Any, family: str) -> Dict[str, list]:
    """Coerce a graph payload into the family's schema and prune it to the prompt limits.

    Nodes need a label; ids are strings (missing ids become ``o1``/``e1``...); duplicates are dropped;
    at most ``MAX_GRAPH_NODES`` nodes with ``MAX_NODE_ATTRIBUTES`` attributes each and
    ``MAX_GRAPH_EDGES`` relationships whose two ends are listed nodes and whose relation is non-empty.
    """
    node_key, label_key, (from_key, rel_key, to_key) = GRAPH_SCHEMA[family]
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = None
    if not isinstance(raw, dict):
        raw = {}
    nodes: List[dict] = []
    ids = set()
    raw_nodes = raw.get(node_key)
    for i, node in enumerate(raw_nodes if isinstance(raw_nodes, list) else [], 1):
        if len(nodes) == MAX_GRAPH_NODES:
            break
        if isinstance(node, str):
            node = {label_key: node}
        if not isinstance(node, dict):
            continue
        label = _text(node.get(label_key, node.get("name", node.get("description", node.get("label")))))
        node_id = _text(node.get("id")) or f"{node_key[0]}{i}"
        if not label or node_id in ids:
            continue
        attributes = node.get("attributes", [])
        if not isinstance(attributes, list):
            attributes = [attributes]
        attributes = [a for a in (_text(x) for x in attributes) if a][:MAX_NODE_ATTRIBUTES]
        nodes.append({"id": node_id, label_key: label, "attributes": attributes})
        ids.add(node_id)
    edges: List[dict] = []
    raw_edges = raw.get("relationships")
    for edge in raw_edges if isinstance(raw_edges, list) else []:
        if len(edges) == MAX_GRAPH_EDGES:
            break
        if not isinstance(edge, dict):
            continue
        source, relation, target = _text(edge.get(from_key)), _text(edge.get(rel_key)), _text(edge.get(to_key))
        if source in ids and target in ids and relation:
            if family == "vqa":
                edges.append({"subject": source, "predicate": relation, "object": target})
            else:
                edges.append({"source": source, "target": target, "relation": relation})
    return {node_key: nodes, "relationships": edges}


def normalise_regions(raw: Any, family: str) -> List[dict]:
    """Coerce proposed regions with the shared region normaliser (normalised boxes, valid segments,
    at most K = 3) and keep only the payload fields of the family."""
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    out = []
    for region in normalise_output({"regions": raw}, family)["regions"]:
        item: Dict[str, Any] = {}
        if "box" in REGION_FIELDS[family]:
            item["box"] = [round(float(v), 4) for v in region["box"]]
        if "start" in REGION_FIELDS[family]:
            item["start"], item["end"] = round(region["start"], 3), round(region["end"], 3)
        out.append(item)
    return out


def _dump(message: Mapping[str, Any]) -> str:
    return json.dumps(message, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Portable paths (records never contain absolute machine paths)
# ---------------------------------------------------------------------------
def portable_path(path: Any, output_root: Any = DEFAULT_OUTPUT_ROOT) -> str:
    """``outputs/<path below the output root>``, else the path relative to ``$AIM_DATA_ROOT``, else the
    bare file name. Relative paths are returned unchanged."""
    if not os.path.isabs(os.fspath(path)):
        return Path(path).as_posix()
    real = Path(os.path.realpath(path))
    for root, prefix in ((output_root, "outputs/"), (data_root(), "")):
        try:
            return prefix + real.relative_to(os.path.realpath(root)).as_posix()
        except ValueError:
            continue
    return real.name


def portable_instance(instance: Mapping[str, Any], output_root: Any = DEFAULT_OUTPUT_ROOT) -> Dict[str, Any]:
    """A copy of an instance whose media paths are portable (see :func:`portable_path`)."""
    record = dict(instance)
    record["media"] = {kind: portable_path(path, output_root) for kind, path in (instance.get("media") or {}).items()}
    return record


def scrub_paths(text: str, output_root: Any = DEFAULT_OUTPUT_ROOT) -> str:
    """Replace machine-specific directories in a message (e.g. an error) by neutral names."""
    roots = {}
    for root, name in ((output_root, "outputs"), (data_root(), "$AIM_DATA_ROOT"), (REPO_ROOT, "<repo>"),
                       (Path.home(), "~")):
        for variant in {os.path.abspath(root), os.path.realpath(root)}:
            roots.setdefault(variant, name)
    for root in sorted(roots, key=len, reverse=True):
        if len(root) > 1:
            text = text.replace(root, roots[root])
    return text


# ---------------------------------------------------------------------------
# The debate
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Evidence:
    """One attachment derived from a proposed region."""

    part: Dict[str, Any]   # message part sent to the agents
    label: str             # e.g. "negative region 2" (announced in the message text)
    record: str            # portable description stored in the transcript


class Debate:
    """One debate on one instance with one interaction combination (see the module docstring)."""

    def __init__(self, instance: Mapping[str, Any], combination: str, opening_answer: Optional[str], *,
                 model: str = DEFAULT_MODEL, api_key_index: int = 0, output_root: Any = DEFAULT_OUTPUT_ROOT,
                 player_factory: Optional[PlayerFactory] = None) -> None:
        """Prepare the three players.

        Args:
            instance: an instance record of ``DataLoaders.registry.load_instances`` (gold fields are
                used only for scoring).
            combination: "T", "G", "X", "T+G", "T+X", "G+X" or "T+G+X" (legacy names accepted).
            opening_answer: the structured baseline answer; empty or None if there is none.
            model: model key of ``aim.config.MODEL_PROVIDERS``.
            api_key_index: which of the comma-separated ``GOOGLE_API_KEYS`` the players use.
            output_root: root of the outputs; clips are written to ``<output_root>/clips/<dataset>/``.
            player_factory: builds the players (default ``DebatePlayer(model, role, api_key_index=...)``).
        """
        self.instance = dict(instance)
        self.family: str = instance["family"]
        self.dataset: str = instance["dataset"]
        self.combination = canonical(combination)
        self.answer_type: str = instance["answer_type"]
        self.options: List[str] = list(instance.get("options") or [])
        self.model = model
        self.ratio = compression_ratio(self.dataset)
        self.output_root = Path(output_root)
        self.clip_dir = self.output_root / "clips" / self.dataset
        self.opening_answer = (opening_answer or "").strip()
        self.prompts = templates.build_prompts(self.family, self.combination, self.answer_type)
        kind = X_MODALITY[self.family]
        self.media_path = instance["media"][kind]
        self.media_part = {kind: self.media_path}
        if player_factory is None:
            def player_factory(model_name: str, role: str) -> DebatePlayer:
                return DebatePlayer(model_name, role, api_key_index=api_key_index)
        self.players: Dict[str, DebatePlayer] = {role: player_factory(model, role) for role in DEBATE_ROLES}
        for role, player in self.players.items():
            player.set_meta_prompt(self.prompts.meta[role])
        self.transcript: List[dict] = []
        self.rounds = 0
        self.judge_concluded_early = False
        self.final_answer = ""

    # -- protocol ------------------------------------------------------------------------------
    def run(self) -> Dict[str, Any]:
        """Run the debate and return its record."""
        started = time.perf_counter()
        affirmative, negative, judge = (self.players[role] for role in DEBATE_ROLES)
        header = self.prompts.render_header(self.instance["question"], self.options)
        negative_msg: Dict[str, Any] = {}
        negative_evidence: List[Evidence] = []
        for rnd in range(1, MAX_ROUNDS + 1):
            self.rounds = rnd
            if rnd == 1:
                text = fill(self.prompts.affirmative_open, opening_answer=self.opening_answer or NO_OPENING_ANSWER)
                reply = self._turn(affirmative, self._first_message(header, text), [])
            else:
                text = fill(self.prompts.affirmative_turn, round=rnd, opponent=_dump(negative_msg),
                            attachment_note=self._note(negative_evidence))
                reply = self._turn(affirmative, [{"text": text}], negative_evidence)
            affirmative_msg = self.payload(reply)
            affirmative_evidence = self.evidence(affirmative_msg, "affirmative")
            self._log(rnd, AFFIRMATIVE, reply, affirmative_evidence)

            text = fill(self.prompts.negative_turn, round=rnd, opponent=_dump(affirmative_msg),
                        attachment_note=self._note(affirmative_evidence))
            reply = self._turn(negative, self._message(rnd, header, text), affirmative_evidence)
            negative_msg = self.payload(reply)
            negative_evidence = self.evidence(negative_msg, "negative")
            self._log(rnd, NEGATIVE, reply, negative_evidence)

            final_round = rnd == MAX_ROUNDS
            both = affirmative_evidence + negative_evidence
            text = fill(self.prompts.judge_final if final_round else self.prompts.judge_turn, round=rnd,
                        affirmative=_dump(affirmative_msg), negative=_dump(negative_msg),
                        attachment_note=self._note(both))
            verdict = self._turn(judge, self._message(rnd, header, text), both)
            self._log(rnd, JUDGE, verdict, [])
            self.final_answer = self.judge_answer(verdict)
            if final_round:
                break
            if concluded_flag(verdict.get("concluded")) and self.valid_answer(self.final_answer):
                self.judge_concluded_early = True
                break
        return self.record(time.perf_counter() - started)

    def _first_message(self, header: str, text: str) -> List[Dict[str, Any]]:
        return [dict(self.media_part), {"text": header + "\n\n" + text}]

    def _message(self, rnd: int, header: str, text: str) -> List[Dict[str, Any]]:
        return self._first_message(header, text) if rnd == 1 else [{"text": text}]

    @staticmethod
    def _turn(player: DebatePlayer, parts: List[Dict[str, Any]], evidence: Sequence[Evidence]) -> Dict[str, Any]:
        player.add_event(parts + [item.part for item in evidence])
        reply, _ = player.ask()
        player.add_memory(reply)
        return reply

    def _note(self, evidence: Sequence[Evidence]) -> str:
        return attachment_note(self.family, [item.label for item in evidence], self.ratio)

    def _log(self, rnd: int, role: str, reply: Dict[str, Any], evidence: Sequence[Evidence]) -> None:
        self.transcript.append({"round": rnd, "agent": role, "message": reply,
                                "attachments": [item.record for item in evidence]})

    # -- payloads and evidence -------------------------------------------------------------------
    def payload(self, reply: Mapping[str, Any]) -> Dict[str, Any]:
        """The message passed on to the other agents: the answer plus the active modalities' payloads."""
        message: Dict[str, Any] = {"answer": reply_answer(reply)}
        if uses(self.combination, "T"):
            message["reasoning"] = _text(reply.get("reasoning"))
        if uses(self.combination, "G"):
            message["graph"] = normalise_graph(reply.get("graph"), self.family)
        if uses(self.combination, "X"):
            message["regions"] = normalise_regions(reply.get("regions"), self.family)
        return message

    def evidence(self, message: Mapping[str, Any], side: str) -> List[Evidence]:
        """Crops / segments / clips of the regions of ``message`` (interaction X only)."""
        if not uses(self.combination, "X"):
            return []
        unit = FAMILY_VOCAB[self.family]["unit"]
        items = []
        for i, region in enumerate(message.get("regions") or [], 1):
            label = f"{side} {unit} {i}"
            try:
                items.append(self._cut(region, label))
            except (media.MediaError, ValueError) as exc:
                logger.warning("%s/%s: %s dropped: %s", self.dataset, self.instance.get("id"), label,
                               scrub_paths(str(exc), self.output_root))
        return items

    def _cut(self, region: Mapping[str, Any], label: str) -> Evidence:
        if self.family == "vqa":
            box = [float(v) for v in validate_box(region["box"])]
            where = ",".join(f"{v:.4f}" for v in box)
            return Evidence({"image_crop": (self.media_path, box)}, label,
                            f"{portable_path(self.media_path, self.output_root)}#box={where}")
        if self.family == "audio":
            clip = media.clip_audio(self.media_path, region["start"], region["end"], self.ratio, self.clip_dir)
            return Evidence({"audio": clip}, label, portable_path(clip, self.output_root))
        clip = media.clip_video(self.media_path, region["box"], region["start"], region["end"], self.ratio,
                                self.clip_dir)
        return Evidence({"video": clip}, label, portable_path(clip, self.output_root))

    # -- answers -----------------------------------------------------------------------------------
    def valid_answer(self, answer: str) -> bool:
        """An existing option (multiple choice) or a non-empty answer (open / VQA answers)."""
        if self.answer_type == "mc":
            return option_index(answer, self.options) is not None
        return bool(answer.strip())

    @staticmethod
    def judge_answer(verdict: Mapping[str, Any]) -> str:
        """The judge's answer: its ``"answer"`` field, else the raw reply text."""
        answer = reply_answer(verdict)
        if not answer and "answer" not in verdict and isinstance(verdict.get("text"), str):
            answer = verdict["text"].strip()
        return answer

    # -- records -----------------------------------------------------------------------------------
    def tokens_by_agent(self) -> Dict[str, Dict[str, int]]:
        """Token totals of each agent over all of its calls."""
        return {role: dict(player.tokens) for role, player in self.players.items()}

    def record(self, latency_s: float) -> Dict[str, Any]:
        """The debate record (instance fields + outcome, tokens and transcript)."""
        by_agent = self.tokens_by_agent()
        record = portable_instance(self.instance, self.output_root)
        record.update({
            "model": self.model,
            "combination": self.combination,
            "compression_ratio": self.ratio,
            "final_answer": self.final_answer,
            "score": float(score_answer(self.final_answer, self.instance)),
            "rounds": self.rounds,
            "judge_concluded_early": self.judge_concluded_early,
            "tokens": sum_tokens(by_agent.values()),
            "tokens_by_agent": by_agent,
            "transcript": self.transcript,
            "latency_s": round(latency_s, 3),
        })
        return record


def error_record(instance: Mapping[str, Any], model: str, combination: str, exc: BaseException, *,
                 debate: Optional[Debate] = None, latency_s: float = 0.0,
                 output_root: Any = DEFAULT_OUTPUT_ROOT) -> Dict[str, Any]:
    """Record of a failed debate: the fields of :meth:`Debate.record` with ``final_answer`` and ``score``
    set to None, the partial tokens and transcript, and ``"error"`` (exception type and message)."""
    by_agent = debate.tokens_by_agent() if debate else {role: empty_tokens() for role in DEBATE_ROLES}
    try:
        combination = canonical(combination)
    except KeyError:
        pass
    record = portable_instance(instance, output_root)
    record.update({
        "model": model,
        "combination": combination,
        "compression_ratio": compression_ratio(instance["dataset"]),
        "final_answer": None,
        "score": None,
        "rounds": debate.rounds if debate else 0,
        "judge_concluded_early": False,
        "tokens": sum_tokens(by_agent.values()),
        "tokens_by_agent": by_agent,
        "transcript": debate.transcript if debate else [],
        "latency_s": round(latency_s, 3),
        "error": scrub_paths(f"{type(exc).__name__}: {exc}", output_root),
    })
    return record
