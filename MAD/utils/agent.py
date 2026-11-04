# Adapted from MAD (Liang et al., EMNLP 2024), https://github.com/Skytliang/Multi-Agents-Debate, licensed under GPL-3.0. Modified for AIM.
"""Debate agents of the MAD engine.

These classes keep the structure of MAD's ``Agent`` / ``DebatePlayer``: a meta prompt, a
memory of turns, ``add_event``, ``add_memory`` and ``ask``. They run on the provider backends
of :mod:`utils.llm` (Gemini 2.5 Flash by default, GPT-5.4-nano for the cross-backbone runs), with the
default decoding settings: temperature 0.0 and at most 512 output tokens.

Canonical import (the scripts run from inside ``MAD/``)::

    from utils.agent import DebatePlayer

API
---
``Agent(model_name, name, *, backend=None, api_key_index=0)``
    ``model_name`` is a key of ``aim.config.MODEL_PROVIDERS``. ``backend`` defaults to
    ``utils.llm.get_backend(model_name, api_key_index=api_key_index)``. That backend is cached,
    so agents with the same model and key share one client. A ``backend`` passed explicitly must
    serve ``model_name``.

``DebatePlayer(model_name, name, *, backend=None, api_key_index=0)``
    A player of the three-agent debate. ``name`` must be one of ``aim.config.DEBATE_ROLES``
    ("Affirmative", "Negative", "Judge").

``set_meta_prompt(text) -> None``
    Sets the agent's system / meta prompt. Every ``ask()`` sends it as the provider's system
    instruction (Gemini ``system_instruction``, OpenAI developer message). It is not stored in
    ``memory_lst``, and calling the method again replaces it.

``add_event(event, *attachments) -> Message``
    Appends a user turn to ``memory_lst`` and returns it. ``event`` is a str (one text part), a
    single part dict, or a list of part dicts. ``attachments`` are further part dicts appended
    after ``event`` in the given order. Valid parts::

        {"text": str}
        {"image": path}                            # the full image
        {"image_crop": (path, [x1, y1, x2, y2])}   # an image RoI, box normalised to [0, 1]
        {"audio": path}                            # the full recording or a cut segment
        {"video": path}                            # the full video or a spatio-temporal clip

    Example: ``player.add_event("The negative side proposes these regions: ...",
    {"image_crop": (img, box1)}, {"image_crop": (img, box2)})``. The structure and every crop
    box (normalised to [0, 1], x1 < x2, y1 < y2; ``utils.llm.validate_box``) are checked
    immediately: a ValueError leaves the memory unchanged, so the caller can drop an invalid
    region proposed by an agent and add the event again. File existence and modality support
    are checked when ``ask()`` sends the request.

``add_memory(response) -> Message``
    Appends the agent's own previous answer as an assistant turn (text only), as in MAD's
    monologue memory. A str is stored verbatim. A dict ``{"text": str}`` stores that text.
    Any other dict, e.g. the parsed JSON returned by ``ask()``, is stored as
    ``json.dumps(response, ensure_ascii=False)``. An ``LLMResponse`` stores its text. Media an
    agent wants to show must be attached to a later user turn with ``add_event``, because
    assistant turns are text-only for every provider.

``ask() -> (dict, tokens)``
    Sends the meta prompt and ``memory_lst`` to the backend. It returns ``parse_reply(reply)``:
    the first top-level JSON object of the reply (parsed with
    ``aim.phase1_schema.extract_json_object``, which also handles ```json fences and
    surrounding prose), or ``{"text": <raw reply>}`` when the reply contains none. A reply whose
    JSON object is malformed or cut off at the 512-token cap also gives ``{"text": <raw reply>}``,
    never an object nested inside it. An empty or blocked reply gives ``{"text": ""}``. The
    second value is the call's token dict with keys ``prompt_tokens``, ``completion_tokens``,
    ``thoughts_tokens`` and ``total_tokens``. As in MAD, ``ask()`` does not modify the memory:
    call ``add_memory`` to record the answer.

    Exceptions (the memory and the token totals are unchanged): ``utils.llm.LLMCallError`` for
    a failed request (non-retryable, or retries exhausted); ``FileNotFoundError`` for a missing
    media file; ``ValueError`` for an unsupported media file type or a memory with nothing to
    send; ``utils.llm.UnsupportedModalityError`` (a ValueError) for audio or video sent to a
    text+image model. ``Creds.LLMCreds.MissingCredentialsError`` is raised earlier, when the
    agent is created without a configured API key.

Attributes
    ``name``, ``model_name``, ``backend``, ``meta_prompt`` (str or None), ``memory_lst`` (list
    of Message dicts, JSON-serialisable), ``tokens`` (this agent's token totals over all
    ``ask()`` calls), ``n_calls``, ``last_text`` (raw text of the last
    reply), ``last_finish_reason`` (provider finish reason of the last reply, e.g. Gemini
    "MAX_TOKENS" or OpenAI "length" when the reply was truncated at the 512-token cap).
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from aim.config import DEBATE_ROLES
from aim.phase1_schema import extract_json_object
from utils.llm import Backend, LLMResponse, Message, Part, add_tokens, empty_tokens, get_backend, validate_messages

logger = logging.getLogger(__name__)

__all__ = ["Agent", "DebatePlayer", "parse_reply"]

Event = Union[str, Part, Sequence[Part]]

#: Code fences removed before parsing (the same pattern as ``aim.phase1_schema``).
_FENCE = re.compile(r"```(?:json)?", re.IGNORECASE)


def _object_end(text: str, start: int) -> Optional[int]:
    """Index just after the brace that closes the ``{`` at ``start`` (braces inside JSON strings
    do not count), or None when the object is never closed, e.g. a reply cut at the token cap."""
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


def _first_top_level_object(text: str) -> Optional[Dict[str, Any]]:
    """The first JSON object of ``text`` that starts at a top-level ``{``.

    A ``{`` whose object is malformed but closed (e.g. ``{maybe}`` in prose) is skipped with
    everything inside it. An object that is never closed ends the search, because every later
    ``{`` is nested inside it.
    """
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start >= 0:
        try:
            obj, _ = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            end = _object_end(text, start)
            if end is None:
                return None
            start = text.find("{", end)
            continue
        return obj
    return None


def parse_reply(text: str) -> Dict[str, Any]:
    """Parse an agent reply into its first top-level JSON object, or ``{"text": text}``.

    The reply is parsed with ``aim.phase1_schema.extract_json_object``, which
    handles ```json fences and surrounding prose. That function returns the first ``{`` that
    decodes, which can be an object nested inside a malformed or truncated outer object, e.g.
    the ``"graph"`` or a region ``{"box": ...}`` of a reply cut off at the 512-token cap. Such a
    fragment is not the agent's answer, so only an object that starts at a top-level ``{`` is
    accepted. Otherwise the reply is returned unparsed as ``{"text": text}``.
    """
    if extract_json_object(text) is None:
        return {"text": text}
    obj = _first_top_level_object(_FENCE.sub("", text))
    return obj if obj is not None else {"text": text}


def _normalise_part(part: Any) -> Any:
    """Copy a part dict with paths as str and box coordinates as floats (JSON-serialisable)."""
    if not isinstance(part, dict):
        return part   # rejected by validate_messages
    part = dict(part)
    if len(part) == 1:
        (kind, value), = part.items()
        if kind in ("image", "audio", "video") and isinstance(value, os.PathLike):
            part[kind] = os.fspath(value)
        elif kind == "image_crop" and isinstance(value, (list, tuple)) and len(value) == 2:
            path, box = value
            try:
                box = [float(v) for v in box]
            except (TypeError, ValueError):
                pass       # rejected with a clear message when the request is built
            part[kind] = (os.fspath(path) if isinstance(path, os.PathLike) else path, box)
    return part


def _as_parts(event: Event) -> List[Part]:
    if isinstance(event, str):
        return [{"text": event}]
    if isinstance(event, dict):
        return [_normalise_part(event)]
    if isinstance(event, (list, tuple)):
        return [_normalise_part(part) for part in event]
    raise TypeError(f"An event must be a str, a part dict or a list of part dicts; got {type(event).__name__}")


def _memory_text(memory: Any) -> str:
    if isinstance(memory, LLMResponse):
        return memory.text
    if isinstance(memory, str):
        return memory
    if isinstance(memory, dict):
        if set(memory) == {"text"} and isinstance(memory["text"], str):
            return memory["text"]
        return json.dumps(memory, ensure_ascii=False)
    if isinstance(memory, (int, float)) and not isinstance(memory, bool):
        return str(memory)
    raise TypeError(f"add_memory expects a str, a dict or an LLMResponse; got {type(memory).__name__}")


class Agent:
    """An LLM agent with a meta prompt and a multimodal conversation memory (MAD structure)."""

    def __init__(self, model_name: str, name: str, *, backend: Optional[Backend] = None,
                 api_key_index: int = 0) -> None:
        """Create an agent.

        Args:
            model_name: model key of ``aim.config.MODEL_PROVIDERS`` (e.g. "gemini-2.5-flash").
            name: name of this agent (e.g. "Affirmative").
            backend: backend to use; by default the cached ``get_backend(model_name, ...)``.
            api_key_index: which of the comma-separated ``GOOGLE_API_KEYS`` to use (Gemini).
        """
        if backend is None:
            backend = get_backend(model_name, api_key_index=api_key_index)
        elif getattr(backend, "model", model_name) != model_name:
            raise ValueError(f"backend serves {backend.model!r}, not {model_name!r}")
        self.model_name = model_name
        self.name = name
        self.backend = backend
        self.meta_prompt: Optional[str] = None
        self.memory_lst: List[Message] = []
        self.tokens: Dict[str, int] = empty_tokens()
        self.n_calls = 0
        self.last_text: Optional[str] = None
        self.last_finish_reason: Optional[str] = None

    def set_meta_prompt(self, meta_prompt: str) -> None:
        """Set the meta prompt, sent as the system instruction of every request.

        Args:
            meta_prompt: the meta prompt.
        """
        if not isinstance(meta_prompt, str):
            raise TypeError("The meta prompt must be a str")
        self.meta_prompt = meta_prompt or None

    def add_event(self, event: Event, *attachments: Part) -> Message:
        """Add a new event (a user turn) to the memory.

        Args:
            event: text, a part dict or a list of part dicts.
            attachments: further part dicts (images, crops, audio, video), appended in order.

        Raises:
            ValueError: a malformed part or crop box; the memory is left unchanged.
        """
        parts = _as_parts(event) + [_normalise_part(a) for a in attachments]
        message: Message = {"role": "user", "parts": parts}
        validate_messages([message])
        self.memory_lst.append(message)
        logger.debug("%s <- %s", self.name, parts)
        return message

    def add_memory(self, memory: Any) -> Message:
        """Add the agent's own answer of the last round (a monologue) to the memory.

        Args:
            memory: the answer as a str, a parsed dict, or an ``LLMResponse``.
        """
        text = _memory_text(memory)
        message: Message = {"role": "assistant", "parts": [{"text": text}]}
        self.memory_lst.append(message)
        logger.debug("----- %s -----\n%s", self.name, text)
        return message

    def ask(self) -> Tuple[Dict[str, Any], Dict[str, int]]:
        """Query the model with the meta prompt and the memory.

        Returns:
            :func:`parse_reply` of the reply (its first top-level JSON object, or
            ``{"text": raw_reply}``), and the call's token dict.

        Raises:
            utils.llm.LLMCallError: the request failed (non-retryable, or retries exhausted).
            FileNotFoundError: a media file of the memory does not exist.
            ValueError: an unsupported media file type, a memory with nothing to send (only
                empty text), or audio/video for a text+image model
                (``utils.llm.UnsupportedModalityError``).
        """
        if not self.memory_lst:
            raise RuntimeError(f"{self.name}: ask() needs at least one add_event() first")
        response = self.backend.generate(self.memory_lst, system=self.meta_prompt)
        self.n_calls += 1
        add_tokens(self.tokens, response.tokens)
        self.last_text = response.text
        self.last_finish_reason = getattr(self.backend, "last_finish_reason", None)
        return parse_reply(response.text), dict(response.tokens)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, model_name={self.model_name!r})"


class DebatePlayer(Agent):
    """A player in the debate: the Affirmative, Negative or Judge agent."""

    def __init__(self, model_name: str, name: str, *, backend: Optional[Backend] = None,
                 api_key_index: int = 0) -> None:
        """Create a player in the debate.

        Args:
            model_name: model key of ``aim.config.MODEL_PROVIDERS``.
            name: the role of this player, one of ``aim.config.DEBATE_ROLES``.
            backend: backend to use; by default the cached ``get_backend(model_name, ...)``.
            api_key_index: which of the comma-separated ``GOOGLE_API_KEYS`` to use (Gemini).
        """
        if name not in DEBATE_ROLES:
            raise ValueError(f"A debate player must be one of {DEBATE_ROLES}; got {name!r}")
        super().__init__(model_name, name, backend=backend, api_key_index=api_key_index)

    @property
    def role(self) -> str:
        """The debate role ("Affirmative", "Negative" or "Judge")."""
        return self.name
