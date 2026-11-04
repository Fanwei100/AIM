"""LLM provider backends of the MAD engine.

Every LLM call
of AIM goes through :func:`get_backend`. That covers the Phase-1 structured baseline agent and the affirmative, negative and judge agents of the debate.

Models (registry: :data:`aim.config.MODEL_PROVIDERS` / :data:`aim.config.MODEL_INPUT_MODALITIES`):

* ``gemini-2.5-flash`` (primary backbone, the default) through the official ``google-genai``
  SDK (``google.genai.Client``);
* ``gpt-5.4-nano`` through the ``openai`` SDK (Chat Completions). It accepts text
  and images only, so audio or video inputs raise :class:`UnsupportedModalityError`; this
  backbone is used on the four VQA benchmarks only.

Decoding: temperature 0.0 and at most 512 output
tokens. Gemini 2.5 Flash "thinking" is disabled (thinking budget 0), so the 512-token cap applies
to the visible answer. Gemini safety filters are set to ``BLOCK_NONE`` for the configurable harm
categories.

Message format (provider independent)::

    Message = {"role": "user" | "assistant",
               "parts": [{"text": str}
                         | {"image": path}                              # a full image
                         | {"image_crop": (path, [x1, y1, x2, y2])}     # an image RoI, box in [0, 1]
                         | {"audio": path}
                         | {"video": path}]}

Parts are sent in the given order. Assistant messages may contain text parts only. Crop boxes
must be normalised to [0, 1] with x1 < x2 and y1 < y2 (:func:`validate_box`). Relative
media paths are resolved against ``$AIM_DATA_ROOT`` (default ``<repo>/data``), then against the
repository root (for files under ``outputs/``). Absolute paths are used as given. Empty text
parts are not transmitted.

Usage (the scripts run from inside ``MAD/``)::

    from utils.llm import get_backend
    backend = get_backend()                       # gemini-2.5-flash, temperature 0.0, 512 tokens
    text, tokens = backend.generate(
        [{"role": "user", "parts": [{"image": "GQA/images/n123.jpg"}, {"text": "Question ..."}]}],
        system="You are ...")

``tokens`` always has the keys of :data:`TOKEN_KEYS`. ``completion_tokens`` counts the visible
answer and ``thoughts_tokens`` counts hidden thinking or reasoning tokens. ``total_tokens`` is
the provider's billed total, so ``prompt + completion + thoughts == total`` for both providers.

Errors: transient failures are retried with bounded exponential backoff. These are HTTP 408,
HTTP 429 (rate limit), HTTP 5xx, timeouts and connection errors. Every other error is raised
at once as :class:`LLMCallError`; 400/401/403/404 are never retried. Blocked or empty responses
are not errors: they return ``LLMResponse("", tokens)``, and the reason is logged. Before any
request is sent, malformed messages or crop boxes and unsupported media file types raise
ValueError, missing media files raise FileNotFoundError, and audio or video for a text+image
model raise :class:`UnsupportedModalityError` (a ValueError). :func:`get_backend` raises
``Creds.LLMCreds.MissingCredentialsError`` when the API key is not configured.
"""
from __future__ import annotations

import base64
import functools
import importlib
import io
import logging
import math
import os
import random
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple, TypedDict

from aim.config import (CROSS_BACKBONE_MODEL, DEFAULT_MODEL, GEMINI_THINKING_BUDGET, MAX_OUTPUT_TOKENS,
                        MODEL_INPUT_MODALITIES, MODEL_PROVIDERS, TEMPERATURE)
from Creds.LLMCreds import REPO_ROOT, google_api_key, load_env, openai_api_key

logger = logging.getLogger(__name__)

__all__ = [
    "TOKEN_KEYS", "LLMResponse", "Message", "Backend", "GeminiBackend", "OpenAIBackend", "get_backend",
    "UnsupportedModalityError", "LLMCallError", "empty_tokens", "add_tokens", "sum_tokens",
    "validate_messages", "message_modalities", "supports_modality", "ensure_modalities_supported",
    "data_root", "resolve_media_path", "media_mime_type", "image_payload", "validate_box", "box_to_pixels",
    "render_crop", "crop_payload", "is_transient_error",
]

# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------
TOKEN_KEYS: Tuple[str, ...] = ("prompt_tokens", "completion_tokens", "thoughts_tokens", "total_tokens")

Part = Dict[str, Any]


class Message(TypedDict):
    """One conversation turn: ``role`` is "user" or "assistant", ``parts`` a list of part dicts."""

    role: str
    parts: List[Part]


class LLMResponse(NamedTuple):
    """Answer text ("" if the response was empty or blocked) and the call's token counts."""

    text: str
    tokens: Dict[str, int]


class UnsupportedModalityError(ValueError):
    """The model cannot take an input modality, e.g. audio or video for gpt-5.4-nano."""


class LLMCallError(RuntimeError):
    """An LLM request failed: a non-retryable error, or a transient one after all retries."""

    def __init__(self, message: str, *, status: Optional[int] = None, retryable: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable


def empty_tokens() -> Dict[str, int]:
    """A token dict with every key of :data:`TOKEN_KEYS` set to 0."""
    return {key: 0 for key in TOKEN_KEYS}


def add_tokens(total: Dict[str, int], delta: Dict[str, int]) -> Dict[str, int]:
    """Add ``delta`` to ``total`` in place (keys of :data:`TOKEN_KEYS`) and return ``total``."""
    for key in TOKEN_KEYS:
        total[key] = int(total.get(key) or 0) + int(delta.get(key) or 0)
    return total


def sum_tokens(token_dicts: Iterable[Dict[str, int]]) -> Dict[str, int]:
    """Sum several token dicts, e.g. all calls of one debate."""
    total = empty_tokens()
    for tokens in token_dicts:
        add_tokens(total, tokens)
    return total


# ---------------------------------------------------------------------------
# Message validation and input modalities
# ---------------------------------------------------------------------------
_PART_MODALITY: Dict[str, str] = {"text": "text", "image": "image", "image_crop": "image",
                                  "audio": "audio", "video": "video"}
_ROLES = ("user", "assistant")


def _part_kind(part: Any) -> str:
    if not isinstance(part, dict) or len(part) != 1:
        raise ValueError(f"A message part must be a dict with exactly one of the keys "
                         f"{sorted(_PART_MODALITY)}; got {part!r}")
    (kind,) = part
    if kind not in _PART_MODALITY:
        raise ValueError(f"Unknown message part {kind!r}; expected one of {sorted(_PART_MODALITY)}")
    value = part[kind]
    if kind == "text":
        if not isinstance(value, str):
            raise ValueError(f"A text part must hold a str; got {type(value).__name__}")
    elif kind == "image_crop":
        if not isinstance(value, (list, tuple)) or len(value) != 2 or not isinstance(value[0], (str, os.PathLike)):
            raise ValueError(f"An image_crop part must be (path, [x1, y1, x2, y2]); got {value!r}")
        validate_box(value[1])
    elif not isinstance(value, (str, os.PathLike)):
        raise ValueError(f"A {kind} part must hold a file path; got {value!r}")
    return kind


def validate_messages(messages: Sequence[Message]) -> None:
    """Check the structure of ``messages``: roles, part types, crop boxes (:func:`validate_box`)
    and text-only assistant turns. Raises ValueError; media files are not opened here."""
    if not isinstance(messages, (list, tuple)) or not messages:
        raise ValueError("messages must be a non-empty list of {'role', 'parts'} dicts")
    for i, message in enumerate(messages):
        if not isinstance(message, dict) or set(message) != {"role", "parts"}:
            raise ValueError(f"messages[{i}] must be a dict with exactly the keys 'role' and 'parts'")
        if message["role"] not in _ROLES:
            raise ValueError(f"messages[{i}]['role'] must be one of {_ROLES}; got {message['role']!r}")
        parts = message["parts"]
        if not isinstance(parts, (list, tuple)) or not parts:
            raise ValueError(f"messages[{i}]['parts'] must be a non-empty list")
        kinds = [_part_kind(part) for part in parts]
        if message["role"] == "assistant" and any(kind != "text" for kind in kinds):
            raise ValueError(f"messages[{i}]: assistant messages may contain text parts only")


def message_modalities(messages: Sequence[Message]) -> Set[str]:
    """The input modalities ("text", "image", "audio", "video") used by ``messages``."""
    return {_PART_MODALITY[_part_kind(part)] for message in messages for part in message["parts"]}


def supports_modality(model: str, modality: str) -> bool:
    """True if ``model`` accepts ``modality`` ("text", "image", "audio" or "video")."""
    return modality in MODEL_INPUT_MODALITIES[_check_model(model)]


def ensure_modalities_supported(model: str, modalities: Iterable[str]) -> None:
    """Raise :class:`UnsupportedModalityError` if ``model`` cannot take one of ``modalities``.

    Runners call this before starting, e.g. with ``aim.config.X_MODALITY[family]``.
    """
    allowed = MODEL_INPUT_MODALITIES[_check_model(model)]
    missing = sorted(set(modalities) - set(allowed))
    if missing:
        raise UnsupportedModalityError(
            f"{model} accepts only {', '.join(allowed)} inputs, but the request contains "
            f"{', '.join(missing)}. The GPT-5.4-nano study covers the four VQA "
            "benchmarks only, because the model does not support audio or video inputs.")


def _check_model(model: str) -> str:
    if model not in MODEL_PROVIDERS:
        raise ValueError(f"Unknown model {model!r}; supported models: {sorted(MODEL_PROVIDERS)}")
    return model


# ---------------------------------------------------------------------------
# Media: path resolution, MIME types, image crops
# ---------------------------------------------------------------------------
#: MIME types accepted by the Gemini API, keyed by file extension. The ``mimetypes`` module is
#: not used because it returns names such as "audio/x-wav" that the API does not list.
AUDIO_MIME_TYPES: Dict[str, str] = {
    ".wav": "audio/wav", ".mp3": "audio/mp3", ".aiff": "audio/aiff", ".aif": "audio/aiff",
    ".aac": "audio/aac", ".ogg": "audio/ogg", ".flac": "audio/flac",
}
VIDEO_MIME_TYPES: Dict[str, str] = {
    ".mp4": "video/mp4", ".mpeg": "video/mpeg", ".mpg": "video/mpg", ".mov": "video/mov",
    ".avi": "video/avi", ".flv": "video/x-flv", ".webm": "video/webm", ".wmv": "video/wmv",
    ".3gp": "video/3gpp", ".3gpp": "video/3gpp",
}
#: Quality used when an image crop is encoded as JPEG (crops of JPEG images).
CROP_JPEG_QUALITY = 95
_BOX_TOLERANCE = 1e-6


def data_root() -> Path:
    """Absolute ``$AIM_DATA_ROOT`` (read at call time, after loading ``.env``), default
    ``<repo>/data``. A relative value is taken relative to the working directory, as in
    ``DataLoaders.DataUtil.get_data_root``."""
    load_env()
    root = os.environ.get("AIM_DATA_ROOT") or str(REPO_ROOT / "data")
    return Path(os.path.abspath(os.path.expanduser(root)))


def resolve_media_path(path: Any) -> Path:
    """Absolute paths are used as given. A relative path is looked up under ``$AIM_DATA_ROOT``
    and then under the repository root (generated clips under ``outputs/``)."""
    raw = Path(path).expanduser()
    candidates = [raw] if raw.is_absolute() else [data_root() / raw, REPO_ROOT / raw]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Media file not found; tried: " + ", ".join(str(c) for c in candidates))


def media_mime_type(path: Any, kind: str) -> str:
    """MIME type of an audio or video file (``kind`` = "audio" | "video") from its extension."""
    table = AUDIO_MIME_TYPES if kind == "audio" else VIDEO_MIME_TYPES
    suffix = Path(path).suffix.lower()
    if suffix not in table:
        raise ValueError(f"Unsupported {kind} file type {suffix!r} ({Path(path).name}); supported "
                         f"extensions: {', '.join(sorted(table))}")
    return table[suffix]


def _pil_image():
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - Pillow is a core dependency
        raise ImportError("Pillow is required to send images: pip install pillow") from exc
    return Image


def _sniff_image_mime(data: bytes) -> Optional[str]:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _encode_image(img, fmt: str) -> bytes:
    buffer = io.BytesIO()
    if fmt == "JPEG":
        img.convert("RGB").save(buffer, format="JPEG", quality=CROP_JPEG_QUALITY)
    else:
        if img.mode not in ("1", "L", "LA", "P", "RGB", "RGBA", "I", "I;16"):
            img = img.convert("RGB")
        img.save(buffer, format="PNG")
    return buffer.getvalue()


def image_payload(path: Any) -> Tuple[bytes, str]:
    """Bytes and MIME type of a full image. The format is detected from the file content, not
    the extension. PNG, JPEG and WEBP are sent unchanged; other formats are converted to PNG."""
    src = resolve_media_path(path)
    data = src.read_bytes()
    mime = _sniff_image_mime(data)
    if mime is not None:
        return data, mime
    with _pil_image().open(src) as img:
        return _encode_image(img, "PNG"), "image/png"


def validate_box(box: Any) -> Tuple[float, float, float, float]:
    """Check a crop box ``[x1, y1, x2, y2]`` normalised to [0, 1] and return it clamped to [0, 1].

    Only normalised boxes are accepted. Raises ValueError for a wrong length,
    non-numeric or non-finite coordinates, pixel or percentage coordinates (outside [0, 1]
    beyond a 1e-6 tolerance) and empty boxes (x2 <= x1 or y2 <= y1). Convert pixel or
    percentage boxes before building the message, e.g. with ``aim.phase1_schema``.
    """
    if isinstance(box, (str, bytes)) or not hasattr(box, "__len__") or len(box) != 4:
        raise ValueError(f"Invalid crop box {box!r}: expected [x1, y1, x2, y2] normalised to [0, 1]")
    try:
        coords = [float(v) for v in box]
    except (TypeError, ValueError):
        raise ValueError(f"Invalid crop box {box!r}: coordinates must be numbers") from None
    if not all(math.isfinite(c) and -_BOX_TOLERANCE <= c <= 1.0 + _BOX_TOLERANCE for c in coords):
        raise ValueError(f"Invalid crop box {box!r}: coordinates must be normalised to [0, 1]")
    x1, y1, x2, y2 = (min(1.0, max(0.0, c)) for c in coords)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid crop box {box!r}: expected x1 < x2 and y1 < y2")
    return x1, y1, x2, y2


def box_to_pixels(box: Any, width: int, height: int) -> Tuple[int, int, int, int]:
    """Convert a box ``[x1, y1, x2, y2]`` normalised to [0, 1] (checked with
    :func:`validate_box`) into pixel bounds ``(left, top, right, bottom)`` (floor / ceil, at
    least one pixel)."""
    x1, y1, x2, y2 = validate_box(box)
    left = min(width - 1, int(math.floor(x1 * width + 1e-9)))
    top = min(height - 1, int(math.floor(y1 * height + 1e-9)))
    right = max(left + 1, min(width, int(math.ceil(x2 * width - 1e-9))))
    bottom = max(top + 1, min(height, int(math.ceil(y2 * height - 1e-9))))
    return left, top, right, bottom


def render_crop(path: Any, box: Any):
    """The region ``box`` (normalised [x1, y1, x2, y2]) of the image at ``path``, as a PIL image.

    This is the crop tool that turns X-interaction RoIs into images sent to the agents.
    """
    with _pil_image().open(resolve_media_path(path)) as img:
        return img.crop(box_to_pixels(box, img.width, img.height))


def crop_payload(path: Any, box: Any) -> Tuple[bytes, str]:
    """Encoded crop and MIME type. Crops of PNG images stay PNG (lossless); crops of all other
    images are encoded as RGB JPEG."""
    src = resolve_media_path(path)
    with _pil_image().open(src) as img:
        is_png = (img.format or "").upper() == "PNG"
        crop = img.crop(box_to_pixels(box, img.width, img.height))
    if is_png:
        return _encode_image(crop, "PNG"), "image/png"
    return _encode_image(crop, "JPEG"), "image/jpeg"


def _data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


# ---------------------------------------------------------------------------
# Retries
# ---------------------------------------------------------------------------
#: At most ``MAX_RETRIES`` retries after the first attempt. The delays are
#: min(BACKOFF_MAX_S, BACKOFF_BASE_S * 2**i) seconds plus up to 1 s of jitter.
MAX_RETRIES = 6
BACKOFF_BASE_S = 2.0
BACKOFF_MAX_S = 60.0
_TRANSIENT_STATUS = frozenset({408, 429})
#: Network-level exception classes of httpx (used by both SDKs) and the openai SDK.
_TRANSIENT_ERROR_NAMES = frozenset({"TimeoutException", "NetworkError", "RemoteProtocolError",
                                    "APIConnectionError", "APITimeoutError"})
_sleep: Callable[[float], None] = time.sleep
_jitter = random.Random()   # private generator: retries never disturb seeded global randomness


def _status_of(exc: BaseException) -> Optional[int]:
    for attr in ("status_code", "code"):   # openai: status_code; google-genai: code
        value = getattr(exc, attr, None)
        if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
            return value
    return None


def is_transient_error(exc: BaseException) -> bool:
    """True for errors worth retrying: HTTP 408 / 429 / 5xx, timeouts and connection errors."""
    status = _status_of(exc)
    if status is not None:
        return status in _TRANSIENT_STATUS or status >= 500
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    return any(cls.__name__ in _TRANSIENT_ERROR_NAMES for cls in type(exc).__mro__)


def _describe(exc: BaseException) -> str:
    status = _status_of(exc)
    text = " ".join(str(exc).split())
    return f"{type(exc).__name__}{f' (HTTP {status})' if status else ''}: {text[:300]}"


def _call_with_retries(fn: Callable[[], Any], what: str) -> Any:
    for attempt in range(MAX_RETRIES + 1):
        try:
            return fn()
        except Exception as exc:
            transient = is_transient_error(exc)
            if not transient or attempt == MAX_RETRIES:
                tries = f" after {attempt + 1} attempts" if attempt else ""
                raise LLMCallError(f"{what} failed{tries}: {_describe(exc)}",
                                   status=_status_of(exc), retryable=transient) from exc
            delay = min(BACKOFF_MAX_S, BACKOFF_BASE_S * 2 ** attempt) + _jitter.uniform(0.0, 1.0)
            logger.warning("%s: %s; retry %d/%d in %.1f s", what, _describe(exc), attempt + 1, MAX_RETRIES, delay)
            _sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


def _require(module: str, package: str):
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ImportError(f"The {module!r} module is required for this backend: pip install {package}") from exc


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _enum_name(value: Any) -> Optional[str]:
    if value is None:
        return None
    return str(getattr(value, "name", value))


def _nonempty_parts(messages: Sequence[Message]) -> List[Tuple[str, List[Part]]]:
    """Messages with empty text parts removed (and messages left without parts dropped)."""
    out = []
    for message in messages:
        parts = [p for p in message["parts"] if not ("text" in p and not p["text"].strip())]
        if parts:
            out.append((message["role"], parts))
    if not out:
        raise ValueError("Nothing to send: every message part is empty")
    return out


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
class Backend:
    """A chat model with fixed decoding settings. Subclasses implement :meth:`_generate`.

    Backends are safe to share between threads and agents (:func:`get_backend` caches one per
    configuration). Informational attributes: ``served_model`` (model version reported by the
    provider) and ``last_finish_reason`` (finish or block reason of the current thread's last
    call, e.g. Gemini "STOP" / "MAX_TOKENS" or OpenAI "stop" / "length"; None before the first
    call and after a failed one). ``last_finish_reason`` is kept per thread, so parallel workers
    never read each other's value.
    """

    provider = ""

    def __init__(self, model: str, *, temperature: float = TEMPERATURE,
                 max_output_tokens: int = MAX_OUTPUT_TOKENS) -> None:
        self.model = _check_model(model)
        if MODEL_PROVIDERS[model] != self.provider:
            raise ValueError(f"{model} is served by provider {MODEL_PROVIDERS[model]!r}, not {self.provider!r}")
        self.temperature = float(temperature)
        self.max_output_tokens = int(max_output_tokens)
        self.input_modalities: Tuple[str, ...] = MODEL_INPUT_MODALITIES[model]
        self.served_model: Optional[str] = None
        self._local = threading.local()

    @property
    def last_finish_reason(self) -> Optional[str]:
        """Finish or block reason of the last call made by the current thread."""
        return getattr(self._local, "finish_reason", None)

    @last_finish_reason.setter
    def last_finish_reason(self, value: Optional[str]) -> None:
        self._local.finish_reason = value

    def generate(self, messages: Sequence[Message], system: Optional[str] = None) -> LLMResponse:
        """Send ``messages`` (with ``system`` as the system instruction) and return the answer.

        Raises, before any request: ValueError for malformed messages, crop boxes or
        unsupported media file types, FileNotFoundError for missing media files and
        :class:`UnsupportedModalityError` for inputs the model cannot take. Raises
        :class:`LLMCallError` for failed requests. Blocked or empty answers are not errors.
        """
        self.last_finish_reason = None
        validate_messages(messages)
        ensure_modalities_supported(self.model, message_modalities(messages))
        if system is not None and not isinstance(system, str):
            raise ValueError("system must be a str or None")
        return self._generate(messages, system if system and system.strip() else None)

    def _generate(self, messages: Sequence[Message], system: Optional[str]) -> LLMResponse:
        raise NotImplementedError

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(model={self.model!r}, temperature={self.temperature}, "
                f"max_output_tokens={self.max_output_tokens})")


class GeminiBackend(Backend):
    """Gemini through the official ``google-genai`` SDK.

    Requests use ``GenerateContentConfig(temperature, max_output_tokens, system_instruction,
    thinking_config=ThinkingConfig(thinking_budget=GEMINI_THINKING_BUDGET), safety_settings)``.
    Media are sent inline with ``types.Part.from_bytes``. When the raw media of one request
    exceed :data:`GEMINI_INLINE_MAX_BYTES`, the largest audio/video files are uploaded once
    through the Files API and referenced by URI. This changes the transport only, not the
    content or the token count.
    """

    provider = "gemini"
    #: Harm categories whose blocking threshold the Gemini API lets callers configure.
    SAFETY_CATEGORIES: Tuple[str, ...] = ("HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
                                          "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT")
    #: Raw media bytes sent inline in one request. The API caps inline requests at 20 MB after
    #: base64 encoding (4/3 of the raw size), which leaves headroom for the text.
    GEMINI_INLINE_MAX_BYTES = 14 * 1024 * 1024
    #: Uploaded files expire on the server after 48 h; they are re-uploaded after this age.
    UPLOAD_TTL_S = 46 * 3600.0
    UPLOAD_POLL_S = 2.0
    UPLOAD_TIMEOUT_S = 600.0

    def __init__(self, model: str = DEFAULT_MODEL, *, temperature: float = TEMPERATURE,
                 max_output_tokens: int = MAX_OUTPUT_TOKENS, api_key: Optional[str] = None,
                 client: Any = None) -> None:
        super().__init__(model, temperature=temperature, max_output_tokens=max_output_tokens)
        self._types = _require("google.genai.types", "google-genai")
        if client is None:
            genai = _require("google.genai", "google-genai")
            client = genai.Client(api_key=api_key)
        self.client = client
        self._uploads: Dict[Tuple[str, int, int], Tuple[float, str, str]] = {}
        self._upload_lock = threading.Lock()

    # -- request ------------------------------------------------------------
    def request_config(self, system: Optional[str]):
        """The ``GenerateContentConfig`` of every request."""
        t = self._types
        return t.GenerateContentConfig(
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            system_instruction=system,
            thinking_config=t.ThinkingConfig(thinking_budget=GEMINI_THINKING_BUDGET),
            safety_settings=[t.SafetySetting(category=getattr(t.HarmCategory, name),
                                             threshold=t.HarmBlockThreshold.BLOCK_NONE)
                             for name in self.SAFETY_CATEGORIES],
        )

    def build_contents(self, messages: Sequence[Message]) -> list:
        """Translate messages into ``types.Content`` objects ("assistant" becomes role "model")."""
        t = self._types
        turns = _nonempty_parts(messages)
        uploaded = self._upload_large_media(turns)
        return [t.Content(role="model" if role == "assistant" else "user",
                          parts=[self._part(part, uploaded) for part in parts])
                for role, parts in turns]

    def _part(self, part: Part, uploaded: Dict[Path, Tuple[str, str]]):
        t = self._types
        kind = _part_kind(part)
        value = part[kind]
        if kind == "text":
            return t.Part.from_text(text=value)
        if kind == "image_crop":
            data, mime = crop_payload(value[0], value[1])
            return t.Part.from_bytes(data=data, mime_type=mime)
        path = resolve_media_path(value)
        if path in uploaded:
            uri, mime = uploaded[path]
            return t.Part.from_uri(file_uri=uri, mime_type=mime)
        if kind == "image":
            data, mime = image_payload(path)
        else:
            data, mime = path.read_bytes(), media_mime_type(path, kind)
        return t.Part.from_bytes(data=data, mime_type=mime)

    def _upload_large_media(self, turns: List[Tuple[str, List[Part]]]) -> Dict[Path, Tuple[str, str]]:
        sizes: Dict[Path, int] = {}
        kinds: Dict[Path, str] = {}
        counts: Counter = Counter()
        inline_total = 0
        for _, parts in turns:
            for part in parts:
                kind = _part_kind(part)
                if kind == "text":
                    continue
                path = resolve_media_path(part[kind][0] if kind == "image_crop" else part[kind])
                size = path.stat().st_size
                inline_total += size
                if kind in ("audio", "video"):
                    sizes[path], kinds[path] = size, kind
                    counts[path] += 1
        uploaded: Dict[Path, Tuple[str, str]] = {}
        if inline_total <= self.GEMINI_INLINE_MAX_BYTES:
            return uploaded
        for path in sorted(sizes, key=lambda p: sizes[p] * counts[p], reverse=True):
            if inline_total <= self.GEMINI_INLINE_MAX_BYTES:
                break
            uploaded[path] = self._upload(path, kinds[path])
            inline_total -= sizes[path] * counts[path]
        if inline_total > self.GEMINI_INLINE_MAX_BYTES:
            logger.warning("%s: %.1f MB of images remain inline; the request may exceed the API's "
                           "inline size limit", self.model, inline_total / 2 ** 20)
        return uploaded

    def _upload(self, path: Path, kind: str) -> Tuple[str, str]:
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        with self._upload_lock:
            cached = self._uploads.get(key)
            if cached is not None and time.monotonic() - cached[0] < self.UPLOAD_TTL_S:
                return cached[1], cached[2]
            mime = media_mime_type(path, kind)
            logger.info("Uploading %s (%.1f MB) through the Gemini Files API", path.name, stat.st_size / 2 ** 20)
            file = _call_with_retries(lambda: self.client.files.upload(file=str(path), config={"mime_type": mime}),
                                      f"{self.model} files.upload")
            file = self._wait_until_active(file)
            entry = (time.monotonic(), file.uri, getattr(file, "mime_type", None) or mime)
            self._uploads[key] = entry
            return entry[1], entry[2]

    def _wait_until_active(self, file):
        waited = 0.0
        while (_enum_name(getattr(file, "state", None)) or "ACTIVE").upper() == "PROCESSING":
            if waited >= self.UPLOAD_TIMEOUT_S:
                raise LLMCallError(f"Gemini Files API: {file.name} still PROCESSING after {waited:.0f} s")
            _sleep(self.UPLOAD_POLL_S)
            waited += self.UPLOAD_POLL_S
            name = file.name
            file = _call_with_retries(lambda: self.client.files.get(name=name), f"{self.model} files.get")
        state = (_enum_name(getattr(file, "state", None)) or "ACTIVE").upper()
        if state == "FAILED":
            raise LLMCallError(f"Gemini Files API could not process {file.name}")
        return file

    # -- call ---------------------------------------------------------------
    def _generate(self, messages: Sequence[Message], system: Optional[str]) -> LLMResponse:
        contents = self.build_contents(messages)
        config = self.request_config(system)
        response = _call_with_retries(
            lambda: self.client.models.generate_content(model=self.model, contents=contents, config=config),
            f"{self.model} generate_content")
        self.served_model = getattr(response, "model_version", None) or self.served_model
        text = self._response_text(response)
        return LLMResponse(text, self._usage_tokens(getattr(response, "usage_metadata", None)))

    def _response_text(self, response) -> str:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            reason = _enum_name(getattr(getattr(response, "prompt_feedback", None), "block_reason", None))
            self.last_finish_reason = f"BLOCKED:{reason}" if reason else "NO_CANDIDATES"
            logger.warning("%s returned no candidate (prompt block reason: %s); using an empty answer",
                           self.model, reason)
            return ""
        candidate = candidates[0]
        finish = _enum_name(getattr(candidate, "finish_reason", None))
        self.last_finish_reason = finish
        parts = getattr(getattr(candidate, "content", None), "parts", None) or []
        text = "".join(p.text for p in parts
                       if isinstance(getattr(p, "text", None), str) and not getattr(p, "thought", None))
        if not text.strip():
            logger.warning("%s returned an empty answer (finish_reason=%s)", self.model, finish)
            return ""
        if finish == "MAX_TOKENS":
            logger.warning("%s answer truncated at max_output_tokens=%d", self.model, self.max_output_tokens)
        elif finish not in (None, "STOP", "FINISH_REASON_UNSPECIFIED"):
            logger.warning("%s answer ended with finish_reason=%s", self.model, finish)
        return text

    @staticmethod
    def _usage_tokens(usage) -> Dict[str, int]:
        if usage is None:
            logger.warning("Gemini response without usage_metadata; tokens recorded as 0")
            return empty_tokens()
        prompt = _int(getattr(usage, "prompt_token_count", None))
        completion = _int(getattr(usage, "candidates_token_count", None))
        thoughts = _int(getattr(usage, "thoughts_token_count", None))
        total = getattr(usage, "total_token_count", None)
        return {"prompt_tokens": prompt, "completion_tokens": completion, "thoughts_tokens": thoughts,
                "total_tokens": _int(total) if total is not None else prompt + completion + thoughts}


class OpenAIBackend(Backend):
    """OpenAI chat models through the ``openai`` SDK (Chat Completions).

    The system prompt is sent as a developer message. Images and crops are sent as base64 data
    URLs; audio and video raise :class:`UnsupportedModalityError`. ``max_completion_tokens`` caps
    the output, and OpenAI counts reasoning tokens against this cap. ``temperature`` is sent;
    if the API rejects it for the model, the request is repeated once without it, a warning is
    logged, and the provider default is used for the rest of the run
    (``effective_temperature`` becomes None).
    """

    provider = "openai"

    def __init__(self, model: str = CROSS_BACKBONE_MODEL, *, temperature: float = TEMPERATURE,
                 max_output_tokens: int = MAX_OUTPUT_TOKENS, api_key: Optional[str] = None,
                 client: Any = None) -> None:
        super().__init__(model, temperature=temperature, max_output_tokens=max_output_tokens)
        if client is None:
            openai = _require("openai", "openai")
            client = openai.OpenAI(api_key=api_key, max_retries=0)   # retries are handled here
        self.client = client
        #: Temperature actually sent (None once the API has rejected the parameter).
        self.effective_temperature: Optional[float] = self.temperature

    def build_messages(self, messages: Sequence[Message], system: Optional[str]) -> List[dict]:
        """Translate messages into Chat Completions messages."""
        out: List[dict] = [{"role": "developer", "content": system}] if system else []
        for role, parts in _nonempty_parts(messages):
            content = []
            for part in parts:
                kind = _part_kind(part)
                if kind == "text":
                    content.append({"type": "text", "text": part["text"]})
                elif kind == "image":
                    data, mime = image_payload(part["image"])
                    content.append({"type": "image_url", "image_url": {"url": _data_url(data, mime)}})
                elif kind == "image_crop":
                    data, mime = crop_payload(*part["image_crop"])
                    content.append({"type": "image_url", "image_url": {"url": _data_url(data, mime)}})
                else:
                    ensure_modalities_supported(self.model, [_PART_MODALITY[kind]])
            out.append({"role": role, "content": content})
        return out

    def _create(self, request: List[dict]):
        kwargs: Dict[str, Any] = {"model": self.model, "messages": request,
                                  "max_completion_tokens": self.max_output_tokens}
        if self.effective_temperature is not None:
            kwargs["temperature"] = self.effective_temperature
        try:
            return self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            if "temperature" not in kwargs or not _rejects_temperature(exc):
                raise
            logger.warning("%s rejected temperature=%s (%s); retrying without it. The provider's default "
                           "temperature is used for the rest of this run.", self.model,
                           kwargs["temperature"], _describe(exc))
            self.effective_temperature = None
            del kwargs["temperature"]
            return self.client.chat.completions.create(**kwargs)

    def _generate(self, messages: Sequence[Message], system: Optional[str]) -> LLMResponse:
        request = self.build_messages(messages, system)
        response = _call_with_retries(lambda: self._create(request), f"{self.model} chat.completions")
        self.served_model = getattr(response, "model", None) or self.served_model
        tokens = self._usage_tokens(getattr(response, "usage", None))
        return LLMResponse(self._response_text(response, tokens), tokens)

    def _response_text(self, response, tokens: Dict[str, int]) -> str:
        choices = getattr(response, "choices", None) or []
        if not choices:
            self.last_finish_reason = "NO_CHOICES"
            logger.warning("%s returned no choice; using an empty answer", self.model)
            return ""
        choice = choices[0]
        message = getattr(choice, "message", None)
        finish = getattr(choice, "finish_reason", None)
        self.last_finish_reason = finish
        text = getattr(message, "content", None) or ""
        if not text.strip():
            refusal = getattr(message, "refusal", None)
            logger.warning("%s returned an empty answer (finish_reason=%s, reasoning_tokens=%d%s)", self.model,
                           finish, tokens["thoughts_tokens"], f", refusal: {refusal}" if refusal else "")
            return ""
        if finish == "length":
            logger.warning("%s answer truncated at max_completion_tokens=%d (reasoning_tokens=%d)",
                           self.model, self.max_output_tokens, tokens["thoughts_tokens"])
        elif finish not in (None, "stop"):
            logger.warning("%s answer ended with finish_reason=%s", self.model, finish)
        return text

    @staticmethod
    def _usage_tokens(usage) -> Dict[str, int]:
        if usage is None:
            logger.warning("OpenAI response without usage; tokens recorded as 0")
            return empty_tokens()
        prompt = _int(getattr(usage, "prompt_tokens", None))
        completion = _int(getattr(usage, "completion_tokens", None))   # includes reasoning tokens
        reasoning = _int(getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None))
        total = getattr(usage, "total_tokens", None)
        return {"prompt_tokens": prompt, "completion_tokens": max(0, completion - reasoning),
                "thoughts_tokens": reasoning,
                "total_tokens": _int(total) if total is not None else prompt + completion}


def _rejects_temperature(exc: BaseException) -> bool:
    """True if ``exc`` is the API's 400 error for an unsupported ``temperature`` value."""
    if _status_of(exc) != 400:
        return False
    return getattr(exc, "param", None) == "temperature" or "temperature" in str(exc).lower()


_BACKENDS = {"gemini": GeminiBackend, "openai": OpenAIBackend}


@functools.lru_cache(maxsize=None)
def get_backend(model: str = DEFAULT_MODEL, *, temperature: float = TEMPERATURE,
                max_output_tokens: int = MAX_OUTPUT_TOKENS, api_key_index: int = 0) -> Backend:
    """Return the (cached, thread-safe) backend for ``model`` with the default decoding settings.

    ``api_key_index`` selects one of the comma-separated ``GOOGLE_API_KEYS`` for Gemini. Only one
    OpenAI key (``OPENAI_API_KEY``) is supported, so it must be 0 for gpt-5.4-nano.
    """
    provider = MODEL_PROVIDERS.get(model)
    if provider is None:
        raise ValueError(f"Unknown model {model!r}; supported models: {sorted(MODEL_PROVIDERS)}")
    if provider == "gemini":
        api_key = google_api_key(api_key_index)
    else:
        if api_key_index != 0:
            raise ValueError("Only one OpenAI key (OPENAI_API_KEY) is supported; use api_key_index=0")
        api_key = openai_api_key()
    return _BACKENDS[provider](model, temperature=temperature, max_output_tokens=max_output_tokens,
                              api_key=api_key)
