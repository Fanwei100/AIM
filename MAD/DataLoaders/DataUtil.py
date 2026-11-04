"""Shared helpers of the dataset loaders.

Every dataset lives under one configurable root, so the code carries no machine-specific path::

    $AIM_DATA_ROOT/<Type>/<Dataset>      e.g.  $AIM_DATA_ROOT/VQA/GQA
                                               $AIM_DATA_ROOT/AQA/Clotho
                                               $AIM_DATA_ROOT/VideoQA/NextQA

``<Type>`` is ``VQA``, ``AQA`` or ``VideoQA`` (one folder per task family) and ``<Dataset>`` is the
dataset key of :mod:`aim.config`. When ``AIM_DATA_ROOT`` is unset, ``<repo>/data`` is used.
The MS COCO val2017 images of OKVQA live in ``$AIM_DATA_ROOT/VQA/COCO/val2017``.

The module also defines the record that every loader returns (:func:`make_instance`,
:func:`validate_instance`), identifier and option helpers, small file readers, media-duration
probing, and the explicit download helpers called by the ``download()`` functions of some
loaders. Nothing here touches the network at import time; heavy or optional dependencies
(soundfile, PyAV, huggingface_hub) are imported lazily inside the functions that need them.
"""
from __future__ import annotations

import csv
import functools
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

from aim.config import X_MODALITY, family_of
from aim.metrics import normalize_answer

logger = logging.getLogger(__name__)

DATA_ROOT_ENV = "AIM_DATA_ROOT"
_REPO_ROOT = Path(__file__).resolve().parents[2]

#: Folder of each task family under the data root.
FAMILY_TYPE: Dict[str, str] = {"vqa": "VQA", "audio": "AQA", "video": "VideoQA"}

#: Fields of an Instance record, in the order of the shared contract.
INSTANCE_KEYS = ("id", "dataset", "family", "question", "options", "answer_type",
                 "gold_index", "answers", "media", "duration", "meta")
ANSWER_TYPES = ("mc", "open", "vqa")

#: ``meta`` is never sent to an LLM, but it is still kept free of anything that carries or
#: reveals the gold label (answers, rationales, hints, chains of thought, ...). Any key that
#: contains one of these substrings is rejected by :func:`validate_instance`.
FORBIDDEN_META_SUBSTRINGS = ("answer", "rationale", "hint", "lecture", "cot", "explanation",
                             "solution", "gold", "label", "correct")

LAYOUT_HINT = "The docstring of the dataset's loader in MAD/DataLoaders/ gives its source, split and expected folder layout."


# ---------------------------------------------------------------------------
# Data root and dataset folders
# ---------------------------------------------------------------------------
def get_data_root() -> str:
    """Return the absolute dataset root: ``$AIM_DATA_ROOT`` if set, else ``<repo>/data``."""
    root = os.environ.get(DATA_ROOT_ENV) or str(_REPO_ROOT / "data")
    return os.path.abspath(os.path.expanduser(root))


def dataset_dir(dataset: str, Type: str = "VQA") -> str:
    """Return the folder of ``dataset``: ``<data root>/<Type>/<dataset>``."""
    return os.path.join(get_data_root(), Type, dataset)


def AssignBasePath(basepath: Optional[str], dataset: str, Type: str = "VQA") -> str:
    """Return ``basepath`` if it is an existing folder, otherwise the dataset folder under the data root."""
    if basepath and os.path.isdir(basepath):
        return basepath
    return dataset_dir(dataset, Type)


def type_of(dataset: str) -> str:
    """Folder type (``VQA``, ``AQA`` or ``VideoQA``) of a dataset key of :mod:`aim.config`."""
    return FAMILY_TYPE[family_of(dataset)]


def dataset_root(dataset: str) -> str:
    """Folder of a dataset key of :mod:`aim.config`, e.g. ``$AIM_DATA_ROOT/VideoQA/NextQA``."""
    return dataset_dir(dataset, type_of(dataset))


def relative_to_data_root(path: str) -> str:
    """``path`` relative to the data root when it lies below it (used in messages and reports)."""
    root = get_data_root()
    try:
        rel = os.path.relpath(path, root)
    except ValueError:  # different drive on Windows
        return path
    return path if rel.startswith("..") else rel


# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------
def first_existing(paths: Sequence[str]) -> Optional[str]:
    """The first path of ``paths`` that exists, or None."""
    for path in paths:
        if os.path.exists(path):
            return path
    return None


def require_file(candidates: Sequence[str], dataset: str, what: str) -> str:
    """Return the first existing file of ``candidates`` or raise a FileNotFoundError that explains where it belongs."""
    found = first_existing(candidates)
    if found is None or not os.path.isfile(found):
        shown = ", ".join(relative_to_data_root(p) for p in candidates)
        raise FileNotFoundError(f"{dataset}: {what} not found (looked for: {shown} under "
                                f"{get_data_root()}). {LAYOUT_HINT}")
    return found


def read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def iter_jsonl(path: str) -> Iterator[dict]:
    """Yield the JSON objects of a JSON Lines file (blank lines are skipped)."""
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as err:
                raise ValueError(f"{path}:{line_no}: invalid JSON line ({err})") from err


def read_csv(path: str) -> List[Dict[str, str]]:
    """Read a CSV file into a list of rows; tries UTF-8 first and falls back to Latin-1."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    except UnicodeDecodeError:
        logger.debug("%s is not UTF-8; reading it as Latin-1", path)
        with open(path, newline="", encoding="latin-1") as handle:
            rows = list(csv.DictReader(handle))
    return [{(k or "").strip(): (v or "").strip() for k, v in row.items()} for row in rows]


def to_builtin(value: Any) -> Any:
    """Convert numpy / pandas scalars and arrays (from parquet files) to plain Python values."""
    if isinstance(value, dict):
        return {str(k): to_builtin(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(v) for v in value]
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        return to_builtin(value.tolist())
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        return value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


# ---------------------------------------------------------------------------
# Identifiers
# ---------------------------------------------------------------------------
_SAFE_ID = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,126}[A-Za-z0-9])?")


def is_safe_id(value: Any) -> bool:
    """True if ``value`` can be used verbatim as a file name on every platform."""
    return isinstance(value, str) and _SAFE_ID.fullmatch(value) is not None


def safe_id(raw: Any) -> str:
    """Map an official identifier to a filesystem-safe one (``[A-Za-z0-9._-]``, at most 128 characters)."""
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw).strip())
    text = text.strip("._-")[:128].strip("._-")
    if not text:
        raise ValueError(f"Cannot build a filesystem-safe id from {raw!r}")
    return text


def short_hash(*parts: Any, length: int = 10) -> str:
    """Stable hexadecimal digest of ``parts`` (independent of the Python hash seed)."""
    payload = "\x1f".join(str(p) for p in parts).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:length]


# ---------------------------------------------------------------------------
# Multiple-choice options
# ---------------------------------------------------------------------------
_LETTER_ANSWER = re.compile(r"^\s*\(?\s*([A-Za-z])\s*(?:[\).:]|$)")


def strip_option_letters(options: Sequence[Any]) -> List[str]:
    """Remove "A. ", "(B) ", "C) " prefixes when every option carries the letter of its position."""
    texts = [str(o).strip() for o in options]
    stripped = []
    for i, text in enumerate(texts):
        match = re.match(rf"^\(?\s*{chr(ord('A') + i)}\s*[\).:]\s*", text)
        if match is None:
            return texts
        stripped.append(text[match.end():].strip())
    return stripped


def letter_index(answer: Any, n_options: int) -> Optional[int]:
    """Index of an answer given as a letter ("C", "C.", "(C)", "C. text"), or None."""
    match = _LETTER_ANSWER.match(str(answer))
    if match is None:
        return None
    idx = ord(match.group(1).upper()) - ord("A")
    return idx if 0 <= idx < n_options else None


def match_option(answer: Any, options: Sequence[str]) -> Optional[int]:
    """Index of the option whose text equals ``answer`` (exactly, then after answer normalisation)."""
    if isinstance(answer, bool) or answer is None:
        return None
    if isinstance(answer, int):
        return answer if 0 <= answer < len(options) else None
    text = str(answer).strip()
    if text in options:
        return list(options).index(text)
    norm = normalize_answer(text)
    norms = [normalize_answer(o) for o in options]
    if norm and norms.count(norm) == 1:
        return norms.index(norm)
    return None


def distinct_options(options: Sequence[str]) -> bool:
    """True if there are at least two options, none empty, all distinct after answer normalisation.

    Otherwise a text answer could not be mapped to a unique option by :func:`aim.metrics.option_index`.
    """
    norms = [normalize_answer(o) for o in options]
    return len(norms) >= 2 and all(norms) and len(set(norms)) == len(norms)


_LEADING_LETTER = re.compile(r"^\s*\(?\s*([A-Za-z])\s*[\).:]\s*")


def gold_from_answer(answer: Any, options: Sequence[str]) -> Optional[int]:
    """Gold option of an answer written as option text, an index, a letter ("C", "(C)") or both ("C. text").

    The option text is matched first; for "C. text" the text wins if letter and text disagree.
    """
    if isinstance(answer, int) and not isinstance(answer, bool):
        return match_option(answer, options)
    text = "" if answer is None else str(answer).strip()
    if not text:
        return None
    by_text = match_option(text, options)
    if by_text is not None:
        return by_text
    by_letter = letter_index(text, len(options))
    prefix = _LEADING_LETTER.match(text)
    rest = text[prefix.end():].strip() if prefix else ""
    by_rest = match_option(rest, options) if rest else None
    if by_rest is not None:
        if by_letter is not None and by_letter != by_rest:
            logger.warning("Answer %r: its letter and its text point to different options; using the text", text)
        return by_rest
    return by_letter


# ---------------------------------------------------------------------------
# Instance records
# ---------------------------------------------------------------------------
def make_instance(*, instance_id: str, dataset: str, question: str, answer_type: str, media_path: str,
                  options: Optional[Sequence[str]] = None, gold_index: Optional[int] = None,
                  answers: Optional[Sequence[str]] = None, meta: Optional[dict] = None) -> dict:
    """Build one Instance record.

    For ``answer_type == "mc"`` the gold answer text is ``options[gold_index]``; for ``"open"`` and
    ``"vqa"`` the gold answer(s) are given in ``answers`` and ``options`` / ``gold_index`` stay None.
    ``duration`` is filled by the registry after sampling (only for audio and video).
    """
    family = family_of(dataset)
    if answer_type == "mc":
        if options is None or gold_index is None:
            raise ValueError(f"{dataset}/{instance_id}: multiple-choice instance without options or gold index")
        options = [str(o).strip() for o in options]
        gold_index = int(gold_index)
        if not 0 <= gold_index < len(options):
            raise ValueError(f"{dataset}/{instance_id}: gold index {gold_index} outside {len(options)} options")
        answers = [options[gold_index]]
    else:
        options, gold_index = None, None
        answers = [str(a).strip() for a in (answers or [])]
    return {
        "id": instance_id,
        "dataset": dataset,
        "family": family,
        "question": str(question).strip(),
        "options": options,
        "answer_type": answer_type,
        "gold_index": gold_index,
        "answers": answers,
        "media": {X_MODALITY[family]: media_path},
        "duration": None,
        "meta": dict(meta or {}),
    }


def _forbidden_meta_keys(meta: Any, prefix: str = "") -> List[str]:
    bad = []
    if isinstance(meta, dict):
        for key, value in meta.items():
            name = f"{prefix}{key}"
            if any(s in str(key).lower() for s in FORBIDDEN_META_SUBSTRINGS):
                bad.append(name)
            bad.extend(_forbidden_meta_keys(value, prefix=f"{name}."))
    elif isinstance(meta, list):
        for item in meta:
            bad.extend(_forbidden_meta_keys(item, prefix=prefix))
    return bad


def validate_instance(instance: dict) -> None:
    """Raise ValueError if ``instance`` violates the Instance contract."""
    where = f"{instance.get('dataset')}/{instance.get('id')}"
    if tuple(instance) != INSTANCE_KEYS:
        raise ValueError(f"{where}: fields {tuple(instance)} != {INSTANCE_KEYS}")
    if not is_safe_id(instance["id"]):
        raise ValueError(f"{where}: id is not filesystem-safe")
    family = family_of(instance["dataset"])
    if instance["family"] != family:
        raise ValueError(f"{where}: family {instance['family']!r} != {family!r}")
    if not isinstance(instance["question"], str) or not instance["question"]:
        raise ValueError(f"{where}: empty question")
    kind = instance["answer_type"]
    if kind not in ANSWER_TYPES:
        raise ValueError(f"{where}: unknown answer_type {kind!r}")
    answers = instance["answers"]
    if not isinstance(answers, list) or not all(isinstance(a, str) for a in answers) or not any(answers):
        raise ValueError(f"{where}: answers must be a list of strings with at least one non-empty answer")
    if kind != "vqa" and not all(answers):  # the ten human VQA answers are kept verbatim, even an empty one
        raise ValueError(f"{where}: empty reference answer")
    if kind == "mc":
        options = instance["options"]
        if not isinstance(options, list) or len(options) < 2 or not all(isinstance(o, str) and o for o in options):
            raise ValueError(f"{where}: multiple choice needs at least two non-empty options")
        if len(set(options)) != len(options):
            raise ValueError(f"{where}: duplicate options")
        gold = instance["gold_index"]
        if not isinstance(gold, int) or isinstance(gold, bool) or not 0 <= gold < len(options):
            raise ValueError(f"{where}: invalid gold_index {gold!r}")
        if answers != [options[gold]]:
            raise ValueError(f"{where}: answers must equal [options[gold_index]]")
    elif instance["options"] is not None or instance["gold_index"] is not None:
        raise ValueError(f"{where}: options/gold_index must be None for answer_type {kind!r}")
    media = instance["media"]
    if not isinstance(media, dict) or list(media) != [X_MODALITY[family]] or not isinstance(media[X_MODALITY[family]], str):
        raise ValueError(f"{where}: media must be {{{X_MODALITY[family]!r}: path}}")
    duration = instance["duration"]
    if family == "vqa" and duration is not None:
        raise ValueError(f"{where}: images have no duration")
    if duration is not None and (not isinstance(duration, float) or not duration > 0):
        raise ValueError(f"{where}: duration must be a positive float or None")
    if not isinstance(instance["meta"], dict):
        raise ValueError(f"{where}: meta must be a dict")
    bad = _forbidden_meta_keys(instance["meta"])
    if bad:
        raise ValueError(f"{where}: meta keys {bad} could carry the gold label")
    try:
        json.dumps(instance)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{where}: instance is not JSON-serialisable ({err})") from err


# ---------------------------------------------------------------------------
# Media duration (seconds; audio and video only)
# ---------------------------------------------------------------------------
def media_duration(path: str, kind: str) -> Optional[float]:
    """Duration of an audio or video file in seconds, or None if it cannot be determined.

    Audio: ``soundfile`` header, then ``ffprobe``. Video: ``ffprobe``, then PyAV. Results are
    cached per (path, modification time).
    """
    if kind not in ("audio", "video"):
        raise ValueError(f"Unknown media kind {kind!r}")
    if not os.path.isfile(path):
        return None
    return _cached_duration(os.path.abspath(path), kind, os.path.getmtime(path))


@functools.lru_cache(maxsize=None)
def _cached_duration(path: str, kind: str, mtime: float) -> Optional[float]:
    probes = (_soundfile_duration, _ffprobe_duration) if kind == "audio" else (_ffprobe_duration, _pyav_duration)
    for probe in probes:
        seconds = probe(path)
        if seconds is not None and math.isfinite(seconds) and seconds > 0:
            return float(seconds)
    _warn_no_probe(kind)
    return None


@functools.lru_cache(maxsize=None)
def _warn_no_probe(kind: str) -> None:
    logger.warning("Could not determine the duration of some %s files (install ffprobe/FFmpeg%s); "
                   "their 'duration' is None.", kind, " or soundfile" if kind == "audio" else " or PyAV")


def _soundfile_duration(path: str) -> Optional[float]:
    try:
        import soundfile
    except ImportError:
        return None
    try:
        return float(soundfile.info(path).duration)
    except Exception:  # unsupported container or corrupt header; fall back to the next probe
        return None


def _ffprobe_duration(path: str) -> Optional[float]:
    binary = shutil.which("ffprobe")
    if binary is None:
        return None
    try:
        result = subprocess.run(
            [binary, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=60, check=False)
        return float(result.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def _pyav_duration(path: str) -> Optional[float]:
    try:
        import av
    except ImportError:
        return None
    try:
        with av.open(path) as container:
            if container.duration is not None:
                return float(container.duration) / float(av.time_base)
            stream = container.streams.video[0]
            return float(stream.duration * stream.time_base)
    except Exception:  # unreadable container
        return None


# ---------------------------------------------------------------------------
# Explicit download helpers (network access only when a ``download()`` function is called)
# ---------------------------------------------------------------------------
def _huggingface_hub():
    try:
        import huggingface_hub
    except ImportError as err:
        raise ImportError("Downloading from the Hugging Face Hub needs `pip install huggingface_hub`. "
                          "Gated datasets also need the HF_TOKEN environment variable "
                          "(or a prior `huggingface-cli login`).") from err
    return huggingface_hub


def hf_snapshot(repo_id: str, local_dir: str, allow_patterns: Sequence[str]) -> str:
    """Download the files of a Hugging Face dataset repo that match ``allow_patterns`` into ``local_dir``.

    Authentication (gated datasets) is read by ``huggingface_hub`` from ``HF_TOKEN`` or a prior
    ``huggingface-cli login``; no token is ever passed or stored by this code.
    """
    hub = _huggingface_hub()
    os.makedirs(local_dir, exist_ok=True)
    return hub.snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=local_dir,
                                 allow_patterns=list(allow_patterns))


def hf_file(repo_id: str, filename: str, local_dir: str) -> str:
    """Download one file of a Hugging Face dataset repo to ``local_dir/<filename>`` and return its path."""
    hub = _huggingface_hub()
    os.makedirs(local_dir, exist_ok=True)
    return hub.hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", local_dir=local_dir)


def download_url(url: str, dest: str) -> str:
    """Download ``url`` to ``dest`` (skipped if ``dest`` exists); written via a ``.part`` file."""
    if os.path.isfile(dest):
        return dest
    import urllib.request

    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    partial = dest + ".part"
    logger.info("Downloading %s", url)
    with urllib.request.urlopen(url) as response, open(partial, "wb") as out:  # noqa: S310 (fixed https URLs)
        shutil.copyfileobj(response, out, length=1 << 20)
    os.replace(partial, dest)
    return dest


def extract_members(archive: str, dest_dir: str, wanted: Callable[[str], bool]) -> List[str]:
    """Extract the regular files of a zip archive whose base name satisfies ``wanted`` into ``dest_dir``.

    Members are written by base name only (the archive's folder structure is flattened), so no
    member can escape ``dest_dir``. Existing files are kept. Returns the written paths.
    """
    written = []
    os.makedirs(dest_dir, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            name = os.path.basename(info.filename.replace("\\", "/"))
            if info.is_dir() or not name or not wanted(name):
                continue
            target = os.path.join(dest_dir, name)
            if not os.path.exists(target):
                with zf.open(info) as src, open(target + ".part", "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
                os.replace(target + ".part", target)
            written.append(target)
    return written
