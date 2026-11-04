"""Credential loading for the LLM backends.

API keys are read ONLY from environment variables; nothing secret is stored in this
repository. For convenience, a ``.env`` file in the repository root is loaded first
(python-dotenv, optional). Variables that are already set in the environment always take
precedence over the file. Copy ``.env.example`` to ``.env`` (git-ignored) and fill in:

* Gemini 2.5 Flash (primary backbone): ``GOOGLE_API_KEYS`` -- one key or several
  comma-separated keys, one of which is selected by ``api_key_index`` -- otherwise
  ``GOOGLE_API_KEY`` or ``GEMINI_API_KEY``.
* GPT-5.4-nano: ``OPENAI_API_KEY``.

The same ``.env`` file may also define ``AIM_DATA_ROOT`` and ``HF_TOKEN``; :func:`load_env`
makes them visible to every module that reads ``os.environ``.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Optional, Union

logger = logging.getLogger(__name__)

#: Repository root (this file lives in ``<repo>/MAD/Creds/``).
REPO_ROOT = Path(__file__).resolve().parents[2]
#: The optional, git-ignored file with the user's own credentials.
ENV_FILE = REPO_ROOT / ".env"

_GEMINI_VARS = ("GOOGLE_API_KEYS", "GOOGLE_API_KEY", "GEMINI_API_KEY")
_env_loaded = False


class MissingCredentialsError(RuntimeError):
    """A required API key is not configured (or ``api_key_index`` does not select one)."""


def load_env(path: Optional[Union[str, os.PathLike]] = None) -> bool:
    """Load ``KEY=VALUE`` pairs from a ``.env`` file into ``os.environ``.

    Without ``path`` the repository's ``.env`` is loaded, at most once per process.
    Existing environment variables are never overridden. Returns True if a file was read;
    a missing file or a missing python-dotenv installation is not an error.
    """
    global _env_loaded
    if path is None:
        if _env_loaded:
            return False
        _env_loaded = True
        path = ENV_FILE
    path = Path(path)
    if not path.is_file():
        return False
    try:
        from dotenv import load_dotenv
    except ImportError:
        logger.warning("python-dotenv is not installed, so %s is ignored; export the variables "
                       "in the shell instead (pip install python-dotenv).", path.name)
        return False
    return bool(load_dotenv(dotenv_path=path, override=False))


def google_api_keys() -> List[str]:
    """Return the configured Gemini API keys (at least one).

    ``GOOGLE_API_KEYS`` (comma-separated) takes precedence, then ``GOOGLE_API_KEY``, then
    ``GEMINI_API_KEY``. Raises :class:`MissingCredentialsError` when none is set.
    """
    load_env()
    raw = os.environ.get("GOOGLE_API_KEYS", "")
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    if keys:
        return keys
    for var in _GEMINI_VARS[1:]:
        key = os.environ.get(var, "").strip()
        if key:
            return [key]
    raise MissingCredentialsError(
        "No Gemini API key found. Set GOOGLE_API_KEYS (one or more comma-separated keys) or "
        "GOOGLE_API_KEY / GEMINI_API_KEY in the environment, or in a .env file at the repository "
        "root (see .env.example).")


def google_api_key(index: int = 0) -> str:
    """Return the Gemini key number ``index`` (0-based) of :func:`google_api_keys`."""
    keys = google_api_keys()
    if not 0 <= int(index) < len(keys):
        raise MissingCredentialsError(
            f"api_key_index={index} is out of range: {len(keys)} Gemini API key(s) are configured "
            "(GOOGLE_API_KEYS is a comma-separated list; indices start at 0).")
    return keys[int(index)]


def openai_api_key() -> str:
    """Return ``OPENAI_API_KEY`` (needed only for the GPT-5.4-nano cross-backbone runs)."""
    load_env()
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise MissingCredentialsError(
            "No OpenAI API key found. Set OPENAI_API_KEY in the environment or in a .env file at "
            "the repository root (see .env.example); it is only needed for gpt-5.4-nano.")
    return key
