"""Phase 1 of AIM: run the structured baseline agent over one dataset.

For every selected instance, a single baseline agent makes exactly ONE LLM call: no repeated
sampling, no extra queries and no retry when the answer cannot be parsed. The call carries the
question, the options of a multiple-choice question (rendered ``A) ...``) and the full media
input: the image, the audio recording or the video. It never carries gold answers, rationales,
hints or lectures. The prompts are defined in :mod:`Configs.phase1_prompts`:

* ``--prompt structured`` (default). The response is parsed into the :mod:`aim.phase1_schema`
  output: an initial chain-of-thought answer with a self-reported confidence, a self-critique
  with a missing-evidence statement, and up to three task-dependent modality summaries (image
  regions, audio segments or spatio-temporal video clips) with captions and confidences.
* ``--prompt cot`` (ablation): plain chain of thought, ``{"reasoning", "answer"}`` only.

Decoding goes through :func:`utils.llm.get_backend`: Gemini 2.5 Flash by default, temperature
0.0, at most 512 output tokens and thinking disabled. ``--model gpt-5.4-nano`` accepts text and
images only, so it is refused at start-up for Audio-QA and Video-QA datasets.

Output: one JSON record per instance at ``<output_dir>/<model>/<prompt>/<dataset>/<id>.json``,
by default under ``<repo>/outputs/phase1``. A record holds every Instance field (media paths
relative to ``$AIM_DATA_ROOT``) plus ``model``, ``prompt``, ``raw_response``, ``phase1`` (structured
prompt) or ``cot`` (CoT prompt), ``parse_ok``, ``tokens`` and ``latency_s``. Missing numbers are
written as JSON ``null``, never ``NaN``. A failed call writes an error record (the same fields,
``raw_response`` empty, zero tokens and an extra ``"error"`` message) and the run continues.
Runs are resumable: existing records are skipped unless ``--overwrite`` is given, while error
records and unreadable files are attempted again.

Usage, from inside ``MAD/``::

    python SingleRun.py --dataset Visual7W --split aux --workers 8
    python SingleRun.py --dataset GQA --split eval
    python SingleRun.py --dataset NextQA --split eval --prompt cot          # chain-of-thought ablation
    python SingleRun.py --dataset VQAv2 --split eval --model gpt-5.4-nano   # VQA datasets only

The exit status is 0 when every instance has a record, 1 when some calls failed (run the same
command again to retry them) and 2 for start-up errors.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

MAD_DIR = Path(__file__).resolve().parent
REPO_ROOT = MAD_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aim.config import DEFAULT_MODEL, DEFAULT_SEED, MODEL_PROVIDERS, X_MODALITY, family_of  # noqa: E402
from aim.phase1_schema import parse_cot_output, parse_phase1_output  # noqa: E402
from Configs.phase1_prompts import PROMPT_TYPES, build_prompt  # noqa: E402
from Creds.LLMCreds import MissingCredentialsError, load_env  # noqa: E402
from DataLoaders.registry import SPLITS, dataset_names, load_instances  # noqa: E402
from utils.llm import (TOKEN_KEYS, LLMCallError, UnsupportedModalityError, data_root,  # noqa: E402
                       empty_tokens, ensure_modalities_supported, get_backend, sum_tokens)

logger = logging.getLogger("SingleRun")

DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs" / "phase1"
#: Finish reasons that mean the response hit the output-token maximum (Gemini, OpenAI).
_TRUNCATED = frozenset({"MAX_TOKENS", "length"})


# ---------------------------------------------------------------------------
# Messages and records
# ---------------------------------------------------------------------------
def build_messages(instance: Mapping[str, Any], prompt: str = "structured") -> tuple:
    """Return ``(messages, system)`` for the single Phase-1 call of ``instance``.

    The user turn holds the full media file (``{"image" | "audio" | "video": path}``) followed by
    the prompt text, in the message format of :mod:`utils.llm`.
    """
    system, text = build_prompt(instance, prompt)
    kind = X_MODALITY[instance["family"]]
    path = (instance.get("media") or {}).get(kind)
    if not path:
        raise ValueError(f"{instance.get('dataset')}/{instance.get('id')}: no {kind} file in 'media'")
    return [{"role": "user", "parts": [{kind: str(path)}, {"text": text}]}], system


def record_path(output_dir: Path, model: str, prompt: str, dataset: str, instance_id: str) -> Path:
    """``<output_dir>/<model>/<prompt>/<dataset>/<id>.json``; the id must be a plain file name."""
    instance_id = str(instance_id)
    if instance_id in ("", ".", "..") or "/" in instance_id or "\\" in instance_id:
        raise ValueError(f"Instance id {instance_id!r} cannot be used as a file name")
    return Path(output_dir) / model / prompt / dataset / f"{instance_id}.json"


def relative_media(media: Mapping[str, Any], root: Path) -> Dict[str, str]:
    """Media paths relative to the data root (POSIX separators), so no machine path is stored."""
    out: Dict[str, str] = {}
    for kind, raw in media.items():
        path = Path(str(raw))
        if not path.is_absolute():
            out[kind] = path.as_posix()
            continue
        try:
            rel = os.path.relpath(path, root)
        except ValueError:  # another drive on Windows
            rel = os.pardir
        if rel == os.pardir or rel.startswith(os.pardir + os.sep):
            raise ValueError(f"Media file {path.name!r} is not under $AIM_DATA_ROOT; Phase-1 records "
                             "store media paths relative to the data root")
        out[kind] = Path(rel).as_posix()
    return out


def _base_record(instance: Mapping[str, Any], model: str, prompt: str, root: Path) -> Dict[str, Any]:
    record = dict(instance)
    record["media"] = relative_media(instance["media"], root)
    record["model"] = model
    record["prompt"] = prompt
    return record


def make_record(instance: Mapping[str, Any], *, model: str, prompt: str, raw_response: str,
                tokens: Mapping[str, Any], latency_s: float, root: Path) -> Dict[str, Any]:
    """Phase-1 record of a completed call; the response is parsed with :mod:`aim.phase1_schema`."""
    record = _base_record(instance, model, prompt, root)
    record["raw_response"] = raw_response
    if prompt == "structured":
        parsed = parse_phase1_output(raw_response, instance["family"])
        record["phase1"], record["cot"] = parsed["phase1"], None
    else:
        parsed = parse_cot_output(raw_response)
        record["phase1"], record["cot"] = None, parsed["cot"]
    record["parse_ok"] = bool(parsed["parse_ok"])
    record["tokens"] = {key: int(tokens.get(key) or 0) for key in TOKEN_KEYS}
    record["latency_s"] = round(float(latency_s), 3)
    return record


def make_error_record(instance: Mapping[str, Any], *, model: str, prompt: str, error: str,
                      latency_s: float, root: Path) -> Dict[str, Any]:
    """Record of a failed call: the Phase-1 record fields with no output, plus ``"error"``."""
    record = _base_record(instance, model, prompt, root)
    record.update(raw_response="", phase1=None, cot=None, parse_ok=False, tokens=empty_tokens(),
                  latency_s=round(float(latency_s), 3), error=error)
    return record


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats (e.g. a missing confidence) by None so the file is strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def write_record(path: Path, record: Mapping[str, Any]) -> None:
    """Write ``record`` atomically (temporary file + rename), so an interrupted run leaves no partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(_json_safe(record), fh, ensure_ascii=False, indent=2, allow_nan=False)
            fh.write("\n")
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def is_done(path: Path) -> bool:
    """True if ``path`` holds a readable record of a completed call (error records are retried)."""
    if not path.is_file():
        return False
    try:
        with open(path, encoding="utf-8") as fh:
            record = json.load(fh)
    except (OSError, ValueError):
        logger.warning("%s is unreadable and will be recomputed", path.name)
        return False
    return isinstance(record, dict) and "error" not in record


def _scrub(message: str, root: Path) -> str:
    """Remove machine-specific path prefixes from an error message before it is stored."""
    for prefix, placeholder in ((str(root), "$AIM_DATA_ROOT"), (str(REPO_ROOT), "<repo>"),
                                (os.path.expanduser("~"), "~")):
        if prefix and prefix not in (os.sep, "~"):
            message = message.replace(prefix, placeholder)
    return message


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------
def run_instance(instance: Mapping[str, Any], backend, *, model: str, prompt: str, path: Path,
                 root: Path) -> Dict[str, Any]:
    """Make the single Phase-1 call of ``instance``, write its record and return a status dict."""
    messages, system = build_messages(instance, prompt)
    name = f"{instance['dataset']}/{instance['id']}"
    start = time.perf_counter()
    try:
        text, tokens = backend.generate(messages, system=system)
    except (LLMCallError, ValueError, OSError) as exc:  # failed request or unusable media file
        error = _scrub(f"{type(exc).__name__}: {exc}", root)
        logger.error("%s: call failed (%s)", name, error)
        write_record(path, make_error_record(instance, model=model, prompt=prompt, error=error,
                                             latency_s=time.perf_counter() - start, root=root))
        return {"status": "error", "tokens": empty_tokens()}
    latency = time.perf_counter() - start
    if getattr(backend, "last_finish_reason", None) in _TRUNCATED:
        logger.warning("%s: the response reached the output-token maximum and may be truncated", name)
    record = make_record(instance, model=model, prompt=prompt, raw_response=text, tokens=tokens,
                         latency_s=latency, root=root)
    write_record(path, record)
    if not record["parse_ok"]:
        logger.warning("%s: response is not a JSON object (kept with parse_ok=false)", name)
    return {"status": "ok" if record["parse_ok"] else "parse_failed", "tokens": record["tokens"],
            "latency_s": record["latency_s"]}


def read_ids(path: str) -> List[str]:
    """Instance ids from ``path``: a JSON list, or one id per line (blank lines and ``#`` comments ignored)."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if isinstance(data, list):
        ids = [str(item).strip() for item in data]
    else:
        ids = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    if not ids:
        raise ValueError(f"{path}: the id file lists no instance ids")
    return ids


def run(args: argparse.Namespace) -> Dict[str, Any]:
    """Run Phase 1 for ``args.dataset``; returns the run summary (also logged)."""
    family = family_of(args.dataset)
    # GPT-5.4-nano has no audio/video input: refuse before credentials or data are touched.
    ensure_modalities_supported(args.model, [X_MODALITY[family]])
    if args.workers < 1:
        raise ValueError("--workers must be at least 1")
    load_env()  # .env may set AIM_DATA_ROOT, which the data loaders read
    backend = get_backend(args.model, api_key_index=args.api_key_index)
    ids = read_ids(args.ids) if args.ids else None
    instances = load_instances(args.dataset, args.split, limit=args.limit, seed=args.seed, ids=ids)
    root = data_root()
    out_dir = Path(args.output_dir) / args.model / args.prompt / args.dataset
    jobs = []
    for inst in instances:
        # Fail before any call if a prompt cannot be built or a media path cannot be stored.
        build_messages(inst, args.prompt)
        relative_media(inst["media"], root)
        path = record_path(args.output_dir, args.model, args.prompt, args.dataset, inst["id"])
        if args.overwrite or not is_done(path):
            jobs.append((inst, path))
    logger.info("Phase 1 | %s (%s, %s) | model %s | prompt %s | %d selected, %d done, %d to run | %s",
                args.dataset, args.split, family, args.model, args.prompt, len(instances),
                len(instances) - len(jobs), len(jobs), out_dir)

    results: List[Dict[str, Any]] = []
    lock = threading.Lock()
    step = max(1, len(jobs) // 20)

    def work(inst: Mapping[str, Any], path: Path) -> Dict[str, Any]:
        result = run_instance(inst, backend, model=args.model, prompt=args.prompt, path=path, root=root)
        with lock:
            results.append(result)
            if len(results) % step == 0 or len(results) == len(jobs):
                logger.info("%d/%d instances processed", len(results), len(jobs))
        return result

    if args.workers == 1:
        for inst, path in jobs:
            work(inst, path)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(work, inst, path) for inst, path in jobs]):
                future.result()  # re-raise unexpected errors

    latencies = [r["latency_s"] for r in results if "latency_s" in r]
    summary = {
        "dataset": args.dataset, "split": args.split, "family": family, "model": args.model,
        "prompt": args.prompt, "selected": len(instances), "skipped": len(instances) - len(jobs),
        "processed": len(results),
        "ok": sum(r["status"] == "ok" for r in results),
        "parse_failed": sum(r["status"] == "parse_failed" for r in results),
        "errors": sum(r["status"] == "error" for r in results),
        "tokens": sum_tokens(r["tokens"] for r in results),
        "mean_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "output_dir": str(out_dir),
    }
    logger.info("Summary | %d selected | %d skipped (already done) | %d ok | %d unparsable | %d failed | "
                "%d tokens (%d prompt, %d completion) | mean latency %s s",
                summary["selected"], summary["skipped"], summary["ok"], summary["parse_failed"],
                summary["errors"], summary["tokens"]["total_tokens"], summary["tokens"]["prompt_tokens"],
                summary["tokens"]["completion_tokens"], summary["mean_latency_s"])
    if summary["errors"]:
        logger.warning("%d call(s) failed and were written as error records; run the same command "
                       "again to retry them", summary["errors"])
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="SingleRun.py",
        description="Phase 1 of AIM: one structured baseline call per instance.")
    parser.add_argument("--dataset", required=True, choices=dataset_names(),
                        help="dataset key, e.g. GQA, Clotho, NextQA (auxiliary: Visual7W, CLEVR, AudioMCQ, VideoMME)")
    parser.add_argument("--split", required=True, choices=SPLITS,
                        help="'aux' for the router-training datasets, 'eval' for the benchmarks")
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODEL_PROVIDERS),
                        help="LLM backbone (gpt-5.4-nano takes text and images only: VQA datasets)")
    parser.add_argument("--prompt", default="structured", choices=PROMPT_TYPES,
                        help="'structured' (default) or the plain chain-of-thought ablation prompt 'cot'")
    parser.add_argument("--limit", type=int, default=None, help="process only the first N selected instances")
    parser.add_argument("--ids", default=None, metavar="FILE",
                        help="file with the instance ids to run (JSON list or one id per line)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="instance-selection seed; keep the default so that Phase 1 and the debates "
                             "select the same instances")
    parser.add_argument("--overwrite", action="store_true", help="recompute instances that already have a record")
    parser.add_argument("--workers", type=int, default=1, help="number of parallel LLM calls")
    parser.add_argument("--api_key_index", type=int, default=0,
                        help="index into the comma-separated GOOGLE_API_KEYS (0 for gpt-5.4-nano)")
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR),
                        help="root of the Phase-1 records (default: <repo>/outputs/phase1)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        summary = run(args)
    except (UnsupportedModalityError, MissingCredentialsError, FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
