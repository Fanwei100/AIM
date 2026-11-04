"""Media tools of the debate engine: image RoIs, audio segments, spatio-temporal video clips and
temporal compression of the routed audio/video evidence.

In task-dependent modality interaction (X) the agents exchange evidence cut from the original input:
image regions (VQA), audio segments (Audio-QA) or spatio-temporal video clips (Video-QA). For Audio-QA
and Video-QA the routed evidence is additionally compressed in time by a factor ``r``
(``aim.config.compression_ratio(dataset)``: 2.5 for Clotho and IntentQA, 1 elsewhere):

* :func:`clip_audio` cuts ``[start, end]`` from a recording and, if ``r > 1``, resamples the segment
  with SciPy's Fourier method (``scipy.signal.resample``) to ``round(n / r)`` samples, written at the
  ORIGINAL sample rate. The segment therefore lasts ``(end - start) / r`` seconds.
* :func:`clip_video` crops the box and trims ``[start, end]`` with FFmpeg. If ``r > 1`` it subsamples the
  frames (``setpts=(PTS-STARTPTS)/r`` followed by an ``fps`` filter at the source frame rate) so that the
  clip lasts ``(end - start) / r`` seconds, extracts the clip's audio track, resamples it with the same
  SciPy routine and muxes both streams into one synchronised clip.
* :func:`crop_image` is the single crop tool shared by every method and baseline; it delegates to
  :func:`utils.llm.render_crop`, which the backends also use to render
  ``{"image_crop": (path, box)}`` parts. Boxes are ``[x1, y1, x2, y2]`` normalised to [0, 1].

Clip files are written under the ``out_dir`` given by the caller (the debate engine uses
``outputs/clips/<dataset>/``). File names are deterministic and unique: source name, a short hash of the
source path, box, times and ``r``. An existing clip with the same name is reused. FFmpeg is found on
``PATH`` (or through the optional ``imageio-ffmpeg`` package); ffprobe is not needed. Usage, from
inside ``MAD/``::

    from utils.media import clip_audio, clip_video, crop_image
"""
from __future__ import annotations

import functools
import hashlib
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

from utils.llm import data_root, render_crop, resolve_media_path, validate_box

logger = logging.getLogger(__name__)

__all__ = [
    "MediaError", "FFmpegNotFoundError", "MediaInfo", "crop_image", "ffmpeg_executable", "probe_media",
    "parse_ffmpeg_info", "check_ratio", "resample_audio", "clip_name", "clip_audio", "clip_video",
]

PathLike = Union[str, os.PathLike]

#: Seconds after which a single FFmpeg call is aborted.
FFMPEG_TIMEOUT_S = 600
#: Box that covers the whole frame (no spatial crop).
FULL_FRAME = (0.0, 0.0, 1.0, 1.0)


class MediaError(RuntimeError):
    """A clip could not be produced, e.g. a segment outside the media or an unreadable file."""


class FFmpegNotFoundError(RuntimeError):
    """FFmpeg is required (video clips, audio formats libsndfile cannot read) but was not found."""


# ---------------------------------------------------------------------------
# Image RoIs
# ---------------------------------------------------------------------------
def crop_image(path: PathLike, box: Sequence[float]):
    """The region ``box`` = [x1, y1, x2, y2] (normalised to [0, 1]) of the image at ``path`` as a PIL image.

    Pixel bounds use the shared rounding of :func:`utils.llm.box_to_pixels` (floor for the left/top
    edge, ceil for the right/bottom edge, at least one pixel). Pixel or percentage boxes raise ValueError.
    """
    return render_crop(path, box)


# ---------------------------------------------------------------------------
# FFmpeg discovery and probing (no ffprobe dependency)
# ---------------------------------------------------------------------------
def ffmpeg_executable() -> str:
    """Path of the ``ffmpeg`` binary: ``PATH`` first, then the optional ``imageio-ffmpeg`` package."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # optional pip-installable FFmpeg binary
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001 - any failure means "not available"
        exe = None
    if exe and os.path.isfile(exe):
        return exe
    raise FFmpegNotFoundError(
        "FFmpeg was not found. Video clips (Video-QA, interaction X) need the ffmpeg binary: install it "
        "with your package manager (e.g. `conda install -c conda-forge ffmpeg`, `apt install ffmpeg`, "
        "`brew install ffmpeg`) or `pip install imageio-ffmpeg`, and make sure `ffmpeg` is on PATH.")


@dataclass(frozen=True)
class MediaInfo:
    """Container facts parsed from ``ffmpeg -i`` (None when FFmpeg does not report them)."""

    duration: Optional[float]
    has_video: bool
    has_audio: bool
    fps: Optional[float]
    sample_rate: Optional[int]


_DURATION = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_STREAM = re.compile(r"^\s*Stream #\d+:\d+.*?:\s*(Video|Audio):\s*(.*)$", re.MULTILINE)
_RATE = re.compile(r"(\d+(?:\.\d+)?)(k?)\s+(fps|tbr)\b")
_HZ = re.compile(r"(\d+)\s+Hz")


def parse_ffmpeg_info(stderr: str) -> MediaInfo:
    """Parse the stream report that ``ffmpeg -i <file>`` prints to stderr."""
    match = _DURATION.search(stderr)
    duration = None
    if match:
        hours, minutes, seconds = match.groups()
        duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    fps = sample_rate = None
    has_video = has_audio = False
    for kind, desc in _STREAM.findall(stderr):
        if kind == "Video" and "attached pic" not in desc and not has_video:
            has_video = True
            rates = {unit: float(value) * (1000 if k else 1) for value, k, unit in _RATE.findall(desc)}
            fps = rates.get("fps") or rates.get("tbr")
        elif kind == "Audio" and not has_audio:
            has_audio = True
            hz = _HZ.search(desc)
            sample_rate = int(hz.group(1)) if hz else None
    return MediaInfo(duration, has_video, has_audio, fps, sample_rate)


def probe_media(path: PathLike) -> MediaInfo:
    """Duration, streams, frame rate and sample rate of a media file, read from ``ffmpeg -i``."""
    src = resolve_media_path(path)
    try:
        proc = subprocess.run([ffmpeg_executable(), "-hide_banner", "-nostdin", "-i", str(src)],
                              capture_output=True, text=True, errors="replace", timeout=FFMPEG_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"ffmpeg timed out while reading {src.name}") from exc
    info = parse_ffmpeg_info(proc.stderr)
    if not (info.has_video or info.has_audio):
        lines = [ln for ln in proc.stderr.strip().splitlines() if ln.strip()]
        raise MediaError(f"ffmpeg cannot read {src.name}: {lines[-1] if lines else 'no streams found'}")
    return info


def _run_ffmpeg(args: Sequence[str], what: str) -> None:
    cmd = [ffmpeg_executable(), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *args]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=FFMPEG_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        raise MediaError(f"ffmpeg timed out ({what})") from exc
    if proc.returncode != 0:
        tail = " | ".join(proc.stderr.strip().splitlines()[-3:])
        raise MediaError(f"ffmpeg failed ({what}, exit code {proc.returncode}): {tail}")


@functools.lru_cache(maxsize=None)
def _video_codec_args(ffmpeg: str) -> Tuple[str, ...]:
    """H.264 (libx264) when the FFmpeg build has it, else the built-in MPEG-4 Part 2 encoder."""
    proc = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-encoders"], capture_output=True, text=True,
                          errors="replace", timeout=FFMPEG_TIMEOUT_S)
    if "libx264" in proc.stdout:
        return ("-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p")
    logger.warning("This FFmpeg build has no libx264; video clips are encoded with mpeg4 instead")
    return ("-c:v", "mpeg4", "-q:v", "3", "-pix_fmt", "yuv420p")


# ---------------------------------------------------------------------------
# Temporal compression
# ---------------------------------------------------------------------------
def check_ratio(r: Any) -> float:
    """Validate a compression ratio: a finite number >= 1 (1 = no compression)."""
    try:
        value = float(r)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid compression ratio {r!r}") from None
    if not math.isfinite(value) or value < 1.0:
        raise ValueError(f"The compression ratio must be a finite number >= 1, got {r!r}")
    return value


def resample_audio(samples, r: float):
    """Fourier-resample ``samples`` (time on axis 0) to ``round(n / r)`` samples (``scipy.signal.resample``).

    Played back at the original sample rate, the result lasts ``1 / r`` of the input.
    ``r == 1`` returns the input unchanged.
    """
    import numpy as np

    r = check_ratio(r)
    samples = np.asarray(samples)
    if r == 1.0:
        return samples
    try:
        from scipy.signal import resample
    except ImportError as exc:  # pragma: no cover - scipy is a core dependency
        raise ImportError("Temporal compression needs SciPy: pip install scipy") from exc
    n = samples.shape[0]
    return resample(samples, max(1, int(round(n / r))), axis=0)


# ---------------------------------------------------------------------------
# Clip names
# ---------------------------------------------------------------------------
def _source_hash(src: Path) -> str:
    """Short hash of the source path (relative to $AIM_DATA_ROOT when below it, so names are portable)."""
    real = Path(os.path.realpath(src))
    try:
        key = real.relative_to(os.path.realpath(data_root())).as_posix()
    except ValueError:
        key = real.as_posix()
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]


def clip_name(src: PathLike, suffix: str, *, start: float, end: float, r: float,
              box: Optional[Sequence[float]] = None) -> str:
    """Deterministic file name of a clip: ``<stem>_<hash>[_b<x1>-<y1>-<x2>-<y2>]_t<start>-<end>_r<r><suffix>``."""
    src = Path(src)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", src.stem)[:60].strip("-.") or "media"
    parts = [stem, _source_hash(src)]
    if box is not None:
        parts.append("b" + "-".join(f"{float(v):.4f}" for v in box))
    parts.append(f"t{float(start):.3f}-{float(end):.3f}")
    parts.append(f"r{check_ratio(r):g}")
    return "_".join(parts) + suffix


def _check_times(start: Any, end: Any) -> Tuple[float, float]:
    """Validate a segment: finite seconds with end > start; times are rounded to milliseconds."""
    try:
        s, e = float(start), float(end)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid segment [{start!r}, {end!r}]: times must be numbers (seconds)") from None
    if not (math.isfinite(s) and math.isfinite(e)):
        raise ValueError(f"Invalid segment [{start!r}, {end!r}]: times must be finite")
    s, e = round(max(0.0, s), 3), round(e, 3)
    if e <= s:
        raise ValueError(f"Invalid segment [{start!r}, {end!r}]: expected end > start >= 0")
    return s, e


def _clamp_to_duration(start: float, end: float, duration: Optional[float], name: str) -> Tuple[float, float]:
    if duration is not None and duration > 0:
        if start >= duration:
            raise MediaError(f"Segment [{start:.3f}, {end:.3f}] s starts after the end of {name} ({duration:.3f} s)")
        end = min(end, duration)
    return start, end


# ---------------------------------------------------------------------------
# Audio segments (Audio-QA; also the audio track of video clips)
# ---------------------------------------------------------------------------
def _soundfile():
    try:
        import soundfile
    except ImportError as exc:  # pragma: no cover - soundfile is a core dependency
        raise ImportError("Audio clips need the soundfile package: pip install soundfile") from exc
    return soundfile


def _read_window(src: Path, start: float, end: float):
    """Samples (frames x channels, float64), sample rate and subtype of ``[start, end]`` of ``src``."""
    sf = _soundfile()
    try:
        info = sf.info(str(src))
    except RuntimeError:          # format libsndfile cannot read (e.g. .m4a): decode with FFmpeg
        info = None
    if info is not None:
        sr = int(info.samplerate)
        start, end = _clamp_to_duration(start, end, info.frames / sr if sr else None, src.name)
        first = int(round(start * sr))
        last = min(int(info.frames), int(round(end * sr)))
        if last <= first:
            raise MediaError(f"Segment [{start:.3f}, {end:.3f}] s of {src.name} is empty")
        data, _ = sf.read(str(src), start=first, stop=last, dtype="float64", always_2d=True)
        return data, sr, info.subtype
    start, end = _clamp_to_duration(start, end, probe_media(src).duration, src.name)
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "window.wav"
        _run_ffmpeg(["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(src), "-vn",
                     "-c:a", "pcm_s16le", str(wav)], f"decoding {src.name}")
        data, sr = sf.read(str(wav), dtype="float64", always_2d=True)
    if len(data) == 0:
        raise MediaError(f"Segment [{start:.3f}, {end:.3f}] s of {src.name} is empty")
    return data, int(sr), "PCM_16"


def _write_wav(path: Path, data, sample_rate: int, subtype: str) -> None:
    """Write WAV at ``sample_rate``; integer subtypes are clipped to [-1, 1] first (no wrap-around)."""
    import numpy as np

    sf = _soundfile()
    if not subtype or not sf.check_format("WAV", subtype):
        subtype = "PCM_16"
    if subtype not in ("FLOAT", "DOUBLE"):
        data = np.clip(data, -1.0, 1.0)
    sf.write(str(path), data, int(sample_rate), subtype=subtype, format="WAV")


def _publish(tmp_file: Path, out: Path) -> str:
    os.replace(tmp_file, out)    # atomic: parallel workers never see a partial clip
    return str(out)


def clip_audio(path: PathLike, start: float, end: float, r: float, out_dir: PathLike) -> str:
    """Cut ``[start, end]`` (seconds) from an audio file and compress it in time by a factor ``r``.

    The segment is clamped to the recording. If ``r > 1`` its ``n`` samples are Fourier-resampled to
    ``round(n / r)`` samples and written at the original sample rate, so the WAV clip lasts
    ``(end - start) / r`` seconds. Returns the path of the WAV clip in ``out_dir`` (reused if it exists).

    Raises ValueError (bad times or ``r < 1``), MediaError (segment outside the recording, unreadable
    file) and FileNotFoundError (missing source).
    """
    src = resolve_media_path(path)
    r = check_ratio(r)
    start, end = _check_times(start, end)
    out_dir = Path(out_dir)
    out = out_dir / clip_name(src, ".wav", start=start, end=end, r=r)
    if out.is_file():
        return str(out)
    data, sample_rate, subtype = _read_window(src, start, end)
    data = resample_audio(data, r)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".tmp_") as tmp:
        tmp_file = Path(tmp) / out.name
        _write_wav(tmp_file, data, sample_rate, subtype)
        return _publish(tmp_file, out)


# ---------------------------------------------------------------------------
# Spatio-temporal video clips (Video-QA)
# ---------------------------------------------------------------------------
def _num(value: float) -> str:
    return f"{value:.6f}"


def _crop_filter(box: Sequence[float]) -> Optional[str]:
    """FFmpeg crop with the pixel rounding of :func:`utils.llm.box_to_pixels`, evaluated on the decoded
    frame size (``iw`` x ``ih``); None for the full frame."""
    x1, y1, x2, y2 = box
    if (x1, y1, x2, y2) == FULL_FRAME:
        return None
    left = f"min(iw-1,floor(iw*{_num(x1)}+1e-9))"
    top = f"min(ih-1,floor(ih*{_num(y1)}+1e-9))"
    width = f"max(1,min(iw,ceil(iw*{_num(x2)}-1e-9))-{left})"
    height = f"max(1,min(ih,ceil(ih*{_num(y2)}-1e-9))-{top})"
    return f"crop=w='{width}':h='{height}':x='{left}':y='{top}'"


def clip_video(path: PathLike, box: Optional[Sequence[float]], start: float, end: float, r: float,
               out_dir: PathLike) -> str:
    """Cut a spatio-temporal clip (box x [start, end]) from a video and compress it in time by ``r``.

    FFmpeg crops ``box`` ([x1, y1, x2, y2] normalised to [0, 1]; None = full frame; frames are padded by
    at most one pixel to even sizes for H.264) and trims ``[start, end]`` (clamped to the video). If
    ``r > 1`` the frames are subsampled (``setpts=(PTS-STARTPTS)/r`` + ``fps`` at the source frame rate)
    so that the clip lasts ``(end - start) / r`` seconds, and the audio track of the window is extracted,
    Fourier-resampled by ``r`` with :func:`resample_audio` and muxed back (AAC), giving one synchronised
    clip. A source without an audio stream yields a silent clip. Returns the MP4 path in ``out_dir``.

    Raises ValueError (bad box, times or ``r``), MediaError (segment outside the video, FFmpeg failure),
    FFmpegNotFoundError and FileNotFoundError.
    """
    src = resolve_media_path(path)
    r = check_ratio(r)
    box = FULL_FRAME if box is None else tuple(round(v, 4) for v in validate_box(box))
    start, end = _check_times(start, end)
    out_dir = Path(out_dir)
    out = out_dir / clip_name(src, ".mp4", start=start, end=end, r=r, box=box)
    if out.is_file():
        return str(out)
    ffmpeg = ffmpeg_executable()
    info = probe_media(src)
    if not info.has_video:
        raise MediaError(f"{src.name} has no video stream")
    start, end = _clamp_to_duration(start, end, info.duration, src.name)
    window = ["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(src)]
    filters = [f for f in (_crop_filter(box),) if f]
    filters.append("pad=w='ceil(iw/2)*2':h='ceil(ih/2)*2'")
    if r > 1.0:
        rate = f"{info.fps:.6g}" if info.fps else "source_fps"
        filters += [f"setpts=(PTS-STARTPTS)/{r:g}", f"fps={rate}"]
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".tmp_") as tmp_dir:
        tmp = Path(tmp_dir)
        video_only = tmp / "video.mp4"
        _run_ffmpeg([*window, "-map", "0:v:0", "-an", "-vf", ",".join(filters),
                     *_video_codec_args(ffmpeg), str(video_only)], f"cutting the video clip of {src.name}")
        if not info.has_audio:
            return _publish(video_only, out)
        track = tmp / "track.wav"
        _run_ffmpeg([*window, "-map", "0:a:0", "-vn", "-c:a", "pcm_s16le", str(track)],
                    f"extracting the audio track of {src.name}")
        if r > 1.0:
            sf = _soundfile()
            data, sample_rate = sf.read(str(track), dtype="float64", always_2d=True)
            if len(data):
                _write_wav(track, resample_audio(data, r), sample_rate, "PCM_16")
        muxed = tmp / out.name
        _run_ffmpeg(["-i", str(video_only), "-i", str(track), "-map", "0:v:0", "-map", "1:a:0",
                     "-c:v", "copy", "-c:a", "aac", "-shortest", str(muxed)], f"muxing the clip of {src.name}")
        return _publish(muxed, out)
