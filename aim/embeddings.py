"""Frozen encoders and the media-embedding cache of Phase 2.

"We use all-MiniLM-L6-v2 for text embeddings and CLIP ViT-B/32 for image embeddings ... For VQA,
we embed the full image and each of the up to three proposed regions ... For Audio-QA, we use
wav2vec2-base to encode the full recording and up to three proposed segments at 16 kHz ... For
Video-QA, we use X3D-M to encode the video ... use batch sizes of 64, 32, and 4 for text, image,
and audio encoding, respectively."

* :class:`TextEncoder`  — all-MiniLM-L6-v2 sentence embeddings, L2-normalised, batch 64.
* :class:`ImageEncoder` — CLIP ViT-B/32 image features, L2-normalised, batch 32; regions are
  crops of the normalised boxes [x1, y1, x2, y2].
* :class:`AudioEncoder` — wav2vec2-base at 16 kHz mono, batch 4; the last hidden states are
  mean-pooled over the valid frames of each input only (zero padding is excluded).
* :class:`VideoEncoder` — X3D-M from ``torch.hub`` (facebookresearch/pytorchvideo), 2048-d pooled
  features before the classifier; 16 frames uniformly sampled from the window, short side scaled
  to 256, centre crop 256, mean 0.45 / std 0.225 (the model card's x3d_m transform). A
  spatio-temporal clip is the region box cropped from every frame of its [start, end] window.

:func:`embed_media` returns ``{id: {"full": vec, "regions": [vec | None, ...]}}`` with one entry
per Phase-1 region (``None`` when a region cannot be encoded, e.g. a segment outside the
recording). Vectors are cached on disk, one ``.npz`` file per item under ``cache_dir``, keyed by a
SHA-256 hash of (media path, file size, region, model and preprocessing) — never by a workbook or
dataset name — so moved regions are re-encoded and unchanged items are reused.

Heavy dependencies (torch, transformers, sentence-transformers, PyAV / OpenCV, librosa) are
imported lazily inside the encoders; relative media paths are resolved under ``$AIM_DATA_ROOT``
(default ``<repo>/data``).
"""
from __future__ import annotations

import hashlib
import importlib
import json
import logging
import math
import os
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from aim.config import (AUDIO_ENCODER, AUDIO_SAMPLE_RATE, BATCH_SIZES, FAMILIES, IMAGE_ENCODER, TEXT_ENCODER,
                        VIDEO_ENCODER, X_MODALITY)
from aim.phase1_schema import normalise_output

LOG = logging.getLogger(__name__)

DATA_ROOT_ENV = "AIM_DATA_ROOT"
_REPO_ROOT = Path(__file__).resolve().parents[1]

#: X3D-M inference transform of the PyTorchVideo model card for torch.hub "x3d_m".
X3D_NUM_FRAMES = 16
X3D_SIDE_SIZE = 256
X3D_CROP_SIZE = 256
X3D_MEAN: Tuple[float, float, float] = (0.45, 0.45, 0.45)
X3D_STD: Tuple[float, float, float] = (0.225, 0.225, 0.225)
#: Clips per X3D forward pass.
VIDEO_BATCH_SIZE = 4
#: Shortest waveform that wav2vec2-base turns into at least one frame (25 ms at 16 kHz).
MIN_AUDIO_SAMPLES = 400
#: Bump when the preprocessing changes so that old cache entries are not reused.
CACHE_VERSION = 1
#: Items held in memory before an encoder call (bounds memory; encoders batch internally).
_CHUNK_ITEMS = {"vqa": 128, "audio": 32, "video": 16}
#: Decode forward instead of seeking when the next sampled frame is closer than this (seconds).
_SEEK_GAP_S = 2.0


# ---------------------------------------------------------------------------
# Paths and lazy imports
# ---------------------------------------------------------------------------

def data_root() -> Path:
    """Dataset root: ``$AIM_DATA_ROOT`` if set, else ``<repo>/data``."""
    return Path(os.environ.get(DATA_ROOT_ENV) or (_REPO_ROOT / "data"))


def resolve_media_path(path) -> Path:
    """Absolute paths are kept; relative paths are resolved under :func:`data_root`."""
    p = Path(str(path)).expanduser()
    return p if p.is_absolute() else data_root() / p


def _require(module: str, purpose: str, install: str):
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ImportError(f"{purpose} needs the optional dependency '{module}'. "
                          f"Install it with `pip install {install}` (see requirements.txt).") from exc


def _device(device: Optional[str]) -> str:
    if device:
        return device
    torch = _require("torch", "Selecting a device", "torch")
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------

def _image_tag(model: str) -> str:
    return f"{model}|clip-image-features|l2"


def _audio_tag(model: str) -> str:
    return f"{model}|sr{AUDIO_SAMPLE_RATE}|mono|masked-mean"


def _video_tag(model: str) -> str:
    return f"{model}|{X3D_NUM_FRAMES}f-bin-centres|side{X3D_SIDE_SIZE}|crop{X3D_CROP_SIZE}|pooled"


def default_cache_tag(family: str) -> str:
    """Cache tag of the default encoder of ``family`` (model id + preprocessing)."""
    return {"vqa": _image_tag(IMAGE_ENCODER), "audio": _audio_tag(AUDIO_ENCODER),
            "video": _video_tag(VIDEO_ENCODER)}[family]


class TextEncoder:
    """all-MiniLM-L6-v2 sentence embeddings with L2-normalised rows.

    ``encoder(texts) -> ndarray (len(texts), 384)``. The model truncates each text to its maximum
    sequence length (256 word pieces).
    """

    def __init__(self, model: str = TEXT_ENCODER, batch_size: int = BATCH_SIZES["text"],
                 device: Optional[str] = None):
        st = _require("sentence_transformers", "The text encoder (all-MiniLM-L6-v2)", "sentence-transformers")
        self.model_name = model
        self.batch_size = int(batch_size)
        self.device = _device(device)
        self._model = st.SentenceTransformer(model, device=self.device)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        texts = ["" if t is None else str(t) for t in texts]
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        emb = self._model.encode(texts, batch_size=self.batch_size, show_progress_bar=False,
                                 convert_to_numpy=True, normalize_embeddings=True)
        return np.asarray(emb, dtype=np.float32)


class ImageEncoder:
    """CLIP ViT-B/32 image features (``get_image_features``), L2-normalised, batch size 32."""

    def __init__(self, model: str = IMAGE_ENCODER, batch_size: int = BATCH_SIZES["image"],
                 device: Optional[str] = None):
        transformers = _require("transformers", "The image encoder (CLIP ViT-B/32)", "transformers")
        self._torch = _require("torch", "The image encoder (CLIP ViT-B/32)", "torch")
        self.model_name = model
        self.batch_size = int(batch_size)
        self.device = _device(device)
        self.cache_tag = _image_tag(model)
        self._processor = transformers.CLIPImageProcessor.from_pretrained(model)
        self._model = transformers.CLIPModel.from_pretrained(model).to(self.device).eval()
        self.dim = int(self._model.config.projection_dim)

    def __call__(self, images: Sequence[Any]) -> np.ndarray:
        torch = self._torch
        out = []
        with torch.no_grad():
            for start in range(0, len(images), self.batch_size):
                batch = [im.convert("RGB") for im in images[start:start + self.batch_size]]
                pixels = self._processor(images=batch, return_tensors="pt")["pixel_values"].to(self.device)
                feats = self._model.get_image_features(pixel_values=pixels)
                if not isinstance(feats, torch.Tensor):      # releases that return a model output object
                    feats = feats.pooler_output
                feats = torch.nn.functional.normalize(feats, dim=-1)
                out.append(feats.cpu().numpy().astype(np.float32))
        return np.concatenate(out) if out else np.zeros((0, self.dim), dtype=np.float32)


def conv_output_length(n_samples: int, kernels: Sequence[int], strides: Sequence[int]) -> int:
    """Number of wav2vec2 frames produced from ``n_samples`` input samples by the convolutional
    feature encoder (same formula as Hugging Face ``_get_feat_extract_output_lengths``)."""
    length = int(n_samples)
    for kernel, stride in zip(kernels, strides):
        length = (length - int(kernel)) // int(stride) + 1
        if length <= 0:
            return 0
    return length


def masked_mean_pool(hidden: np.ndarray, valid_frames: Sequence[int]) -> np.ndarray:
    """Mean of ``hidden[b, :valid_frames[b]]`` for every batch element (padding frames excluded)."""
    hidden = np.asarray(hidden, dtype=np.float64)
    if hidden.ndim != 3 or hidden.shape[0] != len(valid_frames):
        raise ValueError(f"hidden {hidden.shape} does not match {len(valid_frames)} lengths")
    out = np.zeros((hidden.shape[0], hidden.shape[2]), dtype=np.float64)
    for b, n in enumerate(valid_frames):
        n = min(int(n), hidden.shape[1])
        if n <= 0:
            raise ValueError("An input is too short to produce a wav2vec2 frame")
        out[b] = hidden[b, :n].mean(axis=0)
    return out.astype(np.float32)


class AudioEncoder:
    """wav2vec2-base, last hidden states mean-pooled over the valid frames (16 kHz, batch size 4).

    Inputs are sorted by length before batching, so each batch is padded as little as possible. Each
    input is normalised over its own samples only (``return_attention_mask=True``). Frames produced
    from padding are excluded from the mean. The attention mask is passed to the model only if
    the checkpoint's feature extractor returns one by default. This follows the Hugging Face
    guidance, which says wav2vec2-base checkpoints should be given zero-padded inputs without a mask.
    """

    def __init__(self, model: str = AUDIO_ENCODER, batch_size: int = BATCH_SIZES["audio"],
                 device: Optional[str] = None):
        transformers = _require("transformers", "The audio encoder (wav2vec2-base)", "transformers")
        self._torch = _require("torch", "The audio encoder (wav2vec2-base)", "torch")
        self.model_name = model
        self.batch_size = int(batch_size)
        self.device = _device(device)
        self.cache_tag = _audio_tag(model)
        self._extractor = transformers.Wav2Vec2FeatureExtractor.from_pretrained(model)
        self._model = transformers.Wav2Vec2Model.from_pretrained(model).to(self.device).eval()
        config = self._model.config
        self.kernels = tuple(int(k) for k in config.conv_kernel)
        self.strides = tuple(int(s) for s in config.conv_stride)
        self.dim = int(config.hidden_size)
        self._pass_mask = bool(getattr(self._extractor, "return_attention_mask", False))

    def __call__(self, waveforms: Sequence[np.ndarray]) -> np.ndarray:
        torch = self._torch
        n = len(waveforms)
        out = np.zeros((n, self.dim), dtype=np.float32)
        order = sorted(range(n), key=lambda i: (len(waveforms[i]), i))
        with torch.no_grad():
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                batch = [np.asarray(waveforms[i], dtype=np.float32) for i in idx]
                inputs = self._extractor(batch, sampling_rate=AUDIO_SAMPLE_RATE, padding=True,
                                         return_attention_mask=True, return_tensors="pt")
                kwargs = {"attention_mask": inputs["attention_mask"].to(self.device)} if self._pass_mask else {}
                hidden = self._model(inputs["input_values"].to(self.device), **kwargs).last_hidden_state
                frames = [conv_output_length(len(w), self.kernels, self.strides) for w in batch]
                out[idx] = masked_mean_pool(hidden.cpu().numpy(), frames)
        return out


def short_side_size(height: int, width: int, size: int) -> Tuple[int, int]:
    """(new_height, new_width) after scaling the short side to ``size`` (PyTorchVideo ShortSideScale)."""
    if width < height:
        return int(math.floor(height / width * size)), int(size)
    return int(size), int(math.floor(width / height * size))


class VideoEncoder:
    """X3D-M (``torch.hub.load("facebookresearch/pytorchvideo", "x3d_m")``) clip features.

    The classification projection of the head is replaced by the identity and its softmax is removed,
    so the output is the 2048-d globally pooled feature before the classifier.
    ``encoder(clips) -> ndarray (len(clips), 2048)`` for clips given as uint8 arrays (T, H, W, 3).
    """

    def __init__(self, model: str = VIDEO_ENCODER, batch_size: int = VIDEO_BATCH_SIZE,
                 device: Optional[str] = None):
        torch = _require("torch", "The video encoder (X3D-M)", "torch")
        self._torch = torch
        self.model_name = model
        self.batch_size = int(batch_size)
        self.device = _device(device)
        self.cache_tag = _video_tag(model)
        net = torch.hub.load("facebookresearch/pytorchvideo", model, pretrained=True, trust_repo=True)
        head = net.blocks[-1]
        proj = getattr(head, "proj", None)
        if proj is None or not hasattr(proj, "in_features"):
            raise RuntimeError("Unexpected X3D head: blocks[-1].proj not found")
        self.dim = int(proj.in_features)
        head.proj = torch.nn.Identity()
        if getattr(head, "activation", None) is not None:
            head.activation = None
        self._model = net.to(self.device).eval()
        self._mean = torch.tensor(X3D_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(X3D_STD, dtype=torch.float32).view(1, 3, 1, 1)

    def _transform(self, frames: np.ndarray):
        torch = self._torch
        x = torch.from_numpy(np.ascontiguousarray(frames)).float().div_(255.0).permute(0, 3, 1, 2)
        new_h, new_w = short_side_size(int(x.shape[-2]), int(x.shape[-1]), X3D_SIDE_SIZE)
        x = torch.nn.functional.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)
        top, left = (new_h - X3D_CROP_SIZE) // 2, (new_w - X3D_CROP_SIZE) // 2
        x = x[:, :, top:top + X3D_CROP_SIZE, left:left + X3D_CROP_SIZE]
        x = (x - self._mean) / self._std
        return x.permute(1, 0, 2, 3).contiguous()          # (C, T, H, W)

    def __call__(self, clips: Sequence[np.ndarray]) -> np.ndarray:
        torch = self._torch
        out = []
        with torch.no_grad():
            for start in range(0, len(clips), self.batch_size):
                batch = torch.stack([self._transform(c) for c in clips[start:start + self.batch_size]])
                feats = self._model(batch.to(self.device))
                out.append(feats.reshape(feats.shape[0], -1).cpu().numpy().astype(np.float32))
        return np.concatenate(out) if out else np.zeros((0, self.dim), dtype=np.float32)


# ---------------------------------------------------------------------------
# Media I/O helpers (plain numpy / PIL; no deep-learning dependency)
# ---------------------------------------------------------------------------

def box_to_pixels(box: Sequence[float], width: int, height: int) -> Tuple[int, int, int, int]:
    """Pixel (left, top, right, bottom) of a normalised [x1, y1, x2, y2] box (at least 1 pixel)."""
    x1, y1, x2, y2 = [min(1.0, max(0.0, float(v))) for v in box]
    left = min(max(int(round(x1 * width)), 0), width - 1)
    top = min(max(int(round(y1 * height)), 0), height - 1)
    right = max(left + 1, min(width, int(round(x2 * width))))
    bottom = max(top + 1, min(height, int(round(y2 * height))))
    return left, top, right, bottom


def crop_image(image, box: Sequence[float]):
    """Crop a PIL image with a normalised [x1, y1, x2, y2] box."""
    return image.crop(box_to_pixels(box, *image.size))


def crop_frames(frames: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """Crop every frame of a (T, H, W, 3) array with a normalised [x1, y1, x2, y2] box."""
    left, top, right, bottom = box_to_pixels(box, frames.shape[2], frames.shape[1])
    return frames[:, top:bottom, left:right, :]


def load_audio(path, sample_rate: int = AUDIO_SAMPLE_RATE) -> np.ndarray:
    """Mono float32 waveform at ``sample_rate``. The file is read with soundfile, channels are averaged
    and the signal is resampled polyphase with SciPy. librosa is used only for formats that
    libsndfile cannot read."""
    try:
        soundfile = importlib.import_module("soundfile")
        data, rate = soundfile.read(str(path), dtype="float32", always_2d=True)
        wave = data.mean(axis=1)
    except (ImportError, RuntimeError, OSError, TypeError) as exc:
        try:
            librosa = importlib.import_module("librosa")
        except ImportError:
            raise RuntimeError(f"Cannot read audio file {path} ({exc}); install soundfile or librosa") from exc
        wave, rate = librosa.load(str(path), sr=None, mono=True)
    wave = np.asarray(wave, dtype=np.float32)
    if int(rate) != int(sample_rate):
        from scipy.signal import resample_poly
        g = math.gcd(int(rate), int(sample_rate))
        wave = resample_poly(wave, int(sample_rate) // g, int(rate) // g).astype(np.float32)
    return wave


def slice_audio(wave: np.ndarray, start: float, end: float, sample_rate: int = AUDIO_SAMPLE_RATE) -> np.ndarray:
    """Samples of [start, end] seconds (clipped to the recording)."""
    s = min(max(int(round(float(start) * sample_rate)), 0), len(wave))
    e = min(max(int(round(float(end) * sample_rate)), 0), len(wave))
    return wave[s:e]


def sample_times(start: float, end: float, num_frames: int = X3D_NUM_FRAMES) -> np.ndarray:
    """``num_frames`` timestamps uniformly spread over [start, end] (centres of equal bins)."""
    step = (float(end) - float(start)) / num_frames
    return float(start) + step * (np.arange(num_frames) + 0.5)


def _video_backend() -> str:
    for name in ("av", "cv2"):
        try:
            importlib.import_module(name)
            return name
        except ImportError:
            continue
    raise ImportError("Decoding video needs PyAV (`pip install av`) or OpenCV (`pip install opencv-python`).")


def video_duration(path) -> float:
    """Duration of a video in seconds (container metadata)."""
    if _video_backend() == "av":
        av = importlib.import_module("av")
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            if stream.duration is not None and stream.time_base is not None:
                return float(stream.duration * stream.time_base)
            if container.duration is not None:
                return float(container.duration) / av.time_base
            if stream.frames and stream.average_rate:
                return float(stream.frames / stream.average_rate)
    else:
        cv2 = importlib.import_module("cv2")
        cap = cv2.VideoCapture(str(path))
        try:
            fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if fps and fps > 0 and count and count > 0:
                return float(count / fps)
        finally:
            cap.release()
    raise ValueError(f"Cannot determine the duration of {path}")


def _decode_av(path, times: np.ndarray) -> List[np.ndarray]:
    """First frame at or after each timestamp, in one forward pass (seeking over long gaps)."""
    av = importlib.import_module("av")
    out: List[Optional[np.ndarray]] = [None] * len(times)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        tb = float(stream.time_base)
        offset = float(stream.start_time * stream.time_base) if stream.start_time is not None else 0.0
        decoder, current = None, None
        for idx in np.argsort(times, kind="stable"):
            target = float(times[idx])
            if decoder is None or (current is not None and target - current[0] > _SEEK_GAP_S):
                container.seek(int((target + offset) / tb), stream=stream, backward=True, any_frame=False)
                decoder, current = container.decode(stream), None
            while current is None or current[0] < target - 1e-6:
                try:
                    frame = next(decoder)
                except StopIteration:
                    break
                if frame.pts is not None:
                    current = (float(frame.pts) * tb - offset, frame)
            if current is None:
                raise ValueError(f"No decodable frame near t={target:.2f}s in {path}")
            out[idx] = current[1].to_ndarray(format="rgb24")
    return out  # type: ignore[return-value]


def _decode_cv2(path, times: np.ndarray) -> List[np.ndarray]:
    cv2 = importlib.import_module("cv2")
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out = []
        for t in times:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(max(int(math.floor(float(t) * fps)), 0), max(count - 1, 0)))
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode a frame at t={float(t):.2f}s in {path}")
            out.append(np.ascontiguousarray(bgr[:, :, ::-1]))
        return out
    finally:
        cap.release()


def read_video_frames(path, windows: Sequence[Optional[Tuple[float, float]]],
                      num_frames: int = X3D_NUM_FRAMES) -> List[Optional[np.ndarray]]:
    """For each window (start, end) in seconds (``None`` = the whole video) return ``num_frames``
    uniformly sampled RGB frames as a uint8 array (T, H, W, 3), or ``None`` for an empty window."""
    duration = video_duration(path)
    plans: List[Optional[np.ndarray]] = []
    for window in windows:
        start, end = (0.0, duration) if window is None else (max(0.0, float(window[0])),
                                                            min(duration, float(window[1])))
        plans.append(sample_times(start, end, num_frames) if end > start else None)
    wanted = [p for p in plans if p is not None]
    if not wanted:
        return [None] * len(windows)
    times = np.concatenate(wanted)
    decode = _decode_av if _video_backend() == "av" else _decode_cv2
    frames = decode(path, times)
    out: List[Optional[np.ndarray]] = []
    pos = 0
    for plan in plans:
        if plan is None:
            out.append(None)
            continue
        out.append(np.stack(frames[pos:pos + len(plan)]))
        pos += len(plan)
    return out


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

def _region_spec(family: str, region: Mapping[str, Any]) -> Dict[str, Any]:
    spec: Dict[str, Any] = {}
    if family in ("vqa", "video"):
        spec["box"] = [round(float(v), 6) for v in region["box"]]
    if family in ("audio", "video"):
        spec["start"] = round(float(region["start"]), 6)
        spec["end"] = round(float(region["end"]), 6)
    return spec


def cache_key(model_tag: str, media_path: str, size: int, region: Optional[Mapping[str, Any]]) -> str:
    """SHA-256 of (cache version, model + preprocessing tag, media path, file size, region spec)."""
    payload = json.dumps({"version": CACHE_VERSION, "model": model_tag, "path": str(media_path).replace(os.sep, "/"),
                          "bytes": int(size), "region": region}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_file(root: Path, key: str) -> Path:
    return root / key[:2] / f"{key}.npz"


def _load_cached(root: Path, key: str) -> Optional[np.ndarray]:
    path = _cache_file(root, key)
    if not path.exists():
        return None
    try:
        with np.load(path) as data:
            return np.asarray(data["vec"], dtype=np.float32)
    except (OSError, ValueError, KeyError) as exc:
        LOG.warning("Ignoring unreadable cache entry %s (%s)", path.name, exc)
        return None


def _save_cached(root: Path, key: str, vec: np.ndarray) -> None:
    path = _cache_file(root, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as handle:
        np.savez(handle, vec=np.asarray(vec, dtype=np.float32))
    os.replace(tmp, path)


def _slug(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in text)[:120]


# ---------------------------------------------------------------------------
# embed_media
# ---------------------------------------------------------------------------

class _Store:
    """Collects (key, media) items and encodes them in chunks."""

    def __init__(self, encoder: Callable, root: Path, chunk: int, vectors: Dict[str, np.ndarray]):
        self.encoder, self.root, self.chunk, self.vectors = encoder, root, chunk, vectors
        self.keys: List[str] = []
        self.items: List[Any] = []

    def add(self, key: str, item: Any) -> None:
        self.keys.append(key)
        self.items.append(item)
        if len(self.keys) >= self.chunk:
            self.flush()

    def flush(self) -> None:
        if not self.keys:
            return
        matrix = np.asarray(self.encoder(self.items), dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(self.keys):
            raise ValueError(f"Media encoder returned shape {matrix.shape} for {len(self.keys)} inputs")
        for key, vec in zip(self.keys, matrix):
            self.vectors[key] = vec
            _save_cached(self.root, key, vec)
        self.keys, self.items = [], []


def _default_encoder(family: str, device: Optional[str]):
    if family == "vqa":
        return ImageEncoder(device=device)
    if family == "audio":
        return AudioEncoder(device=device)
    return VideoEncoder(device=device)


def _encode_missing(family: str, by_path: "OrderedDict[Path, List[Tuple[str, Optional[dict]]]]", store: _Store,
                    strict: bool) -> None:
    for path, entries in by_path.items():
        try:
            if family == "vqa":
                image_module = _require("PIL.Image", "Reading images", "pillow")
                with image_module.open(path) as handle:
                    image = handle.convert("RGB")
                for key, spec in entries:
                    store.add(key, image if spec is None else crop_image(image, spec["box"]))
            elif family == "audio":
                wave = load_audio(path)
                for key, spec in entries:
                    segment = wave if spec is None else slice_audio(wave, spec["start"], spec["end"])
                    if len(segment) < MIN_AUDIO_SAMPLES:
                        LOG.warning("Skipping %s of %s: shorter than %d samples",
                                    "recording" if spec is None else f"segment {spec}", path.name, MIN_AUDIO_SAMPLES)
                        continue
                    store.add(key, segment)
            else:
                windows = [None if spec is None else (spec["start"], spec["end"]) for _, spec in entries]
                clips = read_video_frames(path, windows)
                for (key, spec), frames in zip(entries, clips):
                    if frames is None:
                        LOG.warning("Skipping clip %s of %s: empty time window", spec, path.name)
                        continue
                    store.add(key, frames if spec is None else crop_frames(frames, spec["box"]))
        except (OSError, ValueError, RuntimeError) as exc:
            if strict:
                raise RuntimeError(f"Cannot embed {path}: {exc}") from exc
            LOG.warning("Cannot embed %s (%s); its vectors are left empty", path, exc)
    store.flush()


def embed_media(records: Sequence[Mapping[str, Any]], family: str, cache_dir, device: Optional[str] = None, *,
                encoder: Optional[Callable[[List[Any]], np.ndarray]] = None,
                strict: bool = True) -> Dict[str, Dict[str, Any]]:
    """Embed the full media and every Phase-1 region of each record, with an on-disk cache.

    Args:
        records: Phase-1 records / instance-table rows; only ``id``, ``media`` and ``phase1`` are read.
        family: "vqa" (CLIP ViT-B/32 on the image and its box crops), "audio" (wav2vec2-base on the
            recording and its [start, end] segments) or "video" (X3D-M on the video and its
            spatio-temporal clips: box crop of the [start, end] window).
        cache_dir: folder of the cache (``<cache_dir>/<family>/<model tag>/<hash>.npz``).
        device: torch device for the default encoder (default: CUDA if available, else CPU).
        encoder: optional callable ``list[media] -> ndarray`` replacing the default encoder (PIL
            images for VQA, 16 kHz float32 waveforms for audio, uint8 (T, H, W, 3) frames for video).
            Its ``cache_tag`` attribute, if any, names its cache folder.
        strict: raise on missing or unreadable media (default); otherwise log and return ``None``.

    Returns:
        ``{id: {"full": vec | None, "regions": [vec | None, ...]}}`` with one region entry per
        Phase-1 region, in region order.
    """
    if family not in FAMILIES:
        raise KeyError(f"Unknown family {family!r}; expected one of {FAMILIES}")
    media_key = X_MODALITY[family]
    tag = getattr(encoder, "cache_tag", None) if encoder is not None else default_cache_tag(family)
    if tag is None:
        tag = f"custom-{type(encoder).__name__}"
    root = Path(cache_dir) / family / _slug(tag)

    plans: List[Tuple[str, List[Optional[str]]]] = []
    items: Dict[str, Tuple[Path, Optional[dict]]] = {}
    for record in records:
        rid = str(record.get("id"))
        media = record.get("media") or {}
        raw = media.get(media_key)
        phase1 = record.get("phase1")
        regions = normalise_output(phase1, family)["regions"] if isinstance(phase1, Mapping) else []
        specs: List[Optional[dict]] = [None] + [_region_spec(family, r) for r in regions]
        if not raw:
            raise ValueError(f"Record {rid!r} has no '{media_key}' path in 'media'")
        path = resolve_media_path(raw)
        if not path.is_file():
            if strict:
                raise FileNotFoundError(f"Media file of record {rid!r} not found: {raw!r} "
                                        f"(relative paths are resolved under ${DATA_ROOT_ENV})")
            LOG.warning("Media file of record %r not found: %r", rid, raw)
            plans.append((rid, [None] * len(specs)))
            continue
        size = path.stat().st_size
        keys: List[Optional[str]] = []
        for spec in specs:
            key = cache_key(tag, str(raw), size, spec)
            items.setdefault(key, (path, spec))
            keys.append(key)
        plans.append((rid, keys))

    vectors: Dict[str, np.ndarray] = {}
    missing: "OrderedDict[Path, List[Tuple[str, Optional[dict]]]]" = OrderedDict()
    for key, (path, spec) in items.items():
        cached = _load_cached(root, key)
        if cached is not None:
            vectors[key] = cached
        else:
            missing.setdefault(path, []).append((key, spec))
    n_missing = sum(len(v) for v in missing.values())
    LOG.info("%s media embeddings: %d cached, %d to compute", family, len(items) - n_missing, n_missing)
    if missing:
        store = _Store(encoder or _default_encoder(family, device), root, _CHUNK_ITEMS[family], vectors)
        _encode_missing(family, missing, store, strict)

    out: Dict[str, Dict[str, Any]] = {}
    for rid, keys in plans:
        vecs = [vectors.get(k) if k is not None else None for k in keys]
        out[rid] = {"full": vecs[0], "regions": vecs[1:]}
    return out
