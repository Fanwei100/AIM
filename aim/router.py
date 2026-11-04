"""Adaptive modality router: correctness classifiers, token-cost regressors, calibration and
the four-step selection rule.

For an instance q and every combination a of A = {T, G, X, T+G, T+X, G+X, T+G+X} the router
predicts a calibrated correctness probability p(q, a) in [0, 1] and a token cost c(q, a) >= 0,
and selects one combination (:func:`select_combination`):

1. candidate set C(q) = {a : p(q, a) >= tau};
2. if C(q) is empty, return argmax_a p(q, a) (fallback; steps 3 and 4 are skipped);
3. under-fusion pruning: remove a from C(q) when some s in C(q) strictly contains a
   (s has every modality of a and at least one more) and p(q, s) - p(q, a) > delta_uf;
4. return the remaining candidate with the lowest predicted cost; ties go to the higher
   p(q, a), then to the canonical order of :data:`aim.modalities.COMBINATIONS`.

Model input (:class:`ModelInputs`; every fitted transform uses the training split only):

* the numeric routing features of the active feature set. The two router-fitted uncertainty
  features are computed here: ``router_text_confidence`` is an isotonic calibration of Phase-1
  correctness on the self-reported confidence, and ``router_confidence_calibration_flag`` is +1
  (over-confident), -1 (under-confident) or 0 at a margin of :data:`CALIBRATION_FLAG_MARGIN`;
* a text block: the text features of the active groups joined by
  :func:`aim.features.concat_text` (at most 600 words), embedded with all-MiniLM-L6-v2 and
  reduced to 32 dimensions by PCA;
* media blocks, which belong to the evidence-availability group: CLIP image vectors of the full
  image, the crop mean and the crop max (VQA), wav2vec2 vectors of the full recording and of up
  to three segments (Audio-QA) and X3D vectors of the full video, the clip mean and the clip max
  (Video-QA). One PCA per family (32 / 16 / 32 dimensions) is fit on the full-media vectors of
  the training split and applied to every slot; a missing vector becomes a zero block with a
  presence flag of 0.

Models per combination (:func:`make_classifier`, :func:`make_regressor`) follow
``aim.config.ROUTER[family]``: VQA uses a CatBoost classifier (log loss) and a LightGBM
regressor (L2 loss); Audio-QA and Video-QA use XGBoost for both. A classifier whose training
labels contain one class is replaced by a constant model. Raw probabilities are calibrated by
Platt scaling (:class:`PlattCalibrator`) on the validation split.

Leakage guards: model inputs come from an explicit allow-list (:func:`check_input_columns`), the
training rows must come from the auxiliary datasets of the family (:func:`check_training_rows`)
and evaluation/routing data must not share instances with the training table
(:func:`assert_disjoint_from_training`). Instances are identified by ``"<dataset>/<id>"``
(:func:`instance_key`) because ids are unique only within a dataset.
"""
from __future__ import annotations

import importlib
import json
import logging
import math
import platform
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

import aim
from aim import feature_groups as fg
from aim import features as feat
from aim.config import (AUX_DATASETS, DEFAULT_SEED, EVAL_DATASETS, FAMILIES, K_REGIONS,
                        PCA_DIMS, ROUTER, X_MODALITY, ModelSpec, RouterSpec)
from aim.labels import outcome_correct, outcome_score, outcome_tokens
from aim.metrics import is_correct
from aim.modalities import COMBINATIONS, is_strict_subset

LOG = logging.getLogger(__name__)

#: Margin of the confidence calibration flag: +1 when the self-reported confidence exceeds the
#: calibrated probability of a correct Phase-1 answer by more than this value, -1 when it falls
#: short by more than this value, else 0.
from aim.config import CALIBRATION_FLAG_MARGIN  # noqa: E402

#: Grids of the optional threshold search on the validation split.
TAU_GRID: Tuple[float, ...] = tuple(float(v) for v in np.round(np.arange(30, 81) / 100.0, 2))
DELTA_UF_GRID: Tuple[float, ...] = tuple(float(v) for v in np.round(np.arange(1, 21) / 100.0, 2))

#: Fields of instance tables that carry labels, outcomes, gold answers or metadata. They can
#: never be model inputs (the allow-list below already excludes them; this set only sharpens the
#: error message).
LABEL_FIELDS = frozenset({
    "id", "key", "dataset", "family", "model", "prompt", "media", "meta", "options", "answers", "gold_index",
    "answer_type", "outcomes", "phase1_score", "score", "correct", "tokens", "final_answer", "raw_response",
    "transcript", "latency_s", "parse_ok", "phase1", "cot",
})

#: Media slots of the model input per family.
MEDIA_SLOTS: Dict[str, Tuple[str, ...]] = {
    "vqa": ("full", "cropmean", "cropmax"),
    "audio": ("full",) + tuple(f"segment{k}" for k in range(K_REGIONS)),
    "video": ("full", "clipmean", "clipmax"),
}
#: PCA dimensions of the media block per family (image 32, audio 16, video 32).
MEDIA_PCA_DIMS: Dict[str, int] = {fam: PCA_DIMS[X_MODALITY[fam]] for fam in FAMILIES}
#: Routing features computed from media embeddings (NaN when media embeddings are not computed).
MEDIA_SIMILARITY_COLUMNS: Tuple[str, ...] = ("similarity_image_cropmean", "similarity_image_cropmax",
                                             "similarity_video_clipmean", "similarity_video_clipmax")

ROUTER_FILE = "router.json"
SPLITS_FILE = "splits.json"


class LeakageError(ValueError):
    """Raised when labels, outcomes or evaluation instances would reach the router."""


# ---------------------------------------------------------------------------
# Instance keys and leakage guards
# ---------------------------------------------------------------------------

def instance_key(record: Mapping[str, Any]) -> str:
    """Key of an instance that is unique across datasets: ``"<dataset>/<id>"``."""
    dataset, rid = record.get("dataset"), record.get("id")
    if not dataset or rid is None or str(rid) == "":
        raise ValueError(f"Every record needs non-empty 'dataset' and 'id' fields (got dataset={dataset!r}, "
                         f"id={rid!r})")
    return f"{dataset}/{rid}"


def combination_id(combination: str) -> str:
    """File-system form of a combination: ``"T+G+X"`` -> ``"T_G_X"``."""
    return combination.replace("+", "_")


def benchmark_datasets() -> Set[str]:
    """Every evaluation benchmark of every family."""
    return {d for fam in FAMILIES for d in EVAL_DATASETS[fam]}


def check_training_rows(rows: Iterable[Mapping[str, Any]], family: str) -> None:
    """Refuse training data that is not from the auxiliary datasets of ``family``.

    Raises:
        LeakageError: a row belongs to an evaluation benchmark.
        ValueError: a row belongs to another family or to an unknown dataset.
    """
    benchmarks = benchmark_datasets()
    leaked: Counter = Counter()
    foreign: Counter = Counter()
    for row in rows:
        dataset = row.get("dataset")
        if dataset in benchmarks:
            leaked[dataset] += 1
        elif dataset not in AUX_DATASETS[family] or (row.get("family") not in (None, family)):
            foreign[f"{dataset} ({row.get('family')})"] += 1
    if leaked:
        raise LeakageError(f"The training table contains evaluation-benchmark instances {dict(leaked)}; the router "
                           f"is trained and tuned only on the auxiliary datasets {AUX_DATASETS[family]}")
    if foreign:
        raise ValueError(f"The training table contains instances outside the auxiliary datasets "
                         f"{AUX_DATASETS[family]} of family {family!r}: {dict(foreign)}")


def check_input_columns(family: str, columns: Iterable[str]) -> None:
    """Allow-list of model inputs: only routing features of ``family`` (or the chain-of-thought
    features) may be selected; label, outcome, gold-answer and metadata fields never can."""
    allowed = set(fg.columns(family)) | set(fg.COT_COLUMNS)
    for col in columns:
        if col in LABEL_FIELDS:
            raise LeakageError(f"{col!r} carries labels, outcomes, gold answers or metadata and can never be a "
                               "router input")
        if col not in allowed:
            raise LeakageError(f"{col!r} is not a routing feature of family {family!r}; only allow-listed routing "
                               "features can be router inputs")


def input_columns(family: str, feature_set: str = "all", drop_group: Optional[str] = None) -> List[str]:
    """Routing features used by a router.

    Args:
        family: "vqa", "audio" or "video".
        feature_set: "all" (every routing feature), "question_type" (evidence requirement cues
            without the missing-evidence statement), "confidence" (uncertainty cues),
            "missing_evidence" (missing-evidence statement + evidence-availability cues),
            "cost_aware" (additional modality gain cues) or "cot" (features of a plain
            chain-of-thought response).
        drop_group: remove one of the four groups from the full feature set (leave-one-group-out).
    """
    if family not in FAMILIES:
        raise KeyError(f"Unknown family {family!r}; expected one of {FAMILIES}")
    if drop_group is not None:
        if feature_set != "all":
            raise ValueError("drop_group removes one group from the full feature set; use it with feature_set='all'")
        cols = fg.columns_without_group(family, drop_group)
    else:
        cols = fg.feature_set(family, feature_set)
    if not cols:
        raise ValueError(f"The feature set {feature_set!r} of family {family!r} is empty")
    check_input_columns(family, cols)
    return cols


def portable_path(path) -> str:
    """Path for provenance fields of saved artifacts: relative to the repository when possible,
    otherwise the file name only (no absolute machine paths are written)."""
    p = Path(path)
    if not p.is_absolute():
        return p.as_posix()
    try:
        return p.resolve().relative_to(Path(__file__).resolve().parents[1]).as_posix()
    except ValueError:
        return p.name


def load_splits(model_dir) -> Dict[str, List[str]]:
    """Instance keys of the train / val / test splits used to train the router in ``model_dir``."""
    path = Path(model_dir) / SPLITS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: cannot verify that the data is disjoint from the router's "
                                "training table")
    return json.loads(path.read_text(encoding="utf-8"))


def training_keys(model_dir) -> Set[str]:
    """Every instance key of the router's training table (all three splits)."""
    return {key for keys in load_splits(model_dir).values() for key in keys}


def assert_disjoint_from_training(keys: Iterable[str], model_dir) -> None:
    """Refuse evaluation or routing data that shares instances with the router's training table."""
    shared = sorted(set(keys) & training_keys(model_dir))
    if shared:
        raise LeakageError(f"{len(shared)} instance(s) also belong to the training table of the router in "
                           f"{model_dir}, e.g. {shared[:5]}; evaluate and route only on unseen instances")


# ---------------------------------------------------------------------------
# Encoders and routing features
# ---------------------------------------------------------------------------

def make_text_encoder():
    """all-MiniLM-L6-v2 text encoder shared by feature extraction and the router's text block."""
    from aim import embeddings
    return embeddings.TextEncoder()


def _keyed(records: Sequence[Mapping[str, Any]], family: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for record in records:
        key = instance_key(record)
        if key in seen:
            raise ValueError(f"Duplicate instance {key!r}")
        if record.get("family") not in (None, family):
            raise ValueError(f"Instance {key!r} belongs to family {record.get('family')!r}, not {family!r}")
        seen.add(key)
        out.append({**record, "id": key})
    return out


def featurize(records: Sequence[Mapping[str, Any]], family: str, feature_set: str = "all", *,
              text_encoder: Callable[[List[str]], np.ndarray],
              media_embeddings: Optional[Mapping[str, Mapping[str, Any]]] = None,
              relevance_noise_sigma: Optional[float] = None, relevance_noise_seed: int = 0) -> pd.DataFrame:
    """Routing features of Phase-1 records, indexed by :func:`instance_key`.

    Structured Phase-1 records go through :func:`aim.features.extract_features`; for
    ``feature_set == "cot"`` the plain chain-of-thought records go through
    :func:`aim.features.extract_cot_features`. Neither reads labels, outcomes or metadata.
    ``media_embeddings`` must be keyed by :func:`instance_key` (see :func:`embed_records_media`).
    """
    keyed = _keyed(records, family)
    if feature_set == fg.COT_GROUP:
        if relevance_noise_sigma:
            LOG.warning("Caption-relevance noise does not apply to chain-of-thought features")
        return feat.extract_cot_features(keyed)
    return feat.extract_features(keyed, family, text_encoder=text_encoder, media_embeddings=media_embeddings,
                                 relevance_noise_sigma=relevance_noise_sigma,
                                 relevance_noise_seed=relevance_noise_seed)


def embed_records_media(records: Sequence[Mapping[str, Any]], family: str, cache_dir) -> Dict[str, Dict[str, Any]]:
    """Media embeddings (full media + regions) keyed by :func:`instance_key`, with the on-disk cache
    of :func:`aim.embeddings.embed_media`. Unreadable media give ``None`` vectors (logged)."""
    from aim import embeddings
    return embeddings.embed_media(_keyed(records, family), family, cache_dir, strict=False)


# ---------------------------------------------------------------------------
# Calibrators and model factories
# ---------------------------------------------------------------------------

class ConfidenceCalibrator:
    """Isotonic map from the Phase-1 self-reported confidence to the probability that the Phase-1
    answer is correct, fit on the training split. Missing confidences give NaN outputs."""

    def __init__(self, margin: float = CALIBRATION_FLAG_MARGIN):
        self.margin = float(margin)
        self.model = None

    def fit(self, confidence: Sequence[float], correct: Sequence[bool]) -> "ConfidenceCalibrator":
        from sklearn.isotonic import IsotonicRegression
        conf = np.asarray(confidence, dtype=float)
        target = np.asarray(correct, dtype=float)
        mask = np.isfinite(conf)
        if not mask.any():
            LOG.warning("No finite Phase-1 confidence in the training split; the router-fitted confidence "
                        "features stay empty")
            self.model = None
            return self
        self.model = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
        self.model.fit(conf[mask], target[mask])
        return self

    def transform(self, confidence: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
        """Return (calibrated probability, flag in {-1, 0, +1}); NaN where the confidence is missing."""
        conf = np.asarray(confidence, dtype=float)
        calibrated = np.full(conf.shape, np.nan)
        flag = np.full(conf.shape, np.nan)
        mask = np.isfinite(conf)
        if self.model is not None and mask.any():
            calibrated[mask] = self.model.predict(conf[mask])
            diff = conf[mask] - calibrated[mask]
            flag[mask] = np.where(diff > self.margin, 1.0, np.where(diff < -self.margin, -1.0, 0.0))
        return calibrated, flag


class PlattCalibrator:
    """Platt scaling of a raw classifier probability f: p = 1 / (1 + exp(a * f + b)).

    (a, b) maximise the likelihood of the validation labels with Platt's smoothed targets
    (N+ + 1) / (N+ + 2) and 1 / (N- + 2). When the validation labels contain a single class (or
    none), no mapping can be fit and the raw probability is returned unchanged (``identity``).
    """

    def __init__(self):
        self.a: Optional[float] = None
        self.b: Optional[float] = None
        self.identity = False

    def fit(self, raw: Sequence[float], labels: Sequence[bool]) -> "PlattCalibrator":
        from scipy.optimize import minimize
        from scipy.special import expit
        f = np.asarray(raw, dtype=float).ravel()
        y = np.asarray(labels, dtype=bool).ravel()
        n_pos = int(y.sum())
        n_neg = int(y.size - n_pos)
        if n_pos == 0 or n_neg == 0:
            self.identity, self.a, self.b = True, None, None
            return self
        target = np.where(y, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))

        def objective(params: np.ndarray) -> Tuple[float, np.ndarray]:
            z = params[0] * f + params[1]
            loss = float(np.sum(np.logaddexp(0.0, z) - (1.0 - target) * z))
            grad = target - expit(-z)
            return loss, np.array([float(np.sum(grad * f)), float(np.sum(grad))])

        start = np.array([0.0, math.log((n_neg + 1.0) / (n_pos + 1.0))])
        result = minimize(objective, start, jac=True, method="L-BFGS-B")
        self.a, self.b, self.identity = float(result.x[0]), float(result.x[1]), False
        return self

    def predict(self, raw: Sequence[float]) -> np.ndarray:
        from scipy.special import expit
        f = np.asarray(raw, dtype=float).ravel()
        if self.identity:
            return np.clip(f, 0.0, 1.0)
        if self.a is None or self.b is None:
            raise RuntimeError("PlattCalibrator is not fitted")
        return np.clip(expit(-(self.a * f + self.b)), 0.0, 1.0)


class ConstantClassifier:
    """Correctness model for a combination whose training labels contain a single class."""

    def __init__(self, probability: float):
        self.probability = float(probability)

    def predict_proba(self, X) -> np.ndarray:
        n = len(X)
        return np.column_stack([np.full(n, 1.0 - self.probability), np.full(n, self.probability)])


def _import(module: str, purpose: str):
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ImportError(f"{purpose} needs the '{module}' package (pip install {module})") from exc


def make_classifier(spec: ModelSpec, seed: int):
    """Correctness classifier of ``spec`` (binary cross-entropy) with ``random_state = seed``."""
    if spec.loss != "binary_cross_entropy":
        raise ValueError(f"Correctness classifiers use the binary cross-entropy loss, got {spec.loss!r}")
    if spec.backend == "catboost":
        cb = _import("catboost", "The CatBoost correctness classifier")
        return cb.CatBoostClassifier(loss_function="Logloss", iterations=spec.n_estimators, depth=spec.max_depth,
                                     learning_rate=spec.learning_rate, random_seed=seed,
                                     verbose=False, allow_writing_files=False)
    if spec.backend == "xgboost":
        xgb = _import("xgboost", "The XGBoost correctness classifier")
        return xgb.XGBClassifier(objective="binary:logistic", n_estimators=spec.n_estimators,
                                 max_depth=spec.max_depth, learning_rate=spec.learning_rate, random_state=seed,
                                 n_jobs=1, verbosity=0)
    if spec.backend == "lightgbm":
        lgb = _import("lightgbm", "The LightGBM correctness classifier")
        return lgb.LGBMClassifier(objective="binary", n_estimators=spec.n_estimators, max_depth=spec.max_depth,
                                  learning_rate=spec.learning_rate, random_state=seed, n_jobs=1, verbose=-1)
    raise ValueError(f"Unknown model backend {spec.backend!r}")


def make_regressor(spec: ModelSpec, seed: int):
    """Token-cost regressor of ``spec`` (squared error / RMSE) with ``random_state = seed``."""
    if spec.loss != "rmse":
        raise ValueError(f"Token-cost regressors use the RMSE loss, got {spec.loss!r}")
    if spec.backend == "lightgbm":
        lgb = _import("lightgbm", "The LightGBM token-cost regressor")
        return lgb.LGBMRegressor(objective="regression", n_estimators=spec.n_estimators, max_depth=spec.max_depth,
                                 learning_rate=spec.learning_rate, random_state=seed, n_jobs=1, verbose=-1)
    if spec.backend == "xgboost":
        xgb = _import("xgboost", "The XGBoost token-cost regressor")
        return xgb.XGBRegressor(objective="reg:squarederror", n_estimators=spec.n_estimators,
                                max_depth=spec.max_depth, learning_rate=spec.learning_rate, random_state=seed,
                                n_jobs=1, verbosity=0)
    if spec.backend == "catboost":
        cb = _import("catboost", "The CatBoost token-cost regressor")
        return cb.CatBoostRegressor(loss_function="RMSE", iterations=spec.n_estimators, depth=spec.max_depth,
                                    learning_rate=spec.learning_rate, random_seed=seed,
                                    verbose=False, allow_writing_files=False)
    raise ValueError(f"Unknown model backend {spec.backend!r}")


def _fit_pca(matrix: np.ndarray, target: int, seed: int, name: str):
    from sklearn.decomposition import PCA
    n, dim = matrix.shape
    k = min(int(target), n, dim)
    if k < 1:
        raise ValueError(f"Cannot fit the {name} PCA on {n} vectors of dimension {dim}")
    if k < target:
        LOG.warning("%s PCA keeps %d components instead of %d (%d training vectors of dimension %d)",
                    name, k, target, n, dim)
    return PCA(n_components=k, svd_solver="full", random_state=seed).fit(matrix)


def _vector(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    vec = np.asarray(value, dtype=float).ravel()
    if vec.size == 0 or not np.all(np.isfinite(vec)):
        return None
    return vec


# ---------------------------------------------------------------------------
# Model input: numeric features + text block + media blocks
# ---------------------------------------------------------------------------

class ModelInputs:
    """Builds the model matrix of a router; :meth:`fit` uses the training split only."""

    def __init__(self, family: str, columns: Sequence[str], *, use_media: bool = True, seed: int = DEFAULT_SEED):
        check_input_columns(family, columns)
        self.family = family
        self.columns = list(columns)
        self.numeric = [c for c in self.columns if fg.is_numeric(family, c)]
        self.text = [c for c in self.columns if not fg.is_numeric(family, c)]
        self.fill_confidence = set(fg.ROUTER_FITTED) <= set(self.columns)
        self.media_blocks = bool(use_media) and any(
            fg.group_of(family, c) == "evidence_availability" for c in self.columns)
        self.seed = int(seed)
        self.confidence_calibrator: Optional[ConfidenceCalibrator] = None
        self.text_pca = None
        self.media_pca = None
        self.output_columns: List[str] = []

    def _check(self, features: pd.DataFrame) -> None:
        missing = [c for c in self.columns if c not in features.columns]
        if missing:
            raise KeyError(f"Feature table lacks {len(missing)} routing feature(s), e.g. {missing[:5]}")

    def _text_matrix(self, frame: pd.DataFrame, text_encoder) -> np.ndarray:
        texts = [feat.concat_text(row, self.text) for row in frame[self.text].to_dict("records")]
        emb = np.asarray(text_encoder(texts), dtype=float)
        if emb.ndim != 2 or emb.shape[0] != len(texts):
            raise ValueError(f"The text encoder returned shape {emb.shape} for {len(texts)} texts")
        return emb

    def _slots(self, entry: Optional[Mapping[str, Any]]) -> List[Optional[np.ndarray]]:
        names = MEDIA_SLOTS[self.family]
        if not entry:
            return [None] * len(names)
        full = _vector(entry.get("full"))
        regions = [_vector(v) for v in list(entry.get("regions") or [])[:K_REGIONS]]
        if self.family == "audio":
            return [full] + regions + [None] * (K_REGIONS - len(regions))
        present = [v for v in regions if v is not None]
        if not present:
            return [full, None, None]
        stack = np.vstack(present)
        return [full, stack.mean(axis=0), stack.max(axis=0)]

    def _media_matrix(self, keys: Sequence[str], media: Optional[Mapping[str, Mapping[str, Any]]]) -> np.ndarray:
        names = MEDIA_SLOTS[self.family]
        k = int(self.media_pca.n_components_)
        dim = int(self.media_pca.n_features_in_)
        slots = [self._slots(media.get(key) if media else None) for key in keys]
        out = np.zeros((len(keys), len(names) * (k + 1)))
        for j in range(len(names)):
            rows = [i for i, s in enumerate(slots) if s[j] is not None]
            if not rows:
                continue
            vecs = np.vstack([slots[i][j] for i in rows])
            if vecs.shape[1] != dim:
                raise ValueError(f"Media vectors of dimension {vecs.shape[1]} do not match the fitted PCA ({dim})")
            base = j * (k + 1)
            out[rows, base:base + k] = self.media_pca.transform(vecs)
            out[rows, base + k] = 1.0
        return out

    def _column_names(self) -> List[str]:
        names = list(self.numeric)
        if self.text_pca is not None:
            names += [f"text_pca_{i}" for i in range(int(self.text_pca.n_components_))]
        if self.media_blocks and self.media_pca is not None:
            for slot in MEDIA_SLOTS[self.family]:
                names += [f"media_{slot}_pca_{i}" for i in range(int(self.media_pca.n_components_))]
                names.append(f"media_{slot}_present")
        return names

    def fit(self, features: pd.DataFrame, phase1_correct: Sequence[bool], text_encoder,
            media: Optional[Mapping[str, Mapping[str, Any]]] = None) -> "ModelInputs":
        """Fit the confidence calibrator, the text PCA and the media PCA on the training rows."""
        self._check(features)
        if self.fill_confidence:
            self.confidence_calibrator = ConfidenceCalibrator().fit(
                features["text_confidence"].to_numpy(dtype=float), phase1_correct)
        if self.text:
            self.text_pca = _fit_pca(self._text_matrix(features, text_encoder), PCA_DIMS["text"], self.seed, "text")
        if self.media_blocks:
            fulls = [s[0] for s in (self._slots(media.get(k) if media else None) for k in features.index)
                     if s[0] is not None]
            if not fulls:
                LOG.warning("No media embedding in the training split; the media blocks are disabled")
                self.media_blocks = False
            else:
                self.media_pca = _fit_pca(np.vstack(fulls), MEDIA_PCA_DIMS[self.family], self.seed, "media")
        self.output_columns = self._column_names()
        return self

    def transform(self, features: pd.DataFrame, text_encoder,
                  media: Optional[Mapping[str, Mapping[str, Any]]] = None,
                  feature_hook: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None) -> pd.DataFrame:
        """Model matrix (one row per feature row, columns :attr:`output_columns`).

        ``feature_hook(frame) -> frame`` may modify the routing-feature matrix (allow-listed columns,
        router-fitted columns already filled) before the numeric, text and media blocks are built.
        """
        self._check(features)
        frame = features[self.columns].copy()
        if self.fill_confidence:
            if self.confidence_calibrator is None:
                raise RuntimeError("ModelInputs is not fitted")
            calibrated, flag = self.confidence_calibrator.transform(features["text_confidence"].to_numpy(dtype=float))
            frame["router_text_confidence"] = calibrated
            frame["router_confidence_calibration_flag"] = flag
        if feature_hook is not None:
            frame = feature_hook(frame)
            if list(frame.index) != list(features.index) or list(frame.columns) != self.columns:
                raise ValueError("feature_hook must keep the rows and columns of the routing-feature matrix")
        numeric = frame[self.numeric].to_numpy(dtype=float) if self.numeric else np.zeros((len(frame), 0))
        blocks = [np.where(np.isfinite(numeric), numeric, np.nan)]
        if self.text_pca is not None:
            blocks.append(self.text_pca.transform(self._text_matrix(frame, text_encoder)))
        if self.media_blocks and self.media_pca is not None:
            if media is None:
                LOG.warning("No media embeddings were given; the media blocks are zero with presence flags 0")
            blocks.append(self._media_matrix(list(features.index), media))
        matrix = np.hstack(blocks)
        return pd.DataFrame(matrix, index=features.index, columns=self.output_columns)


# ---------------------------------------------------------------------------
# Selection rule
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Decision:
    """Routing decision for one instance."""

    combination: str
    fallback: bool                      # C(q) was empty
    candidates: Tuple[str, ...]         # C(q)
    remaining: Tuple[str, ...]          # C'(q) after under-fusion pruning (empty on fallback)
    p: Dict[str, float]
    c: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {"combination": self.combination, "fallback": self.fallback, "candidates": list(self.candidates),
                "remaining": list(self.remaining), "p": dict(self.p), "c": dict(self.c)}


def select_combination(p: Mapping[str, float], c: Mapping[str, float], tau: float, delta_uf: float) -> Decision:
    """Four-step selection rule for one instance.

    1. C = {a : p[a] >= tau}.
    2. If C is empty, return argmax_a p[a] (ties: canonical order) and skip steps 3-4.
    3. Remove a from C if some s in C strictly contains a and p[s] - p[a] > delta_uf.
    4. Return argmin over the remaining candidates of c[a]; ties: higher p[a], then canonical order.
    """
    combos = [a for a in COMBINATIONS if a in p]
    unknown = sorted(set(p) - set(COMBINATIONS))
    if unknown or not combos:
        raise ValueError(f"p must be keyed by combinations of {COMBINATIONS}, got {sorted(p)}")
    pv = {a: float(p[a]) for a in combos}
    cv = {a: float(c[a]) for a in combos}
    if any(math.isnan(v) for v in list(pv.values()) + list(cv.values())):
        raise ValueError("Predicted probabilities and costs must not be NaN")
    candidates = [a for a in combos if pv[a] >= tau]
    if not candidates:
        best = max(combos, key=lambda a: (pv[a], -COMBINATIONS.index(a)))
        return Decision(best, True, (), (), pv, cv)
    remaining = [a for a in candidates
                 if not any(is_strict_subset(a, s) and pv[s] - pv[a] > delta_uf for s in candidates)]
    best = min(remaining, key=lambda a: (cv[a], -pv[a], COMBINATIONS.index(a)))
    return Decision(best, False, tuple(candidates), tuple(remaining), pv, cv)


_SUBSET_PAIRS: Tuple[Tuple[int, int], ...] = tuple(
    (i, j) for i, a in enumerate(COMBINATIONS) for j, s in enumerate(COMBINATIONS) if is_strict_subset(a, s))


def select_many(P: np.ndarray, C: np.ndarray, tau: float, delta_uf: float) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorised :func:`select_combination` over rows of P and C (columns in canonical order).

    Returns:
        (index into COMBINATIONS of the selected combination per row, fallback mask).
    """
    P = np.asarray(P, dtype=float)
    C = np.asarray(C, dtype=float)
    if P.shape != C.shape or P.ndim != 2 or P.shape[1] != len(COMBINATIONS):
        raise ValueError(f"P and C must have shape (n, {len(COMBINATIONS)})")
    candidates = P >= tau
    fallback = ~candidates.any(axis=1)
    pruned = np.zeros_like(candidates)
    for i, j in _SUBSET_PAIRS:
        pruned[:, i] |= candidates[:, i] & candidates[:, j] & (P[:, j] - P[:, i] > delta_uf)
    remaining = candidates & ~pruned
    cost = np.where(remaining, C, np.inf)
    cheapest = remaining & (cost == cost.min(axis=1, keepdims=True))
    p_cheapest = np.where(cheapest, P, -np.inf)
    best = cheapest & (p_cheapest == p_cheapest.max(axis=1, keepdims=True))
    choice = np.where(fallback, np.argmax(P, axis=1), np.argmax(best, axis=1))
    return choice, fallback


def decide(P: pd.DataFrame, C: pd.DataFrame, tau: float, delta_uf: float) -> Dict[str, Decision]:
    """Apply :func:`select_combination` to every row of the probability and cost tables."""
    combos = list(COMBINATIONS)
    p_rows = P[combos].to_numpy(dtype=float)
    c_rows = C.loc[P.index, combos].to_numpy(dtype=float)
    return {key: select_combination(dict(zip(combos, pr)), dict(zip(combos, cr)), tau, delta_uf)
            for key, pr, cr in zip(P.index, p_rows, c_rows)}


def _outcome_matrices(rows: Sequence[Mapping[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    """(score, MAD tokens) per row and combination; NaN where the outcome is missing."""
    scores = np.full((len(rows), len(COMBINATIONS)), np.nan)
    tokens = np.full((len(rows), len(COMBINATIONS)), np.nan)
    for i, row in enumerate(rows):
        outcomes = row.get("outcomes") or {}
        for j, comb in enumerate(COMBINATIONS):
            out = outcomes.get(comb)
            tok, score = outcome_tokens(out), outcome_score(out)
            if tok is not None and score is not None:
                scores[i, j], tokens[i, j] = score, tok
    return scores, tokens


def grid_search_thresholds(P: pd.DataFrame, C: pd.DataFrame, rows: Sequence[Mapping[str, Any]],
                           taus: Sequence[float] = TAU_GRID,
                           deltas: Sequence[float] = DELTA_UF_GRID) -> Tuple[float, float, List[Dict[str, Any]]]:
    """Choose (tau, delta_uf) on validation rows: highest accuracy, ties -> fewer MAD tokens, then the
    smaller tau and the smaller delta_uf. Returns (tau, delta_uf, one result entry per grid point)."""
    keys = [instance_key(r) for r in rows]
    if not keys:
        raise ValueError("The threshold search needs validation rows")
    p_rows = P.loc[keys, list(COMBINATIONS)].to_numpy(dtype=float)
    c_rows = C.loc[keys, list(COMBINATIONS)].to_numpy(dtype=float)
    scores, tokens = _outcome_matrices(rows)
    idx = np.arange(len(keys))
    results: List[Dict[str, Any]] = []
    best_rank, best_entry = None, None
    for tau in taus:
        for delta in deltas:
            choice, fallback = select_many(p_rows, c_rows, tau, delta)
            s, t = scores[idx, choice], tokens[idx, choice]
            valid = np.isfinite(s) & np.isfinite(t)
            if not valid.any():
                raise ValueError("No validation instance has the outcome of its routed combination")
            entry = {"tau": float(tau), "delta_uf": float(delta), "acc": float(100.0 * s[valid].mean()),
                     "mad_tokens": float(t[valid].mean()), "fallback_rate": float(fallback.mean()),
                     "n_missing_outcome": int((~valid).sum())}
            results.append(entry)
            rank = (-round(entry["acc"], 9), round(entry["mad_tokens"], 6))
            if best_rank is None or rank < best_rank:
                best_rank, best_entry = rank, entry
    return best_entry["tau"], best_entry["delta_uf"], results


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

def outcome_targets(rows: Sequence[Mapping[str, Any]], combination: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(correct labels, MAD tokens) of the rows that have an outcome for ``combination``, and the mask."""
    mask = np.zeros(len(rows), dtype=bool)
    labels: List[int] = []
    costs: List[float] = []
    for i, row in enumerate(rows):
        out = (row.get("outcomes") or {}).get(combination)
        tok = outcome_tokens(out)
        if tok is None:
            continue
        mask[i] = True
        labels.append(int(outcome_correct(out)))
        costs.append(tok)
    return np.asarray(labels, dtype=int), np.asarray(costs, dtype=float), mask


def _rows_of(features: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    missing = [k for k in keys if k not in features.index]
    if missing:
        raise KeyError(f"{len(missing)} instance(s) have no routing features, e.g. {missing[:5]}")
    return features.loc[list(keys)]


def _spec_from_dict(data: Mapping[str, Any]) -> RouterSpec:
    return RouterSpec(classifier=ModelSpec(**data["classifier"]), regressor=ModelSpec(**data["regressor"]),
                      tau=float(data["tau"]), delta_uf=float(data["delta_uf"]))


def _versions(spec: RouterSpec) -> Dict[str, str]:
    out = {"python": platform.python_version(), "aim": aim.__version__}
    for module in ["numpy", "pandas", "sklearn", "scipy"] + sorted({spec.classifier.backend, spec.regressor.backend}):
        try:
            out[module] = str(importlib.import_module(module).__version__)
        except ImportError:
            out[module] = "missing"
    return out


class AIMRouter:
    """Correctness classifiers, token-cost regressors and calibrators for the seven combinations.

    Args:
        family: "vqa", "audio" or "video".
        feature_set: see :func:`input_columns`.
        drop_group: optional group removed from the full feature set.
        spec: model configuration; defaults to ``aim.config.ROUTER[family]``.
        tau, delta_uf: selection thresholds; default to the values of ``spec``.
        seed: ``random_state`` of every model and PCA.
        use_media: include the media blocks (and media-based similarity features) when the
            evidence-availability group is active.
    """

    def __init__(self, family: str, feature_set: str = "all", drop_group: Optional[str] = None, *,
                 spec: Optional[RouterSpec] = None, tau: Optional[float] = None, delta_uf: Optional[float] = None,
                 seed: int = DEFAULT_SEED, use_media: bool = True):
        self.family = family
        self.feature_set = feature_set
        self.drop_group = drop_group
        self.columns = input_columns(family, feature_set, drop_group)
        self.spec = spec or ROUTER[family]
        self.tau = float(self.spec.tau if tau is None else tau)
        self.delta_uf = float(self.spec.delta_uf if delta_uf is None else delta_uf)
        self.threshold_source = "config"
        self.seed = int(seed)
        self.use_media = bool(use_media) and feature_set != fg.COT_GROUP
        self.inputs = ModelInputs(family, self.columns, use_media=self.use_media, seed=self.seed)
        self.classifiers: Dict[str, Any] = {}
        self.regressors: Dict[str, Any] = {}
        self.calibrators: Dict[str, PlattCalibrator] = {}
        self.training_info: Dict[str, Any] = {}

    # -- properties ---------------------------------------------------------

    @property
    def needs_media(self) -> bool:
        """True if feature extraction or the model input uses media embeddings."""
        if not self.use_media:
            return False
        return self.inputs.media_blocks or any(c in MEDIA_SIMILARITY_COLUMNS for c in self.columns)

    @property
    def fitted(self) -> bool:
        return all(c in self.classifiers and c in self.regressors and c in self.calibrators for c in COMBINATIONS)

    # -- features -----------------------------------------------------------

    def featurize(self, records: Sequence[Mapping[str, Any]], text_encoder, media=None,
                  relevance_noise_sigma: Optional[float] = None, relevance_noise_seed: int = 0) -> pd.DataFrame:
        """Routing features of ``records`` for this router's feature set (see :func:`featurize`)."""
        return featurize(records, self.family, self.feature_set, text_encoder=text_encoder,
                         media_embeddings=media if self.use_media else None,
                         relevance_noise_sigma=relevance_noise_sigma, relevance_noise_seed=relevance_noise_seed)

    # -- training -----------------------------------------------------------

    def fit(self, train_rows: Sequence[Mapping[str, Any]], val_rows: Sequence[Mapping[str, Any]],
            features: pd.DataFrame, text_encoder, media=None) -> "AIMRouter":
        """Fit the input transforms and models on ``train_rows`` and the Platt calibrators on ``val_rows``.

        ``features`` holds the routing features of (at least) every train and validation row, indexed
        by :func:`instance_key`; labels come only from ``outcomes`` and ``phase1_score`` of the rows.
        """
        check_training_rows(list(train_rows) + list(val_rows), self.family)
        train_keys = [instance_key(r) for r in train_rows]
        val_keys = [instance_key(r) for r in val_rows]
        if set(train_keys) & set(val_keys):
            raise LeakageError("The training and validation splits share instances")
        media = media if self.use_media else None
        f_train, f_val = _rows_of(features, train_keys), _rows_of(features, val_keys)
        phase1_correct = [is_correct(r.get("phase1_score")) for r in train_rows]
        self.inputs.fit(f_train, phase1_correct, text_encoder, media)
        x_train = self.inputs.transform(f_train, text_encoder, media).to_numpy()
        x_val = self.inputs.transform(f_val, text_encoder, media).to_numpy() if val_keys else None
        info: Dict[str, Any] = {}
        for comb in COMBINATIONS:
            labels, costs, mask = outcome_targets(train_rows, comb)
            if mask.sum() < 2:
                raise ValueError(f"Combination {comb}: only {int(mask.sum())} training instance(s) have an outcome; "
                                 "the router needs outcomes of all seven combinations on the auxiliary data")
            if (~mask).any():
                LOG.warning("Combination %s: %d training instance(s) lack an outcome and are not used for its models",
                            comb, int((~mask).sum()))
            x = x_train[mask]
            if labels.min() == labels.max():
                LOG.warning("Combination %s: every training label is %s; using a constant correctness model",
                            comb, bool(labels[0]))
                clf = ConstantClassifier(float(labels[0]))
            else:
                clf = make_classifier(self.spec.classifier, self.seed).fit(x, labels)
            reg = make_regressor(self.spec.regressor, self.seed).fit(x, costs)
            val_labels, _, val_mask = outcome_targets(val_rows, comb)
            raw = clf.predict_proba(x_val[val_mask])[:, 1] if x_val is not None and val_mask.any() else np.zeros(0)
            platt = PlattCalibrator().fit(raw, val_labels)
            if platt.identity:
                LOG.warning("Combination %s: the validation labels contain fewer than two classes; raw "
                            "probabilities are used without Platt scaling", comb)
            self.classifiers[comb], self.regressors[comb], self.calibrators[comb] = clf, reg, platt
            info[comb] = {"n_train": int(mask.sum()), "n_val": int(val_mask.sum()),
                          "train_positive_rate": float(labels.mean()),
                          "constant_classifier": isinstance(clf, ConstantClassifier),
                          "platt_identity": platt.identity}
        self.training_info = {"n_train": len(train_keys), "n_val": len(val_keys), "combinations": info}
        return self

    # -- inference ----------------------------------------------------------

    def predict(self, features: pd.DataFrame, text_encoder, media=None,
                feature_hook: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None
                ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Calibrated correctness probabilities P and predicted MAD token costs C (rows x combinations)."""
        if not self.fitted:
            raise RuntimeError("The router is not fitted")
        P = pd.DataFrame(index=features.index, columns=list(COMBINATIONS), dtype=float)
        C = pd.DataFrame(index=features.index, columns=list(COMBINATIONS), dtype=float)
        if len(features) == 0:
            return P, C
        x = self.inputs.transform(features, text_encoder, media if self.use_media else None, feature_hook).to_numpy()
        for comb in COMBINATIONS:
            raw = np.asarray(self.classifiers[comb].predict_proba(x))[:, 1]
            P[comb] = self.calibrators[comb].predict(raw)
            C[comb] = np.maximum(np.asarray(self.regressors[comb].predict(x), dtype=float), 0.0)
        return P, C

    def route(self, features: pd.DataFrame, text_encoder, media=None,
              feature_hook: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None) -> Dict[str, Decision]:
        """Routing decision per feature row (keyed like ``features``)."""
        P, C = self.predict(features, text_encoder, media, feature_hook)
        return decide(P, C, self.tau, self.delta_uf)

    # -- persistence --------------------------------------------------------

    def save(self, out_dir, extra: Optional[Mapping[str, Any]] = None) -> Path:
        """Write ``router.json`` and the joblib artifacts to ``out_dir``."""
        import joblib
        if not self.fitted:
            raise RuntimeError("The router is not fitted")
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        if self.inputs.confidence_calibrator is not None:
            joblib.dump(self.inputs.confidence_calibrator, out / "confidence_calibrator.joblib")
        if self.inputs.text_pca is not None:
            joblib.dump(self.inputs.text_pca, out / "pca_text.joblib")
        if self.inputs.media_pca is not None:
            joblib.dump(self.inputs.media_pca, out / f"pca_{X_MODALITY[self.family]}.joblib")
        for comb in COMBINATIONS:
            cid = combination_id(comb)
            joblib.dump(self.classifiers[comb], out / f"clf_{cid}.joblib")
            joblib.dump(self.calibrators[comb], out / f"platt_{cid}.joblib")
            joblib.dump(self.regressors[comb], out / f"reg_{cid}.joblib")
        meta: Dict[str, Any] = {
            "family": self.family, "feature_set": self.feature_set, "drop_group": self.drop_group,
            "columns": self.columns, "numeric_columns": self.inputs.numeric, "text_columns": self.inputs.text,
            "use_media": self.use_media, "media_blocks": bool(self.inputs.media_blocks and self.inputs.media_pca is not None),
            "fill_confidence": self.inputs.fill_confidence, "model_input_columns": self.inputs.output_columns,
            "spec": asdict(self.spec), "tau": self.tau, "delta_uf": self.delta_uf,
            "threshold_source": self.threshold_source, "calibration": "platt",
            "calibration_flag_margin": CALIBRATION_FLAG_MARGIN, "seed": self.seed,
            "combinations": list(COMBINATIONS), "training": self.training_info, "versions": _versions(self.spec),
        }
        if extra:
            meta.update(extra)
        (out / ROUTER_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, model_dir) -> "AIMRouter":
        """Load a router saved by :meth:`save`. Only load model folders you produced yourself:
        joblib files can execute code when unpickled."""
        import joblib
        folder = Path(model_dir)
        path = folder / ROUTER_FILE
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; train a router with `python -m aim.train` first")
        meta = json.loads(path.read_text(encoding="utf-8"))
        router = cls(meta["family"], meta["feature_set"], meta.get("drop_group"), spec=_spec_from_dict(meta["spec"]),
                     tau=meta["tau"], delta_uf=meta["delta_uf"], seed=meta["seed"], use_media=meta["use_media"])
        if router.columns != list(meta["columns"]):
            raise LeakageError(f"{path} lists input columns that differ from the allow-listed feature set "
                               f"{meta['feature_set']!r}")
        router.threshold_source = meta.get("threshold_source", "config")
        inputs = router.inputs
        inputs.media_blocks = bool(meta["media_blocks"])
        if inputs.fill_confidence:
            inputs.confidence_calibrator = joblib.load(folder / "confidence_calibrator.joblib")
        if inputs.text:
            inputs.text_pca = joblib.load(folder / "pca_text.joblib")
        if inputs.media_blocks:
            inputs.media_pca = joblib.load(folder / f"pca_{X_MODALITY[router.family]}.joblib")
        inputs.output_columns = inputs._column_names()
        if inputs.output_columns != list(meta["model_input_columns"]):
            raise ValueError(f"{path}: the saved model-input columns do not match the loaded transforms")
        for comb in COMBINATIONS:
            cid = combination_id(comb)
            router.classifiers[comb] = joblib.load(folder / f"clf_{cid}.joblib")
            router.calibrators[comb] = joblib.load(folder / f"platt_{cid}.joblib")
            router.regressors[comb] = joblib.load(folder / f"reg_{cid}.joblib")
        router.training_info = meta.get("training", {})
        current = _versions(router.spec)
        changed = {k: (v, current.get(k)) for k, v in (meta.get("versions") or {}).items() if current.get(k) != v}
        if changed:
            LOG.warning("Router in %s was saved with different package versions (saved, current): %s", folder, changed)
        return router
