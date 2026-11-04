"""Single source of truth for every AIM setting.

Code anywhere in the repository reads these constants instead of hard-coding
numbers, so the defaults always reproduce the reference configuration.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

# ---------------------------------------------------------------------------
# Task families and datasets
# ---------------------------------------------------------------------------
FAMILIES: Tuple[str, ...] = ("vqa", "audio", "video")

FAMILY_DISPLAY: Dict[str, str] = {"vqa": "VQA", "audio": "Audio-QA", "video": "Video-QA"}

#: Name of the task-dependent modality X per family.
X_MODALITY: Dict[str, str] = {"vqa": "image", "audio": "audio", "video": "video"}

#: Auxiliary datasets used to train the router, disjoint from every benchmark.
AUX_DATASETS: Dict[str, Tuple[str, ...]] = {
    "vqa": ("Visual7W", "CLEVR"),
    "audio": ("AudioMCQ",),
    "video": ("VideoMME",),
}
#: Number of auxiliary instances per family ("500 auxiliary instances for VQA and 250 each ...").
AUX_INSTANCES: Dict[str, int] = {"vqa": 500, "audio": 250, "video": 250}

#: Evaluation benchmarks. None of them is used for router training or threshold tuning.
EVAL_DATASETS: Dict[str, Tuple[str, ...]] = {
    "vqa": ("GQA", "OKVQA", "VCR", "VQAv2"),
    "audio": ("Clotho", "DCASE"),
    "video": ("IntentQA", "NextQA"),
}

#: Display name of each dataset key (tables and README).
DATASET_DISPLAY: Dict[str, str] = {
    "Visual7W": "Visual7W", "CLEVR": "CLEVR", "AudioMCQ": "AudioMCQ", "VideoMME": "Video-MME",
    "GQA": "GQA", "OKVQA": "OKVQA", "VCR": "VCR", "VQAv2": "VQA-v2",
    "Clotho": "Clotho", "DCASE": "DCASE", "IntentQA": "IntentQA", "NextQA": "NextQA",
}


def family_of(dataset: str) -> str:
    """Return the task family ("vqa", "audio" or "video") of a dataset key."""
    for fam in FAMILIES:
        if dataset in AUX_DATASETS[fam] or dataset in EVAL_DATASETS[fam]:
            return fam
    known = set(sum(AUX_DATASETS.values(), ()) + sum(EVAL_DATASETS.values(), ()))
    raise KeyError(f"Unknown dataset {dataset!r}; expected one of {sorted(known)}")


# ---------------------------------------------------------------------------
# LLM agents
# ---------------------------------------------------------------------------
#: Primary backbone and the cross-backbone model.
DEFAULT_MODEL = "gemini-2.5-flash"
CROSS_BACKBONE_MODEL = "gpt-5.4-nano"
#: Model name -> provider. GPT-5.4-nano accepts text and images only.
MODEL_PROVIDERS: Dict[str, str] = {"gemini-2.5-flash": "gemini", "gpt-5.4-nano": "openai"}
MODEL_INPUT_MODALITIES: Dict[str, Tuple[str, ...]] = {
    "gemini-2.5-flash": ("text", "image", "audio", "video"),
    "gpt-5.4-nano": ("text", "image"),
}
TEMPERATURE = 0.0
MAX_OUTPUT_TOKENS = 512
#: Gemini 2.5 Flash counts "thinking" tokens against the output cap; thinking is
#: disabled so that the 512-token maximum applies to the visible answer.
GEMINI_THINKING_BUDGET = 0

# ---------------------------------------------------------------------------
# Multi-agent debate protocol
# ---------------------------------------------------------------------------
#: Three agents in affirmative, negative and judge roles.
DEBATE_ROLES: Tuple[str, ...] = ("Affirmative", "Negative", "Judge")
#: At most five rounds; the judge must produce a final answer at the fifth round.
MAX_ROUNDS = 5

# ---------------------------------------------------------------------------
# Phase 1: structured baseline agent
# ---------------------------------------------------------------------------
#: Up to K task-dependent modality summaries per instance.
K_REGIONS = 3

# ---------------------------------------------------------------------------
# Temporal compression of routed audio segments / video clips
# ---------------------------------------------------------------------------
#: r = 2.5 for Clotho and IntentQA, r = 1 (no compression) for DCASE and NextQA.
TEMPORAL_COMPRESSION: Dict[str, float] = {"Clotho": 2.5, "IntentQA": 2.5, "DCASE": 1.0, "NextQA": 1.0}


def compression_ratio(dataset: str) -> float:
    """Return the temporal compression ratio r for ``dataset`` (1.0 = no compression)."""
    return float(TEMPORAL_COMPRESSION.get(dataset, 1.0))


# ---------------------------------------------------------------------------
# Phase 2: routing features
# ---------------------------------------------------------------------------
FEATURE_COUNTS: Dict[str, int] = {"vqa": 109, "audio": 98, "video": 100}
TEXT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
IMAGE_ENCODER = "openai/clip-vit-base-patch32"          # CLIP ViT-B/32
AUDIO_ENCODER = "facebook/wav2vec2-base"
VIDEO_ENCODER = "x3d_m"                                  # X3D-M
AUDIO_SAMPLE_RATE = 16_000
PCA_DIMS: Dict[str, int] = {"text": 32, "image": 32, "audio": 16, "video": 32}
TEXT_MAX_WORDS = 600
BATCH_SIZES: Dict[str, int] = {"text": 64, "image": 32, "audio": 4}

# ---------------------------------------------------------------------------
# Phase 3: adaptive modality router
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """Gradient-boosted tree configuration of one router model."""

    backend: str          # "catboost" | "lightgbm" | "xgboost"
    n_estimators: int
    max_depth: int
    learning_rate: float
    loss: str             # "binary_cross_entropy" | "rmse"


@dataclass(frozen=True)
class RouterSpec:
    classifier: ModelSpec  # correctness classifier -> p(q, a)
    regressor: ModelSpec   # token-cost regressor   -> c(q, a)
    tau: float             # acceptance threshold
    delta_uf: float        # under-fusion pruning margin


_AV_ROUTER = RouterSpec(
    classifier=ModelSpec("xgboost", 300, 6, 0.05, "binary_cross_entropy"),
    regressor=ModelSpec("xgboost", 300, 5, 0.05, "rmse"),
    tau=0.55,
    delta_uf=0.10,
)

ROUTER: Dict[str, RouterSpec] = {
    "vqa": RouterSpec(
        classifier=ModelSpec("catboost", 380, 4, 0.03, "binary_cross_entropy"),
        regressor=ModelSpec("lightgbm", 330, 4, 0.03, "rmse"),
        tau=0.52,
        delta_uf=0.08,
    ),
    "audio": _AV_ROUTER,
    "video": _AV_ROUTER,
}

#: Margin between the self-reported and the calibrated confidence beyond which the baseline
#: answer is flagged as over- (+1) or under-confident (-1).
CALIBRATION_FLAG_MARGIN = 0.15

#: Probabilities p(q, a) are calibrated with Platt scaling on the validation split.
CALIBRATION = "sigmoid"

#: Split of the auxiliary data: router models are fit on "train", calibration and any
#: grid search use "val", and SHAP is computed on the held-out "test" split.
AUX_SPLIT_FRACTIONS: Dict[str, float] = {"train": 0.6, "val": 0.2, "test": 0.2}
DEFAULT_SEED = 0
#: Stability protocol: 3 inference runs and 5 router seeds.
STABILITY_SEEDS: Tuple[int, ...] = (0, 1, 2, 3, 4)
STABILITY_RUNS = 3

# ---------------------------------------------------------------------------
# Robustness study
# ---------------------------------------------------------------------------
PERTURB_SIGMA = 0.1          # epsilon ~ N(0, 0.1^2)
MISLOCATE_FRACTION = 1 / 3   # move one third of the regions / segments / clips

#: Instances sampled per question type for the best-combination distribution.
BEST_COMBINATION_PER_TYPE: Dict[str, int] = {"vqa": 500, "audio": 100, "video": 100}
