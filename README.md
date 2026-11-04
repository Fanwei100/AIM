<h1 align="center">AIM: Adaptive Interaction in Multi-Agent Debate for Multimodal LLM Inference</h1>

<p align="center">
  <a href="https://openreview.net/forum?id=RGMuCsE9Er"><img alt="NeurIPS 2026 Poster" src="https://img.shields.io/badge/NeurIPS%202026-Poster-6f42c1"></a>
  <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="Backbones" src="https://img.shields.io/badge/LLM-Gemini%202.5%20Flash%20%7C%20GPT--5.4--nano-1a73e8">
  <a href="LICENSE"><img alt="License: GPL-3.0" src="https://img.shields.io/badge/license-GPL--3.0-2ea44f"></a>
</p>

<p align="center">
  <b>Wei Fan</b><sup>1</sup> &nbsp;·&nbsp; <b>JinYi Yoon</b><sup>2,*</sup> &nbsp;·&nbsp; <b>Bo Ji</b><sup>1,*</sup><br>
  <sup>1</sup>Virginia Tech &nbsp;&nbsp; <sup>2</sup>Inha University &nbsp;&nbsp; <sup>*</sup>Corresponding authors
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=RGMuCsE9Er">📄 Paper</a> &nbsp;•&nbsp;
  <a href="#-framework">🧭 Framework</a> &nbsp;•&nbsp;
  <a href="#-main-results">📊 Results</a> &nbsp;•&nbsp;
  <a href="#-quick-start">🚀 Quick start</a> &nbsp;•&nbsp;
  <a href="#-reproducing-the-experiments">🔁 Reproduce</a> &nbsp;•&nbsp;
  <a href="#-citation">📝 Citation</a>
</p>

---

## 💡 Brief Introduction

Multi-Agent Debate (MAD) improves multimodal reasoning, but *how* agents exchange evidence is usually fixed in advance: they **describe** what they see or hear in text, or in a scene graph. Both turn fine-grained multimodal evidence into lossy prose — a small image region, a subtle acoustic cue or a brief event in a video gets paraphrased away, while long descriptions inflate the token bill.

**AIM** (*Adaptive Interaction in Multi-Agent Debate*) lets agents **show** the evidence instead, and decides per question how much of it to show:

- 🖼️ **Task-dependent modality interaction (X).** Agents exchange targeted regions of interest from the original input — image crops for VQA, audio segments for Audio-QA, spatio-temporal clips for Video-QA — alongside text (T) and graph (G) interaction.
- 🧭 **Per-instance routing.** Before the debate starts, a lightweight router picks one of seven combinations — T, G, X, T+G, T+X, G+X, T+G+X — from interpretable features of a single structured baseline answer.
- ⚖️ **Neither too little nor too much.** The router guards against *under-fusion* 😟 (decisive evidence is missing, so agents hallucinate) and *over-fusion* 💸 (redundant modalities inflate tokens without improving accuracy).

Across **8 benchmarks** in VQA, Audio-QA and Video-QA, AIM is the most accurate method on every benchmark: combining modalities beats the best single-modality baseline by up to **6.4%**, and AIM beats even the most accurate *fixed* combination on each benchmark by up to **4.2%** while cutting token cost by up to **53.4%**.

## 🧭 Framework

<p align="center">
  <img src="assets/aim_overview.png" width="100%" alt="AIM overview: (1) structured baseline agent, (2) interpretable routing feature extraction, (3) adaptive modality router">
</p>

| Phase | What happens | Code |
|---|---|---|
| ① **Structured baseline agent** | One LLM call returns a JSON object with a chain-of-thought answer and its confidence, a self-critique with a missing-evidence statement, and up to *K* = 3 region / segment / clip summaries, each with a caption and a confidence. | [`MAD/SingleRun.py`](MAD/SingleRun.py) |
| ② **Interpretable routing features** | 109 / 98 / 100 features (VQA / Audio-QA / Video-QA) in four groups: *evidence requirement*, *uncertainty*, *task-dependent evidence availability* (under-fusion risk) and *additional modality gain* (over-fusion risk). Computed locally — no extra LLM call. | [`aim/features.py`](aim/features.py) |
| ③ **Adaptive modality router** | Predicts a calibrated correctness probability *p*(q, a) and a token cost *c*(q, a) for each of the seven combinations, then filters, prunes and picks the cheapest plausible one. | [`aim/router.py`](aim/router.py) |
| ④ **Debate** | Three agents — affirmative, negative and judge — debate for at most five rounds, exchanging only the selected interaction modalities. | [`MAD/Debate.py`](MAD/Debate.py) |

<details>
<summary><b>The routing rule</b></summary>

For a question *q* and each candidate *a* ∈ 𝒜 = {T, G, X, T+G, T+X, G+X, T+G+X}:

1. **Predict** a calibrated correctness probability $p(q,a)$ and a token-cost estimate $c(q,a)$.
2. **Filter**: keep $\mathcal{C}(q)=\{a : p(q,a)\ge\tau\}$. If $\mathcal{C}(q)=\emptyset$, return $\arg\max_a p(q,a)$.
3. **Prune under-fusion**: drop $a\in\mathcal{C}(q)$ if a strictly larger combination $s\in\mathcal{C}(q)$ with $a\subset s$ has $p(q,s)-p(q,a)>\Delta_{\mathrm{UF}}$.
4. **Prune over-fusion**: return $\arg\min_{a\in\mathcal{C}'(q)} c(q,a)$, breaking ties by the higher $p(q,a)$.

Defaults: τ = 0.52, Δ<sub>UF</sub> = 0.08 for VQA; τ = 0.55, Δ<sub>UF</sub> = 0.10 for Audio-QA and Video-QA.
</details>

## 🔍 Why adapt? No single combination is best

The best combination for an instance is the correct one with the lowest token cost. Its distribution is far from uniform: T+X dominates object, attribute and action questions, G+X dominates spatial and counting questions, and knowledge and causal questions spread across many combinations.

## 📊 Main Results

**Accuracy (%) / average tokens per instance** with Gemini 2.5 Flash. **Bold** = best accuracy per benchmark; *italic* = most accurate fixed combination.

| Dataset | T | G | X | T+G | T+X | G+X | T+G+X | **AIM** |
|---|---|---|---|---|---|---|---|---|
| GQA | 68.9 / 6,615 | 60.6 / 8,921 | 71.2 / 6,455 | 70.8 / 6,997 | *77.6* / 6,060 | 76.4 / 6,612 | 77.5 / 7,833 | **80.1** / 6,334 |
| OKVQA | 89.8 / 7,803 | 89.6 / 9,871 | 90.4 / 7,782 | 89.8 / 8,114 | 93.4 / 5,928 | 91.2 / 7,791 | *93.5* / 9,773 | **93.8** / 6,775 |
| VCR | 77.6 / 12,572 | 78.4 / 12,588 | 79.2 / 12,202 | 77.6 / 10,062 | 79.8 / 7,869 | *81.1* / 10,861 | 79.6 / 10,977 | **84.2** / 7,788 |
| VQA-v2 | 81.0 / 8,796 | 77.6 / 10,583 | 81.7 / 7,530 | 81.0 / 9,332 | *84.0* / 7,012 | 81.7 / 8,185 | 81.1 / 9,317 | **87.7** / 7,006 |
| Clotho | 39.5 / 3,692 | 41.1 / 4,103 | 43.1 / 4,268 | 40.2 / 4,237 | 43.7 / 3,897 | 44.2 / 3,774 | *45.1* / 4,416 | **46.8** / 3,795 |
| DCASE | 47.6 / 3,772 | 44.4 / 7,145 | 48.7 / 4,137 | 48.0 / 4,960 | *50.9* / 3,967 | 48.9 / 4,266 | 49.8 / 5,196 | **51.8** / 3,891 |
| IntentQA | 64.0 / 44.3K | 61.1 / 66.2K | 68.4 / 109.7K | 66.8 / 56.2K | *71.2* / 98.2K | 70.0 / 102.4K | 70.8 / 100.2K | **75.4** / 45.8K |
| NextQA | 72.4 / 39.8K | 74.2 / 48.6K | 75.2 / 100.9K | 74.4 / 43.9K | 76.4 / 90.2K | 74.4 / 97.1K | *77.2* / 99.8K | **78.8** / 48.6K |

<details>
<summary><b>Hallucination (FaithScore) and single-group routers</b></summary>

**FaithScore** (higher = better grounded):

| Dataset | T | G | X | T+G | T+X | G+X | T+G+X | AIM |
|---|---|---|---|---|---|---|---|---|
| GQA | 0.61 | 0.50 | 0.64 | 0.64 | 0.71 | 0.66 | 0.69 | **0.72** |
| OKVQA | 0.67 | 0.64 | 0.76 | 0.78 | 0.80 | 0.76 | 0.80 | **0.81** |
| VCR | 0.63 | 0.66 | 0.66 | 0.68 | 0.68 | **0.75** | **0.75** | **0.75** |
| VQA-v2 | 0.71 | 0.63 | 0.74 | 0.77 | **0.78** | 0.74 | 0.77 | 0.77 |
| Clotho | 0.76 | 0.69 | 0.77 | 0.78 | 0.82 | **0.87** | 0.81 | 0.84 |
| DCASE | 0.67 | 0.64 | 0.67 | 0.68 | **0.70** | 0.68 | 0.69 | **0.70** |
| IntentQA | 0.82 | 0.81 | 0.83 | **0.84** | **0.84** | 0.83 | 0.82 | **0.84** |
| NextQA | 0.84 | 0.82 | 0.86 | 0.87 | 0.86 | **0.88** | **0.88** | **0.88** |

**Single-group adaptive routers** (accuracy % / tokens) — no router that uses only one feature group is more accurate than AIM on any benchmark:

| Dataset | Question type | Confidence | Missing evidence | Cost-aware | **AIM** |
|---|---|---|---|---|---|
| GQA | 78.9 / 6,508 | 78.3 / 6,634 | 78.7 / 6,673 | 78.1 / 6,102 | **80.1** / 6,334 |
| OKVQA | 93.5 / 6,897 | 93.2 / 6,767 | 93.4 / 6,994 | 93.5 / 6,433 | **93.8** / 6,775 |
| VCR | 83.7 / 8,417 | 82.1 / 9,332 | 82.4 / 8,937 | 81.6 / 7,943 | **84.2** / 7,788 |
| VQA-v2 | 86.4 / 7,570 | 85.2 / 8,434 | 86.1 / 8,892 | 85.6 / 7,789 | **87.7** / 7,006 |
| Clotho | 46.2 / 3,891 | 45.7 / 3,706 | 46.0 / 3,809 | 44.1 / 3,778 | **46.8** / 3,795 |
| DCASE | 49.7 / 3,987 | 50.9 / 4,382 | 51.1 / 4,208 | 50.5 / 3,902 | **51.8** / 3,891 |
| IntentQA | 72.2 / 55.9K | 71.0 / 45.8K | 71.6 / 53.7K | 70.2 / 44.9K | **75.4** / 45.8K |
| NextQA | 78.7 / 49.1K | 77.9 / 48.6K | **78.8** / 52.5K | 74.9 / 44.7K | **78.8** / 48.6K |
</details>

<details>
<summary><b>Interpretability: SHAP feature importance</b></summary>

For the VQA correctness classifier, uncertainty cues carry 38.1% of the total SHAP importance.
</details>

## 🚀 Quick Start

### 1. Install

```bash
git clone https://github.com/Fanwei100/AIM.git && cd AIM
conda env create -f environment.yml && conda activate aim      # Python 3.11 + ffmpeg
# or: python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

FFmpeg must be on your `PATH` for audio/video clipping (`brew install ffmpeg` or `sudo apt-get install ffmpeg`).

### 2. Credentials

```bash
cp .env.example .env      # then edit .env
```

| Variable | Needed for |
|---|---|
| `GOOGLE_API_KEYS` | Gemini 2.5 Flash (default backbone). One key or several comma-separated keys, selected with `--api_key_index`. `GOOGLE_API_KEY` / `GEMINI_API_KEY` also work. |
| `OPENAI_API_KEY` | GPT-5.4-nano (cross-backbone study on the VQA benchmarks; optional) |
| `HF_TOKEN` | gated Hugging Face dataset downloads |
| `AIM_DATA_ROOT` | dataset root (default `./data`) |

`.env` is git-ignored; no credential is ever stored in the code.

### 3. Data

All datasets live under `$AIM_DATA_ROOT/<VQA|AQA|VideoQA>/<Dataset>`; the docstring of each loader in `MAD/DataLoaders/` gives its source, split and expected layout, and `python main.py data check <Dataset>` verifies a folder.

| Role | VQA | Audio-QA | Video-QA |
|---|---|---|---|
| Router training (auxiliary, never evaluated) | Visual7W + CLEVR (250 + 250) | AudioMCQ (250) | Video-MME (250) |
| Evaluation benchmarks (never used for training or tuning) | GQA, OKVQA, VCR, VQA-v2 | Clotho, DCASE | IntentQA, NextQA |

## 🛠️ Running AIM

```mermaid
flowchart LR
    A["phase1<br/>structured baseline"] --> B["debate<br/>7 fixed combinations"]
    B --> C["aggregate<br/>instance tables"]
    C --> D["train<br/>router (auxiliary data)"]
    D --> E["evaluate<br/>benchmarks"]
    D --> F["route + debate<br/>online AIM"]
```

All stages run through [`main.py`](main.py) (`python main.py <stage> --help` lists the options). Example for VQA (Audio-QA and Video-QA are identical with their datasets and `--family audio|video`):

**1 — Router training data** (auxiliary datasets; one Phase-1 call per instance, then the debate under each of the seven combinations):

```bash
for D in Visual7W CLEVR; do
  python main.py phase1 --dataset $D --split aux
  for C in T G X T+G T+X G+X T+G+X; do
    python main.py debate --dataset $D --split aux --combination $C
  done
done
python main.py aggregate --family vqa --split aux \
    --phase1_dir outputs/phase1/gemini-2.5-flash/structured \
    --debate_dir outputs/debate/gemini-2.5-flash --out outputs/tables/vqa/aux.jsonl
```

**2 — Train the router** (60/20/20 train/validation/test split of the auxiliary table; calibration on validation):

```bash
python main.py train --family vqa --table outputs/tables/vqa/aux.jsonl --run aim
```

**3a — Evaluate on the benchmarks** (fixed baselines and AIM from the same debate runs; Tkn counts the structured baseline call plus the debate):

```bash
for D in GQA OKVQA VCR VQAv2; do
  python main.py phase1 --dataset $D --split eval
  for C in T G X T+G T+X G+X T+G+X; do python main.py debate --dataset $D --split eval --combination $C; done
done
python main.py aggregate --family vqa --split eval \
    --phase1_dir outputs/phase1/gemini-2.5-flash/structured \
    --debate_dir outputs/debate/gemini-2.5-flash --out outputs/tables/vqa/eval.jsonl
python main.py evaluate --model_dir models/vqa/aim --table outputs/tables/vqa/eval.jsonl --run aim
# -> outputs/eval/vqa/aim/{metrics.json, metrics.csv, routing.csv, decisions.csv}
```

**3b — Run AIM online** (debate only with the routed combination of each question):

```bash
python main.py phase1 --dataset GQA --split eval
python main.py route --model_dir models/vqa/aim --phase1_dir outputs/phase1/gemini-2.5-flash/structured \
    --datasets GQA --out outputs/plans/gqa.json
python main.py debate --dataset GQA --split eval --routing_plan outputs/plans/gqa.json
```

Every stage is resumable (existing records are skipped; `--overwrite` recomputes), accepts `--limit N` / `--ids FILE` for subsets, and `--workers N` for parallel calls.

## 🔁 Reproducing the Experiments

| Experiment | Command |
|---|---|
| Main results | steps 1-3a above |
| Stability over five router seeds | `python main.py train ... --seeds 0 1 2 3 4` then `python main.py evaluate --model_dir models/vqa/aim/seed_* --table ...` (mean ± std) |
| Single-group adaptive routers | `python main.py train ... --feature_set question_type` (or `confidence`, `missing_evidence`, `cost_aware`) |
| Leave-one-feature-group-out | `python main.py train ... --drop_group evidence_requirement` (or `uncertainty`, `evidence_availability`, `modality_gain`) |
| Structured prompt vs. plain CoT | `python main.py phase1 ... --prompt cot`, aggregate with `--phase1_dir outputs/phase1/gemini-2.5-flash/cot`, then `train ... --feature_set cot` |
| Robustness (no retraining) | `python main.py evaluate ... --perturb mask_statement` (or `shift_scores`, `wrong_confidence`, `mislocate_regions`, `flip_question_type`, `shift_confidence`, `mask_missing_evidence`, `shift_gain`) |
| Cross-backbone (GPT-5.4-nano, VQA) | add `--model gpt-5.4-nano` to `phase1` and `debate` |
| SHAP feature importance | `python main.py shap --model_dir models/vqa/aim --table outputs/tables/vqa/aux.jsonl` |
| Best combination per question type | `python main.py best-combination --table outputs/tables/vqa/eval.jsonl` |
| Token split, latency, training cost | `python main.py cost --tables outputs/tables/vqa/eval.jsonl --aux_table outputs/tables/vqa/aux.jsonl --debate_dir outputs/debate/gemini-2.5-flash --plan outputs/plans/vqa.json --price_input <USD/1M> --price_output <USD/1M>` (plan from `python main.py route ... --datasets GQA OKVQA VCR VQAv2 --out outputs/plans/vqa.json`) |

## ⚙️ Default Configuration

All defaults live in [`aim/config.py`](aim/config.py).

| Setting | Value |
|---|---|
| Backbone / decoding | Gemini 2.5 Flash, temperature 0.0, ≤ 512 output tokens (thinking disabled) |
| Debate | affirmative, negative, judge; ≤ 5 rounds; stops when the judge concludes |
| Structured baseline | ≤ 3 regions / segments / clips (K = 3) |
| Temporal compression *r* | 2.5 for Clotho and IntentQA, 1 (none) for DCASE and NextQA |
| Encoders | all-MiniLM-L6-v2 (text), CLIP ViT-B/32 (image), wav2vec2-base at 16 kHz (audio), X3D-M (video) |
| PCA | 32 (text, image, video), 16 (audio, shared across segments) |
| VQA router | CatBoost classifier (380 trees, depth 4, lr 0.03) + LightGBM regressor (330, 4, 0.03); τ = 0.52, Δ<sub>UF</sub> = 0.08 |
| Audio / Video router | XGBoost classifier (300, 6, 0.05) + XGBoost regressor (300, 5, 0.05); τ = 0.55, Δ<sub>UF</sub> = 0.10 |

## 📁 Repository Structure

```text
AIM/
├── main.py                 # unified entry point: python main.py <stage> ...
├── aim/                    # routing core
│   ├── config.py           # all default settings
│   ├── modalities.py       # the seven interaction-modality combinations
│   ├── phase1_schema.py    # structured baseline output: schema and parser
│   ├── metrics.py          # answer scoring
│   ├── textops.py, features.py, feature_groups.py, embeddings.py   # routing features
│   ├── router.py, train.py, evaluate.py, route.py, aggregate.py, labels.py
│   ├── perturb.py          # robustness perturbations
│   └── analysis/           # SHAP, best-combination distribution, cost report
├── MAD/                    # multi-agent debate engine
│   ├── SingleRun.py        # structured baseline agent
│   ├── Debate.py, DebateManager.py
│   ├── Configs/            # structured-baseline prompts and debate templates
│   ├── utils/              # LLM backends, agents, crops / clips / compression
│   └── DataLoaders/        # dataset loaders and registry
└── assets/                 # overview figure used in this README
```

## 📝 Citation

If you find AIM useful, please cite:

```bibtex
@inproceedings{fan2026aim,
  title     = {{AIM}: Adaptive Interaction in Multi-Agent Debate for Multimodal {LLM} Inference},
  author    = {Fan, Wei and Yoon, JinYi and Ji, Bo},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  url       = {https://openreview.net/forum?id=RGMuCsE9Er}
}
```

## 🙏 Acknowledgements

- The debate engine (`MAD/utils/agent.py`, `MAD/DebateManager.py`, `MAD/Debate.py`) is adapted from **[MAD: Multi-Agent Debate](https://github.com/Skytliang/Multi-Agents-Debate)** (Liang et al., EMNLP 2024), released under GPL-3.0.
- Graph-based interaction follows the blueprint-graph debate of **BDoG** (Zheng et al., ACM MM 2024).
- This research was supported in part by the Commonwealth Cyber Initiative (CCI) and the National Research Foundation of Korea (NRF) grant funded by the Korea government (MSIT) (No. RS-2026-25602748).

## 📜 License

This project is released under the [GNU General Public License v3.0](LICENSE), inherited from the MAD code base it builds on. Datasets keep their original licenses; this repository ships no dataset content.
