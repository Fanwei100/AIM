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
  <a href="#-quick-start">🚀 Quick start</a> &nbsp;•&nbsp;
  <a href="#-reproducing-the-experiments">🔁 Reproduce</a> &nbsp;•&nbsp;
  <a href="#-citation">📝 Citation</a>
</p>

---

## 💡 Overview

**AIM** (*Adaptive Interaction in Multi-Agent Debate*) lets debating agents exchange evidence through text (T), scene graphs (G) or task-dependent modality interaction (X): image crops for VQA, audio segments for Audio-QA and spatio-temporal clips for Video-QA. Before each debate, a lightweight router picks one of seven combinations (T, G, X, T+G, T+X, G+X, T+G+X) from interpretable features of a single structured baseline answer, avoiding both under-fusion (decisive evidence is missing) and over-fusion (redundant modalities inflate token cost).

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

## 📜 License

This project is released under the [GNU General Public License v3.0](LICENSE), inherited from the MAD code base it builds on. Datasets keep their original licenses; this repository ships no dataset content.
