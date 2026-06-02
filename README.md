# 🏦 AI-Powered Credit Risk Intelligence Platform

An end-to-end credit-risk platform built on the **Home Credit Default Risk**
dataset. It predicts an applicant's probability of default, turns it into a
0–1000 risk score and a Low/Medium/High band, explains every decision with
SHAP, derives human-readable credit rules from the model, and lets analysts
**query the data in plain English** — all behind a multi-section Streamlit UI
and a one-command Docker deployment.

---

## ✨ What it does (the 6 deliverables)

| # | Capability | Where |
|---|------------|-------|
| 1 | **EDA** — data quality, feature groups, ≥6 quantified insights | `notebooks/eda.py`, `notebooks/eda.ipynb`, UI tab 1 |
| 2 | **Talk-to-Data** — natural language → validated SQL → answer | `src/talk_to_data/`, UI tab 5 |
| 3 | **ML model** — default probability, risk score, risk band | `src/ml/train.py`, `src/ml/predict.py` |
| 4 | **Explainable AI** — per-prediction SHAP attributions | `src/ml/predict.py`, UI tab 3 |
| 5 | **Decision rules** — IF/THEN policy from a surrogate tree | `src/ml/evaluate.py`, UI tab 4 |
| 6 | **Deployment** — Dockerfile, docker-compose, Streamlit UI | `Dockerfile`, `docker-compose.yml`, `app.py` |

---

## 🚀 Quick start

### Option A — Docker (recommended, one command)

```bash
docker-compose up --build
# then open http://localhost:8501
```

On first start the container automatically generates a dataset (synthetic if no
real Kaggle CSV is present), trains the model, builds the SQLite database, and
derives the decision rules. Nothing else to configure.

### Option B — Local Python

```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt

streamlit run app.py        # self-bootstraps: trains on first launch
# open http://localhost:8501
```

Prefer to do the steps explicitly?

```bash
python -m src.data.loader   # generate data + build the SQLite DB
python -m src.ml.train      # train model + build DB + derive rules
streamlit run app.py        # launch the UI
```

---

## 📊 Using the real Kaggle data

The genuine dataset is ~700 MB and needs a Kaggle login, so it is **not**
committed. To use it, download it from
<https://www.kaggle.com/competitions/home-credit-default-risk/data> and drop the
CSVs into `./data/`:

```
data/application_train.csv
data/bureau.csv            # optional, adds bureau features
```

The loader auto-detects real files and prefers them over the synthetic sample.
On real data the model typically scores **ROC-AUC ≈ 0.74–0.78** (vs ≈0.71 on the
synthetic demo). Delete `models/*.pkl` and restart to retrain on the new data.

---

## 🧠 Talk-to-Data (optional LLM)

Works **with no API key** out of the box: a deterministic keyword router answers
the core analytical questions offline, so the tab always demonstrates ≥5 working
queries. For open-ended natural language, supply any OpenAI-compatible key:

```bash
# Local: export before running, or put in a .env file
export LLM_API_KEY=sk-...                       # OpenAI
# export LLM_BASE_URL=https://api.groq.com/openai/v1   # e.g. Groq
# export LLM_MODEL=llama-3.3-70b-versatile

# Docker: pass it through compose
LLM_API_KEY=sk-... docker-compose up --build
```

Recognised environment variables (all optional, sensible defaults):
`LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`, `RANDOM_STATE`, `TEST_SIZE`,
`MAX_TRAIN_ROWS`, `RISK_LOW_MAX`, `RISK_MEDIUM_MAX`, `SQL_ROW_LIMIT`, `LOG_LEVEL`.

---

## 🏗️ Architecture

```
            ┌──────────────┐   generate / load   ┌──────────────┐
 data/ CSVs │  loader.py   │ ──────────────────► │  SQLite DB   │ ◄── Talk-to-Data
 (or synth) │ preprocessor │                     │ applications │     (NL → SQL)
            └──────┬───────┘                     └──────────────┘
                   │ features
                   ▼
            ┌──────────────┐   persist    ┌────────────────────────┐
            │  train.py    │ ───────────► │ model.pkl + metadata    │
            │  (LightGBM / │              │ preprocessor.pkl        │
            │   sklearn)   │              │ decision_rules.json     │
            └──────┬───────┘              └────────────────────────┘
                   │
        ┌──────────┼───────────────┬─────────────────┐
        ▼          ▼               ▼                 ▼
   predict.py  evaluate.py   SHAP explain      rules (IF/THEN)
   (score/band) (ROC/PR/KS)   (per applicant)  (surrogate tree)
        └──────────┴───────────────┴─────────────────┘
                            │
                            ▼
                   Streamlit UI (app.py)
       Overview·Predict·Explain·Rules·Talk-to-Data
```

Everything is wrapped by `Dockerfile` + `docker-compose.yml`; the container
trains once on first boot (if no artifacts exist) and serves the UI.

---

## 🤖 Model rationale

- **Algorithm:** gradient-boosted trees — **LightGBM** when available, with an
  automatic fallback to scikit-learn's `HistGradientBoostingClassifier`. Both
  capture non-linear interactions, handle mixed/missing tabular data, and expose
  feature importances that feed SHAP and the rule extractor.
- **Class imbalance (~16% positives):** handled with
  `scale_pos_weight = n_negative / n_positive` (no resampling, so the data
  distribution is preserved) plus a low **0.20** decision threshold that favours
  recall (catching defaulters matters more than precision here).
- **Evaluation:** **ROC-AUC, PR-AUC and the KS statistic** — never accuracy,
  which is misleading on imbalanced data. A confusion matrix at the operating
  threshold is reported too.
- **Risk score / bands:** `score = probability × 1000`; `Low < 0.08 ≤ Medium <
  0.20 ≤ High`, mapped to `APPROVE / REVIEW / DECLINE`.

---

## 🛡️ Talk-to-Data safety & hallucination control

The NL→SQL layer is defence-in-depth:

1. **Token-lean prompt** — only a compact `column TYPE` schema (no sample rows)
   and 5 shape-diverse few-shot examples; the model must return one JSON object.
2. **Independent validator** (`query_runner.py`) re-checks every query:
   SELECT-only, single statement, forbidden-keyword block (DROP/UPDATE/…),
   an `EXPLAIN` pass that rejects **hallucinated columns**, a read-only
   connection, and an enforced row `LIMIT`.
3. **Graceful degradation** — no key → deterministic offline router still works.

---

## 📐 Decision rules

A shallow **surrogate decision tree** (depth 4) is fitted to mimic the model's
risk predictions; each root-to-leaf path becomes a plain-English rule annotated
with the **historical default rate** and **population coverage**, plus a
**fidelity** score (how faithfully the rules reproduce the model). This gives a
credit team auditable policy that is consistent with the ML model, e.g.:

> *IF Average external credit score ≤ 0.38 AND Credit-to-income ratio > 3.45
> THEN risk = High (34.7% historical default, 14.3% of book)*

---
## 🧭 Major design decisions

A brief note on the key choices made and why:

- **Streamlit for the UI.** Python-native, so the whole stack is one language; lets a multi-section data app be built quickly without a separate frontend.
- **LightGBM with a scikit-learn fallback.** Best-in-class for tabular credit data, but degrades gracefully to `HistGradientBoostingClassifier` if LightGBM can't be installed — the app never hard-fails on a dependency.
- **Class imbalance via `scale_pos_weight`, not resampling.** Preserves the real data distribution while calibrating the decision boundary; paired with a recall-favouring 0.20 threshold because missing a defaulter costs more than a false alarm.
- **Threshold-independent metrics (ROC-AUC / PR-AUC / KS), never accuracy** — accuracy is misleading at ~16% positives.
- **SQLite for talk-to-data.** Zero-config, single-file, ships in the container; enough for the demo and keeps the deployment to one service.
- **NL→SQL with an independent safety gate.** The LLM only proposes SQL; a separate validator (SELECT-only, single statement, `EXPLAIN` column check, read-only connection, enforced LIMIT) decides what actually runs — defence in depth against unsafe or hallucinated queries.
- **Optional LLM with an offline fallback.** A deterministic keyword router answers the core questions with no API key, so the demo always works; supply a key (OpenAI-compatible, e.g. Groq) for open-ended natural language.
- **Surrogate-tree rules for explainability at the policy level.** A shallow tree mimics the model and is read out as IF/THEN rules with real default rates — auditable credit policy consistent with the ML model.
- **Synthetic data bundled, real Kaggle data auto-detected.** The ~700 MB Kaggle set needs a login and can't be committed, so a schema-matching synthetic generator makes the repo runnable out-of-the-box; drop real CSVs into `./data/` and they take over automatically.
- **Self-bootstrapping container.** First boot trains the model if no artifacts exist, so `docker-compose up --build` is genuinely one command.

---

## 📁 Project structure

```
credit_risk_platform/
├── data/                       # Home Credit CSVs (mounted; not committed to git)
├── documents/
│   └── project_presentation.pdf
├── notebooks/
│   ├── eda.ipynb               # Exploratory Data Analysis (notebook)
│   └── eda.py                  # Reusable EDA functions (also power the UI)
├── src/
│   ├── data/
│   │   ├── loader.py           # Load/generate data, join tables, build SQLite
│   │   └── preprocessor.py     # Cleaning, feature engineering, encoding, imputation
│   ├── ml/
│   │   ├── train.py            # Training pipeline (persists model + rules)
│   │   ├── predict.py          # Inference, risk scoring, SHAP explainability
│   │   └── evaluate.py         # Metrics (ROC-AUC/PR-AUC/KS) + rule derivation
│   ├── talk_to_data/
│   │   ├── nl_to_sql.py        # NL → SQL orchestration (LLM + offline fallback)
│   │   ├── query_runner.py     # SQL validation + safe read-only execution
│   │   └── prompt_templates.py # Versioned prompts + few-shot examples
│   └── utils/
│       ├── logger.py           # Logging setup
│       ├── config.py           # Central configuration (env-overridable)
│       ├── helpers.py          # Risk band/score, JSON helpers
│       └── docker_utils.py     # Path / readiness helpers
├── sql/
│   └── schema.sql              # Reference DDL for the applications table
├── models/                     # Saved artifacts (.pkl/.json) — generated, not committed
├── app.py                      # Streamlit UI (entry point, 5 sections)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚠️ Limitations & next steps

- Demo metrics are on **synthetic** data; real Kaggle data scores higher.
- Only the application + bureau tables are used; other Home Credit tables
  (previous applications, installments) could add signal.
- Single-node **SQLite** is great for the demo, not production scale.
- Next: hyperparameter tuning + probability calibration, swap SQLite → Postgres,
  add monitoring (data drift, PSI, fairness).

---


