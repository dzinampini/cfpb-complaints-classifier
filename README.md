# Consumer Financial Complaint Classification Using Classical Machine Learning
A supervised multiclass text classification project that categorizes **CFPB Consumer Complaint Database** narratives into normalized financial product categories using **TF-IDF** feature extraction and **Scikit-learn Multinomial Logistic Regression**, 

---

## Project Structure

```text
customer-ticket-classification-native/
├── README.md
├── requirements.txt                  # Pinned direct Python dependencies
├── task.toml                         # Experiment metadata & task description
└── environment/
    ├── Dockerfile                    # Multi-arch Python 3.14 container image
    ├── .dockerignore
    └── inputs/
        ├── code/
        │   ├── split_data.py         # Chronological + leak-free dataset splitter
        │   ├── load_data.py          # Data loading, temporal/retired-class filters, sample weights
        │   ├── tfidf.py              # Redaction-free float32 TF-IDF feature extraction (+ parallel transform)
        │   ├── parallel_loss.py      # Multi-threaded L-BFGS loss/gradient (fit-time only, same objective)
        │   ├── trainer.py            # Production training script (copied from train-v6.py)
        │   ├── evaluate.py           # Validation & held-out testing evaluation + plots/JSON
        │   ├── experiment.py         # End-to-end pipeline orchestrator
        │   ├── inference_api.py      # Programmatic service, CLI predictor & HTTP JSON API
        │   └── train.py .. train-v7.py  # Historical incremental training script versions
        ├── data/
        │   ├── raw/
        │   │   └── complaints_model_ready.csv
        │   └── processed/
        │       ├── training.csv
        │       ├── validation.csv
        │       └── testing.csv
        ├── logs/
        │   └── traces/               # Append-only structured JSONL execution traces
        └── runs/
            └── run-1 .. run-n/      # Self-contained experiment folders (config, model, logs, results)
```

---

## Dataset & Splitting Methodology

### Raw Dataset
- **Source**: CFPB Consumer Complaint Database (`environment/inputs/data/raw/complaints_model_ready.csv`)
- **Size**: `2,982,989` records across 18 columns (`2015-03-19` to `2026-08-11`)
- **Text column**: `Consumer complaint narrative`
- **Target column**: `Normalised_Product` (10 active financial product categories + 1 retired pre-2018 category)

### Chronological Leak-Free Split (`split_data.py`)
Processed splits in `environment/inputs/data/processed/` are reproduced byte-for-byte from the raw CSV in four steps:
1. **Label consistency filter**: Keep only rows with `Narrative_Resolution == "Consistent label"`, removing `114,639` `"Majority label"` rows (192 narratives that originally carried conflicting product labels).
2. **Chronological date partition on `Date received`**:
   - **Training** (`training.csv`): `Date received <= 2024-12-31`
   - **Validation** (`validation.csv`): `2025-01-01 <= Date received <= 2025-06-30`
   - **Testing** (`testing.csv`): `Date received >= 2025-07-01`
3. **Cross-split exact-narrative leakage removal** (forward in time):
   - Validation drops any row whose exact `Consumer complaint narrative` appeared in training (`80,523` rows dropped).
   - Testing drops any row whose exact `Consumer complaint narrative` appeared in training or validation (`97,864` rows dropped).
   - Duplicate narratives *within* the same split are preserved.
4. **Schema & order preservation**: All 18 columns and original row order are preserved using two-pass chunked streaming (~1 GB peak RAM on the 4.1 GB CSV).

| Split | Date Range | Records | Unique Narratives | Active Classes |
|---|---|---:|---:|---:|
| `training.csv` | `2015-03-19` → `2024-12-31` | `1,650,388` | `1,373,301` | 11 *(10 post-2017)* |
| `validation.csv` | `2025-01-01` → `2025-06-30` | `537,407` | `344,306` | 10 |
| `testing.csv` | `2025-07-01` → `2026-08-11` | `502,168` | `384,177` | 10 |

### Key Dataset Characteristics Handled by the Pipeline
- **Missing-data outage (428 days)**: `training.csv` has zero records from **`2023-09-01` through `2024-10-31`**. `load_data.py` uses **gap-aware recency weighting** that compresses outages longer than `max_gap_days` (default `31`) into 1 active day so `2023-08` transitions smoothly into `2024-11` without an artificial decay cliff.
- **Retired historical category**: `Other Financial Services` has `109` rows in `2015–2017` and `0` rows in `2018–2024`, `validation.csv`, and `testing.csv`. `training_filter` (`min_train_date: "2018-01-01"` and `drop_retired_classes: true`) excludes legacy/retired classes using training timestamps only (zero validation/test leakage).
- **CFPB PII redaction tokens**: ~84% of narratives contain `XX`, `XXXX`, or `XXXXXXXX` placeholders (~6,200+ garbage unigrams/bigrams). `tfidf.py` removes pure `x{2,}` tokens via a pickle-safe `token_pattern` while preserving real words (`experian`, `equifax`, `exxon`, `tax`).

---

## Setup

### Local Environment (Python 3.14)
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Docker (Portable Across Any Machine)
Build from the project root:
```bash
docker build -t cfpb-classifier environment/
```

Run interactively or invoke scripts directly (mount `runs/`, `data/`, or `logs/` to persist outputs on the host):
```bash
# Interactive shell inside /workspace
docker run --rm -it cfpb-classifier

# Run orchestrated training & validation
docker run --rm \
  -v "$(pwd)/environment/inputs/runs:/workspace/runs" \
  -v "$(pwd)/environment/inputs/logs:/workspace/logs" \
  cfpb-classifier python3 code/experiment.py run-10

# Evaluate a trained run on held-out testing.csv
docker run --rm \
  -v "$(pwd)/environment/inputs/runs:/workspace/runs" \
  cfpb-classifier python3 code/evaluate.py run-7 --split testing

# Serve the HTTP inference API on port 8000
docker run --rm -p 8000:8000 cfpb-classifier \
  python3 code/inference_api.py run-10 --host 0.0.0.0 --port 8000
```

---

## Usage Guide

All commands below assume you are running from the project root with your virtual environment activated (inside Docker `/workspace`, drop the `environment/inputs/` prefix).

### 1. Generate or Inspect Dataset Splits
```bash
# Regenerate training.csv, validation.csv, and testing.csv from raw CSV
python3 environment/inputs/code/split_data.py

# Inspect row counts, date ranges, and class counts across splits
python3 environment/inputs/code/load_data.py
```

### 2. Create a Run Folder & `config.yaml`
Create `environment/inputs/runs/<run-name>/config.yaml`:

```yaml
model:
  type: Pipeline
  steps:
    - name: tfidf
      type: TfidfVectorizer
      parameters:
        lowercase: true
        strip_accents: unicode
        ngram_range: [1, 2]
        min_df: 3
        max_df: 0.95
        max_features: 200000
        sublinear_tf: true
        dtype: float32
        clean_redactions: true
    - name: classifier
      type: LogisticRegression
      parameters:
        class_weight: null
        solver: lbfgs
        max_iter: 400
        C: 1.0
        random_state: 42
        verbose: 1
        tol: 0.0001

training_filter:
  min_train_date: "2018-01-01"
  drop_retired_classes: true
  active_within_years: 5

sample_weighting:
  recency:
    enabled: true
    half_life_years: 1.5
    min_weight: 0.15
    gap_aware: true
    max_gap_days: 31
  tempered_class_weight:
    enabled: true
    alpha: 0.45
    max_weight: 10.0

evaluation:
  run_test: false  # Set true or pass --eval-test for final held-out testing.csv evaluation
```

### 3. Train & Orchestrate an Experiment
**Recommended (`experiment.py` — orchestrates all modules):**
```bash
# Standard training + validation run
python3 environment/inputs/code/experiment.py run-11

# Log live L-BFGS progress every 5 iterations and include final held-out testing.csv evaluation
python3 environment/inputs/code/experiment.py run-11 --log-every 5 --eval-test

# Re-split raw data first, then train and evaluate on both validation and testing
python3 environment/inputs/code/experiment.py run-11 --split-data --eval-test
```

**Standalone trainer (`trainer.py`):**
```bash
python3 environment/inputs/code/trainer.py run-11 --log-every 10
```

Each run writes its outputs directly into `environment/inputs/runs/<run-name>/`:
- `tfidf_logistic_regression.joblib` — fitted scikit-learn `Pipeline` (pure sklearn, zero custom pickle dependencies)
- `results.txt` & `validation_metrics.json` — validation classification report, Accuracy, Macro/Weighted F1, log loss, timings
- `validation_confusion_matrix.png` & `training_validation_loss.png` — diagnostic plots
- `training.log` — live timestamped log across all stages and L-BFGS solver iterations
- *(When evaluated on `testing.csv`)* `test_results.txt`, `test_metrics.json`, and `testing_confusion_matrix.png`

### 4. Evaluate on Held-Out `testing.csv`
Keep `testing.csv` strictly held out while iterating on `validation.csv`. Once you select your best model, evaluate it on `testing.csv`:
```bash
python3 environment/inputs/code/evaluate.py run-7 --split testing
# Or evaluate both validation and testing:
python3 environment/inputs/code/evaluate.py run-7 --split both
```

### 5. Run Inference (`inference_api.py`)
**One-off CLI prediction:**
```bash
python3 environment/inputs/code/inference_api.py run-7 \
  --text "Equifax refused to remove an unauthorized hard inquiry from my credit report." \
  --top-k 3
```

**Start the HTTP JSON API (zero extra dependencies):**
```bash
python3 environment/inputs/code/inference_api.py run-7 --host 127.0.0.1 --port 8000
```

Endpoints:
- `GET /health` — returns status, run name, model path, classes, and vocabulary size:
  ```bash
  curl http://127.0.0.1:8000/health
  ```
- `POST /predict` — accepts single `{"text": "...", "top_k": 3}` or batch `{"texts": ["...", "..."], "top_k": 3}`:
  ```bash
  curl -X POST http://127.0.0.1:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"text": "A debt collector keeps calling about a medical bill I do not owe.", "top_k": 3}'
  ```

---

## Logging & Execution Traces

- **Live per-run log**: `environment/inputs/runs/<run-name>/training.log`
  - Streams simultaneously to console and disk with numbered step boundaries (`[Step 1/10]` → `[Step 10/10]`), peak RSS memory (MB), warnings, and live L-BFGS checkpoints (`iter k/max_iter`, elapsed time, s/iter, max ETA, `||w||`, and `delta_w`).
  - Monitor a running job in another terminal:
    ```bash
    tail -f environment/inputs/runs/<run-name>/training.log
    ```
- **Structured trace archive**: `environment/inputs/logs/traces/<run-name>_<YYYYMMDD_HHMMSS>.jsonl`
  - Append-only JSONL archive preserving history across re-runs (override location via `--trace-dir`).
  - Records `run_start`, `step_start`, `step_end`, `solver_iteration`, `metrics`, `artifact` (with file byte sizes), `step_error` (with full traceback on failure), and `run_end`.

---

## Experiment Progression Summary

Validation metrics across key runs (`validation.csv`, `537,407` records):

| Run | Script | Key Changes | Accuracy | Macro F1 | Weighted F1 | Val Log Loss | Train Time |
|---|---|---|---:|---:|---:|---:|---:|
| `run-1` | `train.py` | Baseline `saga` (`max_iter=1000`, `class_weight=balanced`, 100k features) | 0.8666 | 0.6152 | 0.8762 | — | 187.2 min |
| `run-2` | `train.py` | Switched to `lbfgs` (`tol=1e-3`, 50k features, `balanced`) | 0.8389 | 0.5919 | 0.8547 | 0.5186 | 10.2 min |
| `run-3` | `train.py` | `class_weight=null`, 200k features, `C=3.0`, `tol=1e-4` | **0.9069** | 0.7022 | **0.9047** | **0.3187** | 32.5 min |
| `run-4` | `train-v2.py` | Eliminated redundant TF-IDF transforms | 0.9069 | 0.7022 | 0.9047 | 0.3187 | 34.6 min |
| `run-5` | `train-v3.py` | Fixed `dtype: float32` (`np.float32` instead of silent `float64` fallback) | 0.9069 | 0.7022 | 0.9047 | 0.3187 | 36.5 min |
| `run-6` | `train-v4.py` | Gap-aware recency + tempered class weights (`alpha=0.35`); retired class penalized 11-class macro avg *(10-class macro F1 = 0.7168)* | 0.9029 | 0.6516 | 0.9034 | 0.3376 | 46.0 min |
| `run-7` | `train-v5.py` | Filtered pre-2018 & retired `Other Financial Services` (`half_life=1.5y`, `alpha=0.45`) | 0.8998 | **0.7151** | 0.9014 | 0.3304 | 26.0 min |
| `run-8` / `run-10` | `train-v6.py` | Cleaned `XXXX` redactions + `min_df=3`, `max_iter=400`, `C=3.0` *(note: `C=3.0` at 400 iters began overfitting: train loss `0.214` vs val loss `0.357`; lowering `C` to `1.0` is recommended)* | 0.8975 | 0.7000 | 0.8986 | 0.3569 | 47.8 min |
| `run-12` | `experiment.py` | Same config as `run-11`; speed-only changes (threaded L-BFGS gradient + exact duplicate-row merging, see below). `run-11` took 57.1 min | 0.8977 | 0.6991 | 0.8986 | 0.3534 | **21.7 min** |

### Training Speed (`run-11` → `run-12`, same config, Apple M1 8-core / 8 GB)

| Stage | `run-11` | `run-12` | Change |
|---|---:|---:|---|
| L-BFGS fit (400 iterations) | 53.3 min (8.0 s/it) | 16.2 min (2.4 s/it) | `parallel_loss.py`: sparse `X @ W.T` and `G.T @ X` split over row blocks on a thread pool (scipy releases the GIL). Same objective, solver and options. |
| Rows per L-BFGS pass | 1,403,134 | 1,133,168 | 269,966 exact duplicate (narrative, label) rows merged into one row with summed sample weight. Identical weighted objective; TF-IDF is still fitted on all rows. |
| Validation / test TF-IDF transform | 75 s / 74 s | 61 s / 61 s | Chunked parallel `transform` (row-independent, identical output). |
| `--split-data` | 80 s every run | skipped when up to date | `.split_manifest.json` fingerprints the raw CSV, cutoffs and split code; `--force-split` always regenerates. |
| **End-to-end** (`--split-data --eval-test`) | **62.2 min** | **26.3 min** | Test metrics: Acc 0.8478 → 0.8476, Macro F1 0.7042 → 0.7046. |

The run was not converged at 400 iterations, so rounding-level differences in the gradient move the final metrics by about ±0.001. The threaded gradient is also *more* accurate than sklearn's serial float32 accumulation: its max relative error against a float64 reference is 1.9e-6, versus 7.8e-5 for the serial version. Use `--n-threads N` (or `N_THREADS` / `N_JOBS`) to limit cores and `--no-dedup` to disable row merging. The saved model is still a plain scikit-learn `Pipeline`.

