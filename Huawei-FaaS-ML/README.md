# Component 1: Trace Analytics & Probabilistic Transformer Forecaster (`Huawei-FaaS-ML/`)

This directory houses the end-to-end **data ingestion, DuckDB trace analytics, feature engineering, and workload forecasting pipeline** trained on the **Huawei Cloud 2025 FaaS Production Traces**.

It produces the trained `transformer_v2` forecasting model, per-function prediction CSVs (`predictions.csv`), and preprocessing metadata (`serving_metadata.json`) used by the downstream simulation and PPO scheduler in `../transformer_v2/` and `../rl/`.

---

## Pipeline Overview

1. **Trace Ingestion & Storage (`scripts/`):** Downloads raw Huawei FaaS archives, extracts per-region CSVs, imports invocation records into DuckDB (`database/huawei.duckdb`), creates indexes, and validates row counts.
2. **Workload Characterization (`analysis/` & `scripts/run_analysis.py`):** Computes cluster, region, function-reuse, Gini skew, temporal hotspot, stability (`Stable` vs `Noisy`), and tier (`Hot` / `Normal` / `Rare`) statistics and figures.
   - Summary on Day 30 (`results/report.txt`): `947,970,744` invocations across `4,267` functions, `1,720` users, `200,198` pods, `4` clusters, and `5` regions (Gini workload skew `0.9966`; `859` Hot, `2,405` Normal, `1,003` Rare functions).
3. **Dense Minute Feature Engineering (`feature_engineering/`):** Aggregates sparse event rows into a complete minute-by-minute calendar (`aggregated_requests_dense`), attaches static function metadata, and derives 26 rolling/lag/capacity features plus 4 cyclical time encodings (`SEQUENCE_LENGTH = 60`, `PREDICTION_HORIZON = 10`).
4. **Probabilistic Transformer (`transformer_v2/`):** Encoder–decoder Transformer (`D_MODEL = 128`, `NHEAD = 8`, `4` encoder layers, `4` decoder layers, `DIM_FEEDFORWARD = 512`) predicting future request counts in $\log(1 + y)$ space under a hybrid **Gaussian NLL + scaled request MAE loss** (`MIN_LOG_SIGMA = 0.05`, `MAX_LOG_SIGMA = 1.00`), yielding expected requests ($\mu$), uncertainty ($\sigma$), quantiles (`q10`, `q50`, `q90`), and closed-form cold-start probability.

---

## Directory Structure

```text
Huawei-FaaS-ML/
├── config/
│   └── dataset_links.txt           # Source Google Drive links for raw Huawei trace parts
├── scripts/                        # Download, extraction, DuckDB import/indexing & exploratory analysis
│   ├── download_dataset.py
│   ├── extract_dataset.py
│   ├── import_to_duckdb.py
│   ├── optimize_database.py
│   ├── verify_database.py
│   └── run_analysis.py
├── analysis/                       # Modular DuckDB workload analytics scripts
├── feature_engineering/            # Dense minute aggregation, rolling features & sequence dataset builder
│   └── README.md                   # Detailed feature-pipeline notes
├── transformer_v2/                 # Final probabilistic Transformer implementation & export tooling
│   ├── config.py                   # Feature list, splits (80/10/10), architecture & loss hyperparameters
│   ├── model.py / encoder.py / decoder.py / embeddings.py
│   ├── dataset.py / loss.py / trainer.py
│   ├── train.py                    # Train model with balanced active/inactive horizon sampling
│   ├── evaluate.py                 # Evaluate on chronological 10% holdout vs persistence baseline
│   ├── inference.py                # ForecastEngine returning lognormal mean, std, q10/q50/q90 & cold_start_risk
│   ├── predict_csv.py              # Generate test-split prediction CSV
│   ├── export_serving_metadata.py  # Export vocabularies & preprocessing contract (serving_metadata.json)
│   └── PredictiveComponenet_Transformer.pdf
├── transformer/                    # Earlier v1 prototype (kept for reference)
├── models/                         # Training logs (`training_log.csv`, `training_log_pilot.csv`)
└── results/                        # Summary metrics (`report.txt`), CSV tables & workload figures
```

---

## Running the Pipeline

### Prerequisites
Install the data and deep-learning dependencies in your Python environment (Python 3.10+ recommended for DuckDB + PyTorch training):
```bash
pip install torch numpy pandas duckdb gdown matplotlib
```
All commands below should be run from inside `Huawei-FaaS-ML/`.

### 1. Download, Extract & Build DuckDB *(Optional if using checked-in `../transformer_v2/` outputs)*
```bash
python scripts/download_dataset.py
python scripts/extract_dataset.py
python scripts/import_to_duckdb.py
python scripts/optimize_database.py
python scripts/verify_database.py
```

### 2. Run Workload Analysis
```bash
python scripts/run_analysis.py
```
Outputs CSV tables and summary metrics under `results/`.

### 3. Build Dense Minute Feature Table
```bash
python -m feature_engineering.aggregate
python -m feature_engineering.build_function_metadata
python -m feature_engineering.build_feature_table
```
*(See [`feature_engineering/README.md`](feature_engineering/README.md) for important notes on dense calendar completion and sampling semantics.)*

### 4. Train, Evaluate & Export `transformer_v2`
```bash
# Train encoder-decoder Transformer (80% train / 10% val / 10% test chronological split)
python -m transformer_v2.train

# Evaluate on the held-out test split against a persistence baseline
python -m transformer_v2.evaluate

# Export predictions CSV and serving metadata contract
python -m transformer_v2.predict_csv
```
To regenerate `serving_metadata.json` for downstream serving:
```python
from transformer_v2.export_serving_metadata import export_metadata
export_metadata("transformer_v2/serving_metadata.json")
```
Copy the promoted checkpoint (`models/forecast_transformer.pt`), `results/predictions.csv`, and `transformer_v2/serving_metadata.json` to `../transformer_v2/` (as `best_model.pt`, `predictions.csv`, and `serving_metadata.json`) to serve updated forecasts into the RL simulator.
