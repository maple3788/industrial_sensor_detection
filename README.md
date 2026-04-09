# Industrial Time-Series Anomaly Detection (CMAPSS)

A lightweight, interview-quality machine learning project for predictive maintenance in industrial systems.  
The project uses NASA CMAPSS turbofan engine time-series data and trains an Isolation Forest model to detect abnormal behavior and early degradation patterns.

## 1) Motivation

Industrial assets (engines, pumps, compressors, semiconductor tools) generate high-frequency sensor streams.  
Detecting anomalous behavior before failure enables:

- fewer unplanned shutdowns
- better maintenance scheduling
- lower downtime and quality risk

This project demonstrates a practical anomaly detection pipeline with realistic assumptions and clear tradeoffs.

## 2) Dataset Description

- **Dataset**: NASA CMAPSS (Commercial Modular Aero-Propulsion System Simulation)
- **Subset used**: `FD001` (single operating condition, single fault mode)
- **Data format**:
  - `unit_id`: machine/engine identifier
  - `cycle`: time index
  - `setting_1..3`: operating settings
  - `sensor_1..21`: sensor measurements
- **Targets available**:
  - For train, end-of-life is observed; RUL can be derived.
  - For test, `RUL_FD001.txt` provides remaining life at final observed cycle.

## 3) Methodology

### Pipeline

1. **Load data**
   - parse CMAPSS text files
   - derive per-cycle RUL for train/test
2. **Preprocess**
   - remove near-constant sensors
   - filter very short unit trajectories
3. **Feature engineering (grouped by `unit_id`)**
   - normalized sensor values (unit-wise z-score)
   - rolling mean
   - rolling std
   - rolling trend/slope
4. **Model**
   - train `IsolationForest` on engineered features
   - output anomaly score per time step (`anomaly_score`)
   - derive alert flag from score threshold:
     - `anomaly_score >= train quantile threshold` (default 0.92)
     - ignore warm-up region (`cycle <= 20`) for alerting
     - require 2 consecutive candidate anomalies for persistent alert
5. **Evaluation (proxy strategy)**
   - CMAPSS has no explicit anomaly labels
   - define **degradation zone** as `RUL <= 25` cycles
   - treat degradation zone as pseudo-positive class
   - report ROC-AUC / PR-AUC / precision / recall / F1 (proxy metrics)
   - compute unit-level early-warning lead time
6. **Visualization**
   - sensor trends over cycle
   - anomaly score trajectory with flagged anomalies
   - lead-time histogram across units

### Why proxy evaluation?

In many industrial projects, anomaly labels are sparse or unavailable.  
Using a degradation horizon is a transparent and defensible first-step evaluation approach until true maintenance/failure logs are integrated.

## 4) Project Structure

```text
industrial_sensor_detection/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── results/
├── scripts/
│   └── download_cmapss.py
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── model.py
│   ├── evaluation.py
│   ├── visualization.py
│   └── pipeline.py
├── main.py
├── requirements.txt
└── README.md
```

## 5) How to Run

### Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Download dataset

```bash
python scripts/download_cmapss.py
```

This downloader tries Kaggle first (if your Kaggle CLI is configured), then falls back to public mirrors.
If you want Kaggle-only mode:

```bash
python scripts/download_cmapss.py --source kaggle
```

Kaggle dataset used:
- [NASA Turbofan Engine Degradation Simulation](https://www.kaggle.com/datasets/bishals098/nasa-turbofan-engine-degradation-simulation)

This should place:

- `data/raw/train_FD001.txt`
- `data/raw/test_FD001.txt`
- `data/raw/RUL_FD001.txt`

### Run pipeline

```bash
python main.py
```

Outputs:

- `data/processed/train_scored_fd001.csv`
- `data/processed/test_scored_fd001.csv`
- `results/metrics.txt`
- `results/unit_metrics.txt`
- `results/lead_time_summary.csv`
- `results/unit_sensor_trends.png`
- `results/unit_anomaly_scores.png`
- `results/lead_time_hist.png`

### Tune alert threshold and persistence

```bash
python scripts/tune_alerts.py
```

Optional examples:

```bash
python scripts/tune_alerts.py --quantiles 0.9,0.92,0.94,0.95 --k-values 1,2,3 --warmup-cycles 20
python scripts/tune_alerts.py --min-test-precision 0.25
```

Sweep outputs:

- `results/alert_sweep_results.csv`
- `results/alert_sweep_best_by_f1.csv`

## 6) Key Visualizations

1. **Sensor trend plot** (`results/unit_sensor_trends.png`)  
   Shows temporal drift/pattern shifts for selected sensors.

2. **Anomaly score plot** (`results/unit_anomaly_scores.png`)  
   Displays anomaly score over cycle, highlighted anomaly points, and degradation zone shading.

3. **Lead-time histogram** (`results/lead_time_hist.png`)  
   Summarizes how many cycles in advance anomalies are first detected.

## 7) Interpretation of Results

- A rising anomaly score near low-RUL regions suggests model sensitivity to degradation.
- Alert flags are threshold-based (train quantile), warm-up masked, and persistence-filtered (consecutive anomalies) to reduce one-off false alerts.
- False positives are expected in unsupervised settings; threshold tuning should align with maintenance cost and risk tolerance.
- For production deployment:
  - calibrate using real work-order/failure labels
  - monitor sensor drift and retrain periodically
  - add asset-specific thresholds/business rules

## 8) Relevance to Industrial AI / Predictive Maintenance

This project mirrors practical industrial workflows:

- multivariate time-series from multiple assets (`unit_id` grouping)
- weakly supervised / unlabeled anomaly detection
- explainable feature engineering
- early warning interpretation for maintenance planning

It is suitable for:

- ML engineer interview walkthrough
- GitHub portfolio project
- predictive maintenance proof-of-concept baseline

## Optional Extension (Not Implemented Here)

You can add an LSTM autoencoder baseline for sequence reconstruction error comparison if you want a deep learning extension.  
Keep Isolation Forest as the first, lightweight baseline for faster iteration and easier explainability.
