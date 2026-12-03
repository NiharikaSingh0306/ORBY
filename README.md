# 🛰️ ORBY — Spacecraft Anomaly Detection System

An LSTM-based spacecraft telemetry monitoring system that identifies unusual patterns in satellite telemetry using NASA's SMAP and MSL datasets.

ORBY combines machine learning with an interactive dashboard to visualize telemetry, detect anomalies, and evaluate model performance.

---

## Overview

Spacecraft continuously generate telemetry data that provides information about their operational state. Unexpected changes in these signals may indicate abnormal system behavior.

ORBY uses a trained Long Short-Term Memory (LSTM) model to learn telemetry patterns and identify deviations from expected behavior.

The system provides an interface to explore telemetry, inspect detected anomalies, and evaluate detection performance against NASA-provided anomaly labels.

## Features

- **Telemetry Monitoring:** Visualize NASA spacecraft telemetry signals.
- **Multi-Spacecraft Support:** Explore SMAP and MSL datasets.
- **LSTM-Based Detection:** Identify unusual telemetry patterns using a trained model.
- **Anomaly Visualization:** View detected anomalies, anomaly scores, and calibrated thresholds.
- **Performance Evaluation:** Examine Precision, Recall, F1-score, and False Positive Rate.
- **Interactive Dashboard:** Navigate between Overview, Telemetry, Anomalies, and Performance pages.

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React, Vite, Tailwind CSS |
| Backend | Python, FastAPI |
| Machine Learning | PyTorch, LSTM |
| Data Processing | NumPy, Pandas |
| Visualization | Recharts |
| Dataset | NASA SMAP/MSL telemetry |

---

## System Architecture

The following diagram illustrates how the different components of ORBY interact.

```mermaid
flowchart TD
    A["NASA SMAP / MSL Dataset"] --> B["Data Loading & Preprocessing"]
    B --> C["LSTM Model Training"]
    C --> D["Trained Model"]
    B --> E["Validation Data"]
    E --> F["Threshold Calibration"]
    D --> G["Inference Engine"]
    F --> G
    H["NASA Test Telemetry"] --> G
    G --> I["Anomaly Scores & Predictions"]
    I --> J["FastAPI Backend"]
    J --> K["React Frontend"]
    K --> L["Overview Dashboard"]
    K --> M["Telemetry Monitor"]
    K --> N["Anomaly Monitor"]
    K --> O["Performance Monitor"]
```

## Anomaly Detection Processing Pipeline

ORBY follows a time-series anomaly detection workflow. The LSTM model learns telemetry patterns, and prediction errors are used to identify unusual behavior.

```mermaid
flowchart TD
    A(["Start"]) --> B["Load NASA Telemetry Data"]
    B --> C["Select Telemetry Channels"]
    C --> D["Preprocess & Normalize Data"]
    D --> E["Create Time-Series Windows"]
    E --> F["Train LSTM Model"]
    F --> G["Generate Validation Errors"]
    G --> H["Calibrate Channel-Specific Thresholds"]
    H --> I["Load Unseen Test Telemetry"]
    I --> J["Run Model Inference"]
    J --> K["Calculate Prediction Errors"]
    K --> L{"Error exceeds threshold?"}
    L -->|Yes| M["Flag Anomaly"]
    L -->|No| N["Classify as Normal"]
    M --> O["Generate Predictions & Scores"]
    N --> O
    O --> P["Visualize Results in Dashboard"]
    P --> Q["Evaluate Against NASA Labels"]
    Q --> R(["End"])
```

---

## Machine Learning Approach

ORBY uses an LSTM-based model to learn patterns in spacecraft telemetry.

The anomaly detection pipeline consists of:

1. **Data Preparation:** Load and prepare NASA telemetry data.
2. **Model Training:** Train the LSTM model using selected telemetry channels.
3. **Anomaly Scoring:** Generate prediction errors from telemetry observations.
4. **Threshold Calibration:** Determine channel-specific thresholds using validation data.
5. **Anomaly Detection:** Flag observations whose scores exceed their calibrated thresholds.
6. **Evaluation:** Compare predictions against NASA-provided anomaly labels.

The current model supports five selected channels:

- D-1
- D-2
- D-3
- D-4
- D-7

D-12 was excluded from model training because of insufficient records.

## Model Evaluation

The trained model was evaluated against labelled NASA test telemetry.

| Metric | Result |
|---|---:|
| Precision | 98.55% |
| Recall | 94.21% |
| F1-score | 96.33% |
| False Positive Rate | 0.97% |

These results reflect the current evaluation configuration and selected test channels.

---

## Project Structure

```text
ORBY/
│
├── backend/
│   ├── main.py
│   ├── inference.py
│   ├── data/
│   │   ├── train/
│   │   ├── test/
│   │   └── labeled_anomalies.csv
│   │
│   ├── models/
│   └── ...
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── App.jsx
│   │   └── index.css
│   ├── package.json
│   └── ...
│
└── README.md
```
## Getting Started

### Prerequisites

- Python 3.11 or later
- Node.js and npm
- Git

### 1. Clone the repository

```bash
git clone https://github.com/NiharikaSingh0306/ORBY.git
cd ORBY
```

### 2. Backend Setup

```bash
cd backend
uv sync
```

Place the NASA SMAP/MSL dataset files inside the following structure:

```text
backend/
├── data/
│   ├── train/
│   ├── test/
│   └── labeled_anomalies.csv
```

### 3. Train and Calibrate the Model

Run these commands from the `backend` directory, in order:

```bash
uv run python train.py
uv run python calibrate.py
uv run python calibrate_thresholds.py
uv run python evaluate.py
```

This trains the LSTM model, generates validation errors, calibrates channel-specific anomaly thresholds, and evaluates predictions against NASA's labeled anomalies.

### 4. Start the Backend

```bash
uv run uvicorn main:app --reload
```

Backend API: `http://127.0.0.1:8000`

### 5. Frontend Setup

Open a new terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend: `http://localhost:5173`

### 6. Production Build

To verify the frontend production build:

```bash
npm run build
```

To check frontend code quality:

```bash
npm run lint
```

### Note

The dataset and trained model artifacts are not included in the Git repository. They must be generated or provided locally before running the complete ML pipeline and dashboard.
## Dashboard Pages

The ORBY dashboard contains four main sections:

- **Overview:** Spacecraft information, dataset statistics, and telemetry visualization.
- **Telemetry:** Explore spacecraft telemetry and NASA-labelled anomaly intervals.
- **Anomalies:** Inspect model predictions, anomaly scores, and thresholds.
- **Performance:** Review overall and per-channel evaluation metrics.
## Dashboard Preview

### Overview
![ORBY Overview](screenshots/overveiw.png)

### Telemetry Monitor
![ORBY Telemetry](screenshots/telemetry.png)

### Anomaly Monitor
![ORBY Anomalies](screenshots/anomalies.png)

### Performance
![ORBY Performance](screenshots/performance.png)

## Dataset

ORBY uses NASA's Soil Moisture Active Passive (SMAP) and Mars Science Laboratory (MSL) spacecraft telemetry datasets.

The dataset contains multivariate time-series telemetry and labelled anomaly intervals. These labels are used to evaluate the anomaly detection model.

Raw dataset files and trained model artifacts are excluded from GitHub to keep the repository lightweight.

## Future Improvements

- Expand model coverage to additional telemetry channels.
- Improve anomaly detection across different operating conditions.
- Explore more advanced time-series anomaly detection approaches.
- Improve dashboard monitoring and diagnostic capabilities.

## Author

**Niharika Singh**

---

*ORBY is an academic and experimental spacecraft telemetry anomaly detection project. It is not a flight-certified spacecraft monitoring system.*